import dataclasses
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import torch

from .contract import RosterAudit, query_constellation, select_differentiated_roster
from .models import SetTransformerLens, freeze_and_verify_lens, train_commissioned_lens
from .views import SchemaContract, ViewpointBuilder

ENGINE_VERSION = "0.2.0"
BUNDLE_FORMAT = "core-btr/safe-bundle-v2"


class CoreBTRPod:
    def __init__(self):
        self.bundle_sha256: Optional[str] = None
        self.builder: Optional[ViewpointBuilder] = None
        self.lenses: Dict[str, SetTransformerLens] = {}
        self.lens_hashes: Dict[str, str] = {}
        self.audit: Optional[RosterAudit] = None
        self.db_ids: List[str] = []
        self.db_slots: Dict[str, np.ndarray] = {}

    def fit_corpus(
        self,
        train_df: pd.DataFrame,
        entity_col: str,
        time_col: Optional[str] = None,
        label_col: Optional[str] = None,
        exclude_cols: Optional[List[str]] = None,
        epochs: int = 35,
        max_spearman: float = 0.60,
        min_senses: int = 5,
        device: str = "cpu",
    ) -> RosterAudit:
        excl = list(exclude_cols or []) + ([label_col] if label_col else [])
        self.builder = ViewpointBuilder().fit(
            train_df, entity_col=entity_col, time_col=time_col, exclude_cols=excl
        )
        _, raw_labels, tr_views, tr_masks = self.builder.transform_dataframe(train_df, label_col=label_col)

        y_int = None
        if raw_labels is not None:
            uniq = {lbl: i for i, lbl in enumerate(sorted(set(raw_labels)))}
            y_int = np.array([uniq[l] for l in raw_labels], dtype=np.int64)

        # Lenses train strictly on their OWN physical view (never on y_int!)
        tr_slots: Dict[str, np.ndarray] = {}
        for idx, v_name in enumerate(ViewpointBuilder.VIEW_NAMES):
            lens, w_hash = train_commissioned_lens(
                tr_views[v_name],
                tr_masks,
                epochs=epochs,
                seed=42 + idx * 17,
                device=device,
            )
            self.lenses[v_name] = lens.cpu()
            self.lens_hashes[v_name] = w_hash
            with torch.no_grad():
                x_t = torch.tensor(tr_views[v_name], dtype=torch.float32)
                m_t = torch.tensor(tr_masks, dtype=torch.bool)
                tr_slots[v_name] = self.lenses[v_name](x_t, m_t).numpy()

        # Question labels (y_int) are used ONLY for roster weighting & tau calibration
        self.audit = select_differentiated_roster(
            tr_slots, dev_labels=y_int, max_spearman=max_spearman, min_senses=min_senses
        )
        self.lenses = {k: self.lenses[k] for k in self.audit.admitted_lenses}
        self.lens_hashes = {k: self.lens_hashes[k] for k in self.audit.admitted_lenses}
        return self.audit

    def index_dataframe(self, db_df: pd.DataFrame) -> int:
        ids, _, views, masks = self.builder.transform_dataframe(db_df)
        self.db_ids = ids
        m_t = torch.tensor(masks, dtype=torch.bool)
        self.db_slots = {}
        with torch.no_grad():
            for name, lens in self.lenses.items():
                x_t = torch.tensor(views[name], dtype=torch.float32)
                self.db_slots[name] = lens(x_t, m_t).numpy()
        return len(self.db_ids)

    def encode_dataframe_queries(self, query_df: pd.DataFrame, label_col: Optional[str] = None):
        q_ids, q_lbls, views, masks = self.builder.transform_dataframe(query_df, label_col=label_col)
        m_t = torch.tensor(masks, dtype=torch.bool)
        q_slots = {}
        with torch.no_grad():
            for name, lens in self.lenses.items():
                x_t = torch.tensor(views[name], dtype=torch.float32)
                q_slots[name] = lens(x_t, m_t).numpy()
        return q_ids, q_lbls, q_slots

    def query_by_id(self, entity_id: str, top_k: int = 10) -> dict:
        if entity_id not in self.db_ids:
            return {"status": "NOT_IN_CORPUS", "entity_id": entity_id, "matches": []}
        idx = self.db_ids.index(entity_id)
        q_slots = {k: self.db_slots[k][idx] for k in self.audit.admitted_lenses}
        res = query_constellation(q_slots, self.db_slots, self.db_ids, self.audit, top_k=top_k, exclude_id=entity_id)
        res["lens_hashes"] = self.lens_hashes
        return res

    def query_live_events(self, events: List[dict], top_k: int = 10) -> dict:
        v_single, mask_single = self.builder.encode_single_window(events)
        m_t = torch.tensor(mask_single[None, :], dtype=torch.bool)
        q_slots = {}
        with torch.no_grad():
            for name, lens in self.lenses.items():
                x_t = torch.tensor(v_single[name][None, :], dtype=torch.float32)
                q_slots[name] = lens(x_t, m_t).numpy()[0]
        res = query_constellation(q_slots, self.db_slots, self.db_ids, self.audit, top_k=top_k)
        res["lens_hashes"] = self.lens_hashes
        return res

    def schema_sha256(self) -> str:
        if self.builder is None or self.builder.contract is None:
            raise RuntimeError("FAIL_CLOSED: SchemaContract is not initialized.")
        encoded = json.dumps(
            dataclasses.asdict(self.builder.contract), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_sr11_7_audit_dict(
        self,
        verification_summary: Optional[dict] = None,
        local_egress_blocked: bool = False,
    ) -> dict:
        if self.builder is None or self.builder.contract is None or self.audit is None:
            raise RuntimeError("FAIL_CLOSED: Pod must be fitted or loaded before exporting SR 11-7 audit.")
        payload = {
            "artifact_schema": "tabsense/sr11-7-audit/v1",
            "engine": "core-btr",
            "engine_version": ENGINE_VERSION,
            "bundle_format": BUNDLE_FORMAT,
            "pickle_deserialization": "DISABLED (allow_pickle=False)",
            "network_egress_policy": "PYTHON_SOCKET_GUARD_AF_INET_AF_INET6" if local_egress_blocked else "STANDARD",
            "data_handling": "Caller must minimize sensitive data; hashing is not anonymization.",
            "bundle_sha256": self.bundle_sha256,
            "schema_contract": {
                "schema_sha256": self.schema_sha256(),
                **dataclasses.asdict(self.builder.contract),
            },
            "differentiation_contract": {
                "admitted_lenses": list(self.audit.admitted_lenses),
                "admitted_count": len(self.audit.admitted_lenses),
                "rejected_lenses": dict(self.audit.rejected_lenses),
                "max_pairwise_spearman_rho": round(float(self.audit.max_pairwise_spearman), 4),
                "spearman_ceiling": 0.60,
                "min_senses_floor": 5,
                "tau_cutoff": round(float(self.audit.tau_cutoff), 4),
                "lens_weights": {k: round(float(v), 4) for k, v in self.audit.lens_weights.items()},
                "per_lens_veto_floors": {
                    k: round(float(v), 4) for k, v in (self.audit.per_lens_floors or {}).items()
                },
            },
            "frozen_lens_sha256": dict(self.lens_hashes),
            "indexed_entities": len(self.db_ids),
        }
        if verification_summary is not None:
            payload["verification_summary"] = verification_summary
        return payload

    def export_sr11_7_audit(
        self,
        path: str = "sr11_7_audit_artifact.json",
        verification_summary: Optional[dict] = None,
        local_egress_blocked: bool = False,
    ) -> dict:
        payload = self.to_sr11_7_audit_dict(
            verification_summary=verification_summary,
            local_egress_blocked=local_egress_blocked,
        )
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload

    @staticmethod
    def _array_to_npy_bytes(arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        return buf.getvalue()

    @staticmethod
    def _npy_bytes_to_array(raw_bytes: bytes) -> np.ndarray:
        return np.load(io.BytesIO(raw_bytes), allow_pickle=False)

    def save(self, path: str):
        if self.builder is None or self.builder.contract is None or self.audit is None:
            raise RuntimeError("FAIL_CLOSED: Cannot save an unfitted CoreBTRPod.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        manifest = {
            "format": BUNDLE_FORMAT,
            "engine_version": ENGINE_VERSION,
            "contract": dataclasses.asdict(self.builder.contract),
            "audit": dataclasses.asdict(self.audit),
            "lens_in_dims": {k: int(m.in_dim) for k, m in self.lenses.items()},
            "lens_hashes": dict(self.lens_hashes),
            "db_ids": [str(eid) for eid in self.db_ids],
        }

        entries = {}
        for name, model in sorted(self.lenses.items()):
            for param_name, tensor in sorted(model.state_dict().items()):
                entries[f"tensors/{name}/{param_name}.npy"] = self._array_to_npy_bytes(tensor.detach().cpu().numpy())
        for name, slots in sorted(self.db_slots.items()):
            entries[f"db_slots/{name}.npy"] = self._array_to_npy_bytes(np.asarray(slots, dtype=np.float32))
        manifest["member_sha256"] = {name: hashlib.sha256(raw).hexdigest() for name, raw in entries.items()}
        with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, sort_keys=True, allow_nan=False).encode("utf-8"))
            for name, raw in entries.items():
                zf.writestr(name, raw)
        self.bundle_sha256 = self.file_sha256(out_path)

    @staticmethod
    def file_sha256(path) -> str:
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    @classmethod
    def load(cls, path: str, *, expected_sha256: Optional[str] = None, allow_legacy_pickle: bool = False) -> "CoreBTRPod":
        # Legacy archives are never deserialized by the public runtime.
        bundle_path = Path(path)
        with bundle_path.open("rb") as source:
            artifact_hash = hashlib.file_digest(source, "sha256").hexdigest()
            if expected_sha256 is not None and (
                not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256)
                or artifact_hash != expected_sha256.lower()
            ):
                raise RuntimeError("FAIL_CLOSED: Bundle SHA-256 mismatch.")
            source.seek(0)
            if not zipfile.is_zipfile(source):
                raise RuntimeError("FAIL_CLOSED: Legacy pickle archive rejected (CWE-502 guard).")
            source.seek(0)
            with zipfile.ZipFile(source) as zf:
                infos = zf.infolist()
                names = {i.filename for i in infos}
                if "manifest.json" not in names:
                    raise RuntimeError("FAIL_CLOSED: Legacy pickle archive rejected (CWE-502 guard).")
                if len(names) != len(infos) or any(i.file_size > 512 * 1024 * 1024 for i in infos):
                    raise RuntimeError("FAIL_CLOSED: Duplicate or oversized bundle members.")
                if zf.getinfo("manifest.json").file_size > 16 * 1024 * 1024:
                    raise RuntimeError("FAIL_CLOSED: Oversized manifest.")
                manifest = json.loads(zf.read("manifest.json"))
                if manifest.get("format") != BUNDLE_FORMAT or manifest.get("engine_version") != ENGINE_VERSION:
                    raise RuntimeError("FAIL_CLOSED: Unsupported bundle format or version.")
                hashes = manifest.get("member_sha256")
                if not isinstance(hashes, dict) or set(hashes) != names - {"manifest.json"}:
                    raise RuntimeError("FAIL_CLOSED: Missing or inconsistent member checksums.")
                pod = cls()
                pod.bundle_sha256 = artifact_hash
                pod.builder = ViewpointBuilder(contract=SchemaContract(**manifest["contract"]))
                pod.audit = RosterAudit(**manifest["audit"])
                pod.db_ids = manifest["db_ids"]
                pod.lens_hashes = manifest["lens_hashes"]
                admitted = pod.audit.admitted_lenses
                roster = set(admitted)
                if (len(admitted) != len(roster) or len(roster) < 5
                    or not roster <= set(ViewpointBuilder.VIEW_NAMES)
                    or set(pod.lens_hashes) != roster
                    or set(manifest["lens_in_dims"]) != roster
                    or set(pod.audit.lens_weights) != roster
                    or set(pod.audit.per_lens_floors) != roster
                    or not 0 <= pod.audit.max_pairwise_spearman <= 0.60
                    or not np.isfinite(pod.audit.tau_cutoff)
                    or any(not np.isfinite(x) or x < 0 for x in pod.audit.lens_weights.values())
                    or not np.isclose(sum(pod.audit.lens_weights.values()), 1.0)
                    or any(not np.isfinite(x) for x in pod.audit.per_lens_floors.values())
                    or any(not re.fullmatch(r"[0-9a-f]{64}", h) for h in pod.lens_hashes.values())):
                    raise RuntimeError("FAIL_CLOSED: Invalid differentiation contract.")
                if (not isinstance(pod.db_ids, list) or not pod.db_ids
                    or any(not isinstance(e, str) or not e for e in pod.db_ids)
                    or len(set(pod.db_ids)) != len(pod.db_ids)):
                    raise RuntimeError("FAIL_CLOSED: Invalid indexed entity IDs.")
                if not 4 <= pod.builder.contract.min_tokens <= pod.builder.contract.max_tokens <= 80:
                    raise RuntimeError("FAIL_CLOSED: Invalid token bounds.")

                checked = set()
                def checked_array(name):
                    raw = zf.read(name)
                    if hashlib.sha256(raw).hexdigest() != hashes[name]:
                        raise RuntimeError(f"FAIL_CLOSED: Member SHA-256 mismatch: {name}")
                    checked.add(name)
                    array = cls._npy_bytes_to_array(raw)
                    if array.dtype != np.float32 or not np.isfinite(array).all():
                        raise RuntimeError(f"FAIL_CLOSED: Invalid numeric tensor: {name}")
                    return array

                probe_gen = torch.Generator().manual_seed(0)
                dummy_mask = torch.zeros((4, pod.builder.contract.max_tokens), dtype=torch.bool)
                for name in admitted:
                    slots = checked_array(f"db_slots/{name}.npy")
                    if slots.shape != (len(pod.db_ids), 64):
                        raise RuntimeError("FAIL_CLOSED: Invalid database slot shape.")
                    pod.db_slots[name] = slots
                    in_dim = manifest["lens_in_dims"][name]
                    if not isinstance(in_dim, int) or not 1 <= in_dim <= 4096:
                        raise RuntimeError("FAIL_CLOSED: Invalid model input dimension.")
                    lens = SetTransformerLens(in_dim=in_dim, d_model=64, num_heads=4)
                    state = {}
                    for param_name, expected in lens.state_dict().items():
                        arr = checked_array(f"tensors/{name}/{param_name}.npy")
                        if tuple(arr.shape) != tuple(expected.shape):
                            raise RuntimeError("FAIL_CLOSED: Tensor shape mismatch.")
                        state[param_name] = torch.from_numpy(arr.copy())
                    lens.load_state_dict(state)
                    probe_x = torch.randn((4, pod.builder.contract.max_tokens, in_dim), generator=probe_gen)
                    verify_hash = freeze_and_verify_lens(lens, probe_x, dummy_mask)
                    if verify_hash != pod.lens_hashes[name]:
                        raise RuntimeError(f"FAIL_CLOSED: SHA-256 mismatch on lens '{name}'.")
                    pod.lenses[name] = lens
                if checked != names - {"manifest.json"}:
                    raise RuntimeError("FAIL_CLOSED: Unexpected bundle members.")
                return pod
