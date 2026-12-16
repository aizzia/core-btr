import tempfile
import time
import unittest
import zipfile
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from core_btr import BUNDLE_FORMAT, CoreBTRPod
from core_btr.demo_suite import DEFAULT_DEMO_BUNDLE, run_banking_demo, spotlight_cases
from server import app


class PackagingAndSecurityTests(unittest.TestCase):
    def test_safe_bundle_has_no_pickle_and_rejects_legacy_pickle(self):
        self.assertTrue(DEFAULT_DEMO_BUNDLE.exists(), "Pre-verified banking_demo_pod.btr missing")
        with zipfile.ZipFile(DEFAULT_DEMO_BUNDLE, "r") as zf:
            names = zf.namelist()
            self.assertIn("manifest.json", names)
            self.assertFalse(any(n.endswith(".pkl") for n in names))

        pod = CoreBTRPod.load(str(DEFAULT_DEMO_BUNDLE))
        audit_dict = pod.to_sr11_7_audit_dict()
        self.assertEqual(audit_dict["bundle_format"], BUNDLE_FORMAT)
        self.assertIn("schema_sha256", audit_dict["schema_contract"])
        self.assertGreaterEqual(len(audit_dict["differentiation_contract"]["admitted_lenses"]), 5)
        self.assertIn("tau_cutoff", audit_dict["differentiation_contract"])
        self.assertEqual(
            set(audit_dict["frozen_lens_sha256"].keys()),
            set(audit_dict["differentiation_contract"]["admitted_lenses"]),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_path = Path(tmpdir) / "legacy_pickle.pt"
            torch.save({"malicious_or_legacy": [1, 2, 3]}, legacy_path)
            with self.assertRaisesRegex(RuntimeError, "CWE-502 guard"):
                CoreBTRPod.load(str(legacy_path), allow_legacy_pickle=False)

    def test_member_tampering_and_artifact_digest(self):
        import json
        import hashlib
        with tempfile.TemporaryDirectory() as tmpdir:
            corrupt = Path(tmpdir) / "corrupt.btr"
            with zipfile.ZipFile(DEFAULT_DEMO_BUNDLE) as src, zipfile.ZipFile(corrupt, "w") as dst:
                for name in src.namelist():
                    data = src.read(name)
                    if name.startswith("db_slots/"):
                        data = data[:-1] + bytes([data[-1] ^ 1])
                    dst.writestr(name, data)
            with self.assertRaisesRegex(RuntimeError, "Member SHA-256 mismatch"):
                CoreBTRPod.load(str(corrupt))
            with self.assertRaisesRegex(RuntimeError, "Bundle SHA-256 mismatch"):
                CoreBTRPod.load(str(DEFAULT_DEMO_BUNDLE), expected_sha256="0" * 64)

    def test_banking_demo_fast_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "sr11_7_audit_artifact.json"
            t0 = time.perf_counter()
            res = run_banking_demo(
                bundle_path=str(DEFAULT_DEMO_BUNDLE),
                calibrate_fresh=False,
                audit_out=str(audit_path),
                enforce_airgap=True,
                as_json=True,
            )
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 5.0)
            self.assertTrue(res["egress_blocked"])
            self.assertTrue(audit_path.exists())
            metrics = res["metrics"]
            self.assertEqual(metrics["ordinary_false_hits"], 0)
            self.assertEqual(metrics["novel_refused"], metrics["novel_total"])
            self.assertEqual(metrics["novel_total"], 10)
            self.assertGreaterEqual(metrics["scarce_pass"], 4)

    def test_fastapi_health_audit_and_match_window(self):
        cases = {c["id"]: c["events"] for c in spotlight_cases()}
        with TestClient(app) as client:
            health = client.get("/health")
            health.raise_for_status()
            h_json = health.json()
            self.assertEqual(h_json["status"], "READY_FROZEN")
            self.assertEqual(h_json["bundle_format"], BUNDLE_FORMAT)

            audit = client.get("/audit")
            audit.raise_for_status()
            a_json = audit.json()
            self.assertEqual(a_json["artifact_schema"], "tabsense/sr11-7-audit/v1")

            ok_resp = client.post("/match-window", json={"events": cases["01_delegated_agent"], "top_k": 5})
            ok_resp.raise_for_status()
            self.assertEqual(ok_resp.json()["status"], "OK")

            ato_resp = client.post("/match-window", json={"events": cases["04_disguised_ato"], "top_k": 5})
            ato_resp.raise_for_status()
            self.assertEqual(ato_resp.json()["status"], "EMPTY_BELOW_CUTOFF")
            self.assertEqual(ato_resp.json()["count"], 0)
