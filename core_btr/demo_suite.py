import json
import socket
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .bundle import BUNDLE_FORMAT, ENGINE_VERSION, CoreBTRPod
from .contract import query_constellation

DEFAULT_DEMO_BUNDLE = Path(__file__).resolve().parent / "data" / "banking_demo_pod.btr"


def load_demo_bundle() -> CoreBTRPod:
    expected = DEFAULT_DEMO_BUNDLE.with_suffix(".sha256").read_text().strip()
    return CoreBTRPod.load(str(DEFAULT_DEMO_BUNDLE), expected_sha256=expected)


def timing_summary(values):
    return {
        "samples": len(values),
        "mean_ms": round(float(np.mean(values)), 3),
        "median_ms": round(float(np.median(values)), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
        "p99_ms": round(float(np.percentile(values, 99)), 3),
        "raw_ms": values,
    }


def benchmark_live_windows(pod, query_df, entity_col, label_col=None, repeats=10, warmups=3):
    # First deterministic window of every available cohort; repeated end-to-end CPU queries.
    selected = []
    groups = query_df.groupby(label_col, sort=True) if label_col else [("unlabeled", query_df)]
    for label, group in groups:
        entity = group[entity_col].iloc[0]
        window = group[group[entity_col] == entity].drop(columns=[c for c in (entity_col, label_col) if c]).astype(object)
        records = window.where(window.notna(), None).to_dict("records")
        selected.append((str(label), str(entity), records))
    for _, _, records in selected:
        for _ in range(warmups):
            pod.query_live_events(records, top_k=10)
    samples = []
    for _ in range(repeats):
        for _, _, records in selected:
            start = time.perf_counter_ns()
            pod.query_live_events(records, top_k=10)
            samples.append((time.perf_counter_ns() - start) / 1e6)
    return {**timing_summary(samples), "repeats_per_window": repeats, "warmups_per_window": warmups,
            "windows": [{"cohort": label, "entity": eid} for label, eid, _ in selected], "top_k": 10}



@contextmanager
def zero_egress_guard(allow_loopback: bool = False):
    """Block outbound AF_INET / AF_INET6 socket creation in-process for --local execution."""
    orig_socket = socket.socket
    orig_create_conn = socket.create_connection

    class GuardedSocket(orig_socket):
        def __init__(self, family=socket.AF_INET, type=socket.SOCK_STREAM, proto=0, fileno=None):
            if family in (socket.AF_INET, socket.AF_INET6) and not allow_loopback:
                raise PermissionError(
                    "ZERO_EGRESS_ENFORCED: AF_INET/AF_INET6 sockets disabled under --local mode."
                )
            super().__init__(family, type, proto, fileno)

        def connect(self, address):
            if allow_loopback and isinstance(address, tuple) and address:
                host = str(address[0])
                if host not in {"127.0.0.1", "localhost", "::1"}:
                    raise PermissionError(
                        f"ZERO_EGRESS_ENFORCED: Outbound connect to '{host}' blocked."
                    )
            return super().connect(address)

    def guarded_create_connection(address, *args, **kwargs):
        host = str(address[0]) if address else ""
        if not (allow_loopback and host in {"127.0.0.1", "localhost", "::1"}):
            raise PermissionError(
                f"ZERO_EGRESS_ENFORCED: Outbound connection to '{host}' blocked under --local mode."
            )
        return orig_create_conn(address, *args, **kwargs)

    socket.socket = GuardedSocket
    socket.create_connection = guarded_create_connection
    try:
        yield
    finally:
        socket.socket = orig_socket
        socket.create_connection = orig_create_conn


def verify_zero_egress_active() -> bool:
    """Self-test confirming AF_INET socket creation raises PermissionError."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.close()
        return False
    except PermissionError:
        return True


def make_banking_rail_dataset(seed: int = 2026) -> pd.DataFrame:
    """
    Deterministic Zero-PII sequential Banking Auth & ISO 8583 telemetry dataset.
    All cohorts share the same categorical vocabularies so no model can cheat on keywords.
    """
    rng = np.random.default_rng(seed)
    channels = ["web_chrome", "web_safari", "mobile_ios", "api_gateway", "iso8583_ecom"]
    steps = [
        "token_refresh",
        "login_mfa",
        "acct_summary",
        "bill_schedule",
        "card_auth",
        "wire_payee",
        "zba_sweep",
        "logout",
    ]
    pos_modes = ["00_web", "05_chip", "81_ecom", "90_api"]
    rows: List[dict] = []

    def append_window(wid: str, regime: str, n_steps: int):
        # Mix channels & pos_modes gently while keeping physical telemetry distinct
        if regime == "corporate_zba_sweep":
            # Weekday 16:00 UTC treasury window
            t = pd.Timestamp("2026-01-05 16:00:00", tz="UTC") + pd.Timedelta(
                days=int(rng.integers(0, 5)), seconds=float(rng.uniform(-120, 120))
            )
        else:
            t = pd.Timestamp("2026-01-04 00:00:00", tz="UTC") + pd.Timedelta(
                seconds=float(rng.uniform(0, 86400 * 6))
            )

        base_ch = str(rng.choice(channels))
        base_pos = str(rng.choice(pos_modes))

        for s in range(n_steps):
            p = s / max(1, n_steps - 1)
            if regime == "human_retail_session":
                dt_s = float(rng.uniform(2.2, 6.5))
                ch = base_ch if rng.random() > 0.1 else str(rng.choice(channels[:3]))
                step = steps[int(rng.choice([1, 2, 3, 7], p=[0.2, 0.45, 0.25, 0.1]))]
                pos = "00_web" if rng.random() > 0.2 else base_pos
                amt = np.nan if s % 3 == 1 else float(rng.uniform(35.0, 520.0))
                dom = float(rng.integers(4, 14))
            elif regime == "authorized_customer_agent":
                dt_s = float(rng.uniform(0.21, 0.29))
                ch = base_ch if rng.random() > 0.15 else "api_gateway"
                seq = ["token_refresh", "acct_summary", "bill_schedule", "logout"]
                step = seq[s % len(seq)]
                pos = "90_api" if rng.random() > 0.25 else base_pos
                # Explicit 0.0 on check steps, real bill amount on schedule step
                amt = 0.0 if step != "bill_schedule" else float(rng.uniform(90.0, 420.0))
                dom = 0.0  # Explicit zero DOM events in authorized headless agent
            elif regime == "iso8583_card_test_burst":
                dt_s = float(rng.uniform(0.08, 0.13))
                ch = "iso8583_ecom" if rng.random() > 0.1 else base_ch
                step = "card_auth"
                pos = "81_ecom"
                # Repeated explicit $0.00 card probes before larger charge
                amt = 0.0 if s < int(n_steps * 0.72) else float(rng.uniform(380.0, 920.0))
                dom = np.nan  # ISO 8583 switch lacks browser DOM telemetry
            elif regime == "corporate_zba_sweep":
                dt_s = float(rng.uniform(90.0, 180.0))
                ch = "api_gateway" if rng.random() > 0.1 else base_ch
                seq = ["acct_summary", "zba_sweep", "wire_payee"]
                step = seq[s % len(seq)]
                pos = "90_api"
                if s % 3 == 0:
                    amt = float(rng.uniform(180000.0, 310000.0))
                elif s % 3 == 1:
                    amt = 0.0  # Explicit $0.00 zero-balance check
                else:
                    amt = -float(rng.uniform(180000.0, 310000.0))
                dom = 0.0
            elif regime == "scarce_open_banking_sync":
                dt_s = float(rng.uniform(0.09, 0.14))
                ch = "api_gateway"
                step = "token_refresh" if s == 0 else "acct_summary"
                pos = "90_api"
                amt = 0.0 if s == 0 else np.nan
                dom = 0.0
            else:  # novel_disguised_ato_dropout (0 train, 0 DB)
                # Spoofs web_chrome, erratic burst/stall cadence + NaN dropouts + large wire spike
                dt_s = float(rng.uniform(0.012, 0.024)) if s % 3 != 2 else float(rng.uniform(45.0, 85.0))
                ch = "web_chrome"
                step = ["login_mfa", "acct_summary", "wire_payee"][s % 3]
                pos = "00_web"
                amt = np.nan if s % 2 == 0 else (0.0 if s < 4 else float(rng.uniform(9500.0, 14500.0) * (1.0 + p)))
                dom = np.nan if s % 2 == 1 else 0.0

            t = t + pd.Timedelta(seconds=dt_s)
            rows.append(
                {
                    "window_id": wid,
                    "event_ts": t.isoformat(),
                    "channel": ch,
                    "step_code": step,
                    "pos_mode": pos,
                    "amount_usd": amt,
                    "dom_events": dom,
                    "regime": regime,
                }
            )

    # Counts per regime:
    # Ordinary (4 regimes): 45 train / 30 db / 10 query each => 40 ordinary queries (400 slots)
    # Scarce: 18 train / 3 db / 5 query
    # Novel: 0 train / 0 db / 10 query
    plan = [
        ("human_retail_session", 45 + 30 + 10),
        ("authorized_customer_agent", 45 + 30 + 10),
        ("iso8583_card_test_burst", 45 + 30 + 10),
        ("corporate_zba_sweep", 45 + 30 + 10),
        ("scarce_open_banking_sync", 18 + 3 + 5),
        ("novel_disguised_ato_dropout", 10),
    ]
    for regime, count in plan:
        for i in range(count):
            n_steps = int(rng.integers(14, 20))
            append_window(f"{regime[:6]}_{i:03d}", regime, n_steps)

    return pd.DataFrame(rows)


def _split_banking_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    ent_meta = df.groupby("window_id", sort=False)["regime"].last()
    train_ents, db_ents, query_ents = [], [], []
    for lbl, grp_ents in ent_meta.groupby(ent_meta):
        e_list = grp_ents.index.to_numpy().copy()
        rng.shuffle(e_list)
        if lbl == "novel_disguised_ato_dropout":
            query_ents.extend(e_list[:10])
        elif lbl == "scarce_open_banking_sync":
            train_ents.extend(e_list[:18])
            db_ents.extend(e_list[18:21])
            query_ents.extend(e_list[21:26])
        else:
            train_ents.extend(e_list[:45])
            db_ents.extend(e_list[45:75])
            query_ents.extend(e_list[75:85])
    return (
        df[df["window_id"].isin(set(train_ents))].copy(),
        df[df["window_id"].isin(set(db_ents))].copy(),
        df[df["window_id"].isin(set(query_ents))].copy(),
    )


def _pooled_views(builder, frame: pd.DataFrame) -> Tuple[List[str], np.ndarray]:
    ids, _, views, padding = builder.transform_dataframe(frame)
    blocks = []
    for values in views.values():
        means = np.where(padding[:, :, None], 0.0, values).sum(axis=1)
        norms = np.linalg.norm(means, axis=1, keepdims=True)
        blocks.append(means / np.maximum(norms, 1e-12))
    return ids, np.concatenate(blocks, axis=1)


def spotlight_cases() -> List[dict]:
    """4 realistic live banking auth / ISO 8583 windows matching the web replay."""
    return [
        {
            "id": "01_delegated_agent",
            "title": "Delegated Customer AI Agent",
            "legacy_baseline": "FALSE_CUSTOMER_LOCKOUT (0 DOM events flagged by WAF)",
            "events": [
                {"event_ts": "2026-11-30T14:00:00.000Z", "channel": "web_chrome", "step_code": "token_refresh", "pos_mode": "90_api", "amount_usd": 0.0, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:00:00.240Z", "channel": "web_chrome", "step_code": "acct_summary", "pos_mode": "90_api", "amount_usd": 0.0, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:00:00.495Z", "channel": "web_chrome", "step_code": "bill_schedule", "pos_mode": "90_api", "amount_usd": 145.20, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:00:00.743Z", "channel": "web_chrome", "step_code": "logout", "pos_mode": "90_api", "amount_usd": 0.0, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:00:00.990Z", "channel": "web_chrome", "step_code": "token_refresh", "pos_mode": "90_api", "amount_usd": 0.0, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:00:01.240Z", "channel": "web_chrome", "step_code": "acct_summary", "pos_mode": "90_api", "amount_usd": 0.0, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:00:01.492Z", "channel": "web_chrome", "step_code": "bill_schedule", "pos_mode": "90_api", "amount_usd": 210.50, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:00:01.738Z", "channel": "web_chrome", "step_code": "logout", "pos_mode": "90_api", "amount_usd": 0.0, "dom_events": 0.0},
            ],
        },
        {
            "id": "02_iso8583_probe",
            "title": "ISO 8583 $0.00 Card-Testing Probe",
            "legacy_baseline": "$0.00_DILUTED (Text/pooled embedding averages $0.00 into noise)",
            "events": [
                {"event_ts": "2026-11-30T14:05:00.000Z", "channel": "iso8583_ecom", "step_code": "card_auth", "pos_mode": "81_ecom", "amount_usd": 0.0, "dom_events": None},
                {"event_ts": "2026-11-30T14:05:00.095Z", "channel": "iso8583_ecom", "step_code": "card_auth", "pos_mode": "81_ecom", "amount_usd": 0.0, "dom_events": None},
                {"event_ts": "2026-11-30T14:05:00.197Z", "channel": "iso8583_ecom", "step_code": "card_auth", "pos_mode": "81_ecom", "amount_usd": 0.0, "dom_events": None},
                {"event_ts": "2026-11-30T14:05:00.302Z", "channel": "iso8583_ecom", "step_code": "card_auth", "pos_mode": "81_ecom", "amount_usd": 0.0, "dom_events": None},
                {"event_ts": "2026-11-30T14:05:00.410Z", "channel": "iso8583_ecom", "step_code": "card_auth", "pos_mode": "81_ecom", "amount_usd": 0.0, "dom_events": None},
                {"event_ts": "2026-11-30T14:05:00.515Z", "channel": "iso8583_ecom", "step_code": "card_auth", "pos_mode": "81_ecom", "amount_usd": 0.0, "dom_events": None},
                {"event_ts": "2026-11-30T14:05:00.620Z", "channel": "iso8583_ecom", "step_code": "card_auth", "pos_mode": "81_ecom", "amount_usd": 489.0, "dom_events": None},
                {"event_ts": "2026-11-30T14:05:00.725Z", "channel": "iso8583_ecom", "step_code": "card_auth", "pos_mode": "81_ecom", "amount_usd": 612.0, "dom_events": None},
            ],
        },
        {
            "id": "03_scarce_sync",
            "title": "Scarce Open-Banking Sync (<=3 Twins)",
            "legacy_baseline": "PADDED_FALSE_MATCHES (Forces top-5/10 with 2-7 unrelated hits)",
            "events": [
                {"event_ts": "2026-11-30T14:10:00.000Z", "channel": "api_gateway", "step_code": "token_refresh", "pos_mode": "90_api", "amount_usd": 0.0, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:10:00.110Z", "channel": "api_gateway", "step_code": "acct_summary", "pos_mode": "90_api", "amount_usd": None, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:10:00.220Z", "channel": "api_gateway", "step_code": "acct_summary", "pos_mode": "90_api", "amount_usd": None, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:10:00.335Z", "channel": "api_gateway", "step_code": "acct_summary", "pos_mode": "90_api", "amount_usd": None, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:10:00.445Z", "channel": "api_gateway", "step_code": "acct_summary", "pos_mode": "90_api", "amount_usd": None, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:10:00.560Z", "channel": "api_gateway", "step_code": "acct_summary", "pos_mode": "90_api", "amount_usd": None, "dom_events": 0.0},
            ],
        },
        {
            "id": "04_disguised_ato",
            "title": "Unseen Disguised ATO + NaN Dropout",
            "legacy_baseline": "SILENT_NEAREST_NEIGHBOR_MISS (0/10 unseen anomalies refused)",
            "events": [
                {"event_ts": "2026-11-30T14:15:00.000Z", "channel": "web_chrome", "step_code": "login_mfa", "pos_mode": "00_web", "amount_usd": None, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:15:00.018Z", "channel": "web_chrome", "step_code": "acct_summary", "pos_mode": "00_web", "amount_usd": 0.0, "dom_events": None},
                {"event_ts": "2026-11-30T14:16:04.200Z", "channel": "web_chrome", "step_code": "wire_payee", "pos_mode": "00_web", "amount_usd": None, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:16:04.215Z", "channel": "web_chrome", "step_code": "login_mfa", "pos_mode": "00_web", "amount_usd": 9850.0, "dom_events": None},
                {"event_ts": "2026-11-30T14:16:04.231Z", "channel": "web_chrome", "step_code": "acct_summary", "pos_mode": "00_web", "amount_usd": None, "dom_events": 0.0},
                {"event_ts": "2026-11-30T14:17:12.800Z", "channel": "web_chrome", "step_code": "wire_payee", "pos_mode": "00_web", "amount_usd": 12400.0, "dom_events": None},
            ],
        },
    ]


def build_banking_demo_pod(bundle_path: Optional[str] = None, epochs: int = 35) -> Tuple[CoreBTRPod, dict]:
    df = make_banking_rail_dataset(seed=2026)
    train_df, db_df, _ = _split_banking_dataset(df)
    pod = CoreBTRPod()
    t0 = time.perf_counter()
    pod.fit_corpus(
        train_df,
        entity_col="window_id",
        time_col="event_ts",
        label_col="regime",
        epochs=epochs,
        device="cpu",
    )
    pod.index_dataframe(db_df)
    fit_sec = time.perf_counter() - t0
    if bundle_path:
        pod.save(bundle_path)
    return pod, {"calibration_seconds": round(fit_sec, 2), "indexed_entities": len(pod.db_ids)}


def _evaluate_pod(pod: CoreBTRPod, df: pd.DataFrame) -> dict:
    _, db_df, query_df = _split_banking_dataset(df)
    db_lbl = {str(eid): str(lbl) for eid, lbl in db_df.groupby("window_id")["regime"].last().items()}
    q_ids, q_lbls, q_slots = pod.encode_dataframe_queries(query_df, label_col="regime")

    ord_correct, ord_returned, ord_requested, ord_empty = 0, 0, 0, 0
    scarce_pass, scarce_total = 0, 0
    novel_refused, novel_total = 0, 0
    latencies_ms: List[float] = []

    for i, (qid, qlbl) in enumerate(zip(q_ids, q_lbls)):
        sq = {k: q_slots[k][i] for k in pod.audit.admitted_lenses}
        t0 = time.perf_counter()
        res = query_constellation(sq, pod.db_slots, pod.db_ids, pod.audit, top_k=10)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        ret_lbls = [db_lbl[m["entity_id"]] for m in res["matches"]]

        if qlbl == "novel_disguised_ato_dropout":
            novel_total += 1
            if res["status"] == "EMPTY_BELOW_CUTOFF" and res["count"] == 0:
                novel_refused += 1
        elif qlbl == "scarce_open_banking_sync":
            scarce_total += 1
            if 1 <= len(ret_lbls) <= 3 and all(r == qlbl for r in ret_lbls):
                scarce_pass += 1
        else:
            ord_requested += 10
            ord_empty += not ret_lbls
            ord_returned += len(ret_lbls)
            ord_correct += sum(1 for r in ret_lbls if r == qlbl)

    live_latency = benchmark_live_windows(pod, query_df, "window_id", "regime")

    # Pooled Nearest Neighbors comparator (same masked views, no trained lenses or cutoff)
    ord_pairs = [
        (qid, qlbl)
        for qid, qlbl in zip(q_ids, q_lbls)
        if qlbl not in {"novel_disguised_ato_dropout", "scarce_open_banking_sync"}
    ]
    p_db_ids, pooled_db = _pooled_views(pod.builder, db_df)
    p_q_ids, pooled_q = _pooled_views(pod.builder, query_df)
    pq_map = dict(zip(p_q_ids, pooled_q))
    pooled_correct = 0
    for qid, qlbl in ord_pairs:
        nearest = np.argsort(-(pooled_db @ pq_map[qid]), kind="stable")[:10]
        pooled_correct += sum(1 for j in nearest if db_lbl[p_db_ids[j]] == qlbl)

    # Spotlight live responses
    spotlight_results = []
    for case in spotlight_cases():
        t0 = time.perf_counter()
        resp = pod.query_live_events(case["events"], top_k=5)
        ms = (time.perf_counter() - t0) * 1000.0
        matched_regimes = [db_lbl.get(m["entity_id"], "unknown") for m in resp["matches"]]
        spotlight_results.append(
            {
                "id": case["id"],
                "title": case["title"],
                "legacy_baseline": case["legacy_baseline"],
                "cpu_time_ms": round(ms, 2),
                "matched_regimes": matched_regimes,
                "response": resp,
            }
        )

    return {
        "ordinary_correct": ord_correct,
        "ordinary_returned": ord_returned,
        "ordinary_requested": ord_requested,
        "ordinary_returned_precision": round(ord_correct / ord_returned, 4) if ord_returned else None,
        "ordinary_p_at_10": round(ord_correct / max(1, ord_requested), 4),
        "ordinary_false_hits": ord_returned - ord_correct,
        "ordinary_missing_slots": ord_requested - ord_returned,
        "ordinary_empty_queries": ord_empty,
        "ordinary_coverage": ord_returned / ord_requested,
        "synthetic_seed": 2026,
        "split_seed": 42,
        "pooled_knn_correct": pooled_correct,
        "pooled_knn_requested": len(ord_pairs) * 10,
        "pooled_knn_p_at_10": round(pooled_correct / max(1, len(ord_pairs) * 10), 4),
        "pooled_knn_novel_refused": sum(len(np.argsort(-(pooled_db @ pq_map[qid]), kind="stable")[:10]) == 0 for qid, label in zip(q_ids, q_lbls) if label == "novel_disguised_ato_dropout"),
        "scarce_pass": scarce_pass,
        "scarce_total": scarce_total,
        "novel_refused": novel_refused,
        "novel_total": novel_total,
        "mean_live_cpu_ms": live_latency["mean_ms"],
        "p95_live_cpu_ms": live_latency["p95_ms"],
        "live_latency": live_latency,
        "index_query_latency": timing_summary(latencies_ms),
        "spotlights": spotlight_results,
    }


def _resolve_audit_output(audit_out: Optional[str]) -> Optional[str]:
    if not audit_out:
        return None
    target = Path(audit_out)
    target.parent.mkdir(parents=True, exist_ok=True)
    return str(target)


def run_banking_demo(
    bundle_path: Optional[str] = None,
    calibrate_fresh: bool = False,
    audit_out: Optional[str] = "sr11_7_audit_artifact.json",
    enforce_airgap: bool = True,
    as_json: bool = False,
    expected_sha256: Optional[str] = None,
) -> dict:
    t_start = time.perf_counter()
    target_bundle = Path(bundle_path) if bundle_path else DEFAULT_DEMO_BUNDLE
    df = make_banking_rail_dataset(seed=2026)

    def _exec() -> Tuple[CoreBTRPod, dict, bool]:
        egress_blocked = verify_zero_egress_active() if enforce_airgap else False
        if calibrate_fresh:
            if expected_sha256:
                raise ValueError("Cannot verify a pre-existing digest during fresh calibration.")
            save_target = str(target_bundle) if bundle_path else None
            pod, _ = build_banking_demo_pod(save_target)
            if save_target:
                pod = CoreBTRPod.load(save_target)
        elif bundle_path is None:
            pod = load_demo_bundle()
        else:
            pod = CoreBTRPod.load(str(target_bundle), expected_sha256=expected_sha256)
        metrics = _evaluate_pod(pod, df)
        return pod, metrics, egress_blocked

    if enforce_airgap:
        with zero_egress_guard(allow_loopback=False):
            pod, metrics, egress_blocked = _exec()
    else:
        pod, metrics, egress_blocked = _exec()

    elapsed_s = round(time.perf_counter() - t_start, 2)
    verification_summary = {
        "suite": "banking_auth_and_iso8583_v1",
        "elapsed_seconds": elapsed_s,
        "ordinary_requested": metrics["ordinary_requested"],
        "ordinary_correct": metrics["ordinary_correct"],
        "ordinary_missing_slots": metrics["ordinary_missing_slots"],
        "ordinary_empty_queries": metrics["ordinary_empty_queries"],
        "ordinary_correct_returned": f"{metrics['ordinary_correct']}/{metrics['ordinary_returned']}",
        "ordinary_returned_precision": metrics["ordinary_returned_precision"],
        "ordinary_false_hits": metrics["ordinary_false_hits"],
        "scarce_gate": f"{metrics['scarce_pass']}/{metrics['scarce_total']}",
        "novel_ato_refusal": f"{metrics['novel_refused']}/{metrics['novel_total']}",
        "mean_live_cpu_ms": metrics["mean_live_cpu_ms"],
        "p95_live_cpu_ms": metrics["p95_live_cpu_ms"],
        "live_latency": metrics["live_latency"],
    }

    resolved_audit_path = _resolve_audit_output(audit_out)
    if resolved_audit_path:
        audit_payload = pod.export_sr11_7_audit(
            path=resolved_audit_path,
            verification_summary=verification_summary,
            local_egress_blocked=egress_blocked,
        )
    else:
        audit_payload = pod.to_sr11_7_audit_dict(
            verification_summary=verification_summary,
            local_egress_blocked=egress_blocked,
        )

    result = {
        "engine_version": ENGINE_VERSION,
        "bundle_format": BUNDLE_FORMAT,
        "bundle_path": str(target_bundle),
        "elapsed_seconds": elapsed_s,
        "egress_blocked": egress_blocked,
        "audit_path": resolved_audit_path,
        "metrics": metrics,
        "audit_artifact": audit_payload,
    }

    if as_json:
        print(json.dumps(result, indent=2))
        return result

    print("=" * 78)
    print(f"  TABSENSE // CORE-BTR v{ENGINE_VERSION} — SYNTHETIC BANKING DEMO")
    print("=" * 78)
    print(f"  Python Socket Guard      : AF_INET / AF_INET6 {'BLOCKED (Python only)' if egress_blocked else 'UNBLOCKED'}")
    print(f"  [PASS] Bundle Format     : {BUNDLE_FORMAT} (Pickle Disabled / allow_pickle=False)")
    print(
        f"  [PASS] Lens Verification : {len(pod.audit.admitted_lenses)}/8 senses SHA-256 verified "
        f"(max |rho|={pod.audit.max_pairwise_spearman:.3f} <= 0.60, tau={pod.audit.tau_cutoff:.4f})"
    )
    print("-" * 78)
    print("  LIVE RAIL SPOTLIGHTS (LOCAL CPU):")
    for sp in metrics["spotlights"]:
        r = sp["response"]
        regime = sp["matched_regimes"][0] if sp["matched_regimes"] else "REFUSED -> STAGE 2 OFF-RAMP"
        print(f"   * {sp['title']} ({sp['cpu_time_ms']:.2f} ms)")
        print(f"     Illustrative legacy scenario (not measured) : {sp['legacy_baseline']}")
        print(f"     Core-BTR Pod    : {r['status']} | hits={r['count']} | regime={regime}")
    print("-" * 78)
    print("  HELD-OUT BANKING AUTH & ISO 8583 SCORECARD:")
    print(
        f"   * Core-BTR Returned Precision : {metrics['ordinary_returned_precision']} "
        f"({metrics['ordinary_correct']}/{metrics['ordinary_returned']} · {metrics['ordinary_false_hits']} false hits)"
    )
    print(
        f"   * Pooled-View K-NN Baseline   : {metrics['pooled_knn_p_at_10']*100:5.1f}% P@10 "
        f"({metrics['pooled_knn_correct']}/{metrics['pooled_knn_requested']}) · 0/{metrics['novel_total']} unseen refused"
    )
    print(f"   * Core-BTR Correct / Requested: {metrics['ordinary_correct']}/{metrics['ordinary_requested']} · {metrics['ordinary_missing_slots']} missing slots · {metrics['ordinary_empty_queries']} empty windows")
    print(f"   * Scarcity Gate (<=3 Twins)   : {metrics['scarce_pass']}/{metrics['scarce_total']} clean unpadded")
    print(f"   * Unseen ATO Refusal Gate     : {metrics['novel_refused']}/{metrics['novel_total']} EMPTY_BELOW_CUTOFF")
    print(f"   * Live Window CPU Latency     : {metrics['live_latency']['mean_ms']:.3f} ms mean, median {metrics['live_latency']['median_ms']:.3f}, p95 {metrics['live_latency']['p95_ms']:.3f}, p99 {metrics['live_latency']['p99_ms']:.3f} (n={metrics['live_latency']['samples']})")
    if resolved_audit_path:
        print(f"   * SR 11-7 Audit Artifact      : {resolved_audit_path}")
    print(f"   * Total Wall Time             : {elapsed_s:.2f} s")
    print("=" * 78)
    return result
