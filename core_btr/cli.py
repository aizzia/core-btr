import argparse
import os
from typing import List, Optional

from .bundle import ENGINE_VERSION
from .demo_suite import run_banking_demo, zero_egress_guard


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tabsense",
        description="TabSense (core-btr) local sequential telemetry retrieval pod CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {ENGINE_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. tabsense demo
    p_demo = sub.add_parser(
        "demo",
        help="Run the bundled synthetic Banking Auth & ISO 8583 demonstration.",
    )
    p_demo.add_argument(
        "--calibrate",
        action="store_true",
        help="Train fresh lenses from scratch instead of loading the pre-verified frozen demo pod.",
    )
    p_demo.add_argument(
        "--bundle",
        default=None,
        help="Optional path to save/load the frozen demo pod bundle.",
    )
    p_demo.add_argument("--bundle-sha256", help="Expected SHA-256 from an independently trusted source for --bundle.")
    p_demo.add_argument(
        "--audit-out",
        default="sr11_7_audit_artifact.json",
        help="Where to write the SR 11-7 JSON audit artifact (pass '' to skip writing).",
    )
    p_demo.add_argument(
        "--json",
        action="store_true",
        help="Print full machine-readable JSON scorecard and spotlight payloads.",
    )

    # 2. tabsense audit
    p_audit = sub.add_parser(
        "audit",
        help="Calibrate & benchmark a local CSV export with a Python socket guard.",
    )
    p_audit.add_argument("--csv", required=True, help="Path to local CSV file; use minimized, non-sensitive data.")
    p_audit.add_argument("--entity-col", required=True, help="Entity or session window column.")
    p_audit.add_argument("--time-col", default=None, help="Timestamp column.")
    p_audit.add_argument("--label-col", default=None, help="Regime/cohort label column.")
    p_audit.add_argument("--scarce-label", default=None, help="Scarce cohort label (<=3 DB twins).")
    p_audit.add_argument("--novel-label", default=None, help="Novel unseen cohort label (0 DB twins).")
    p_audit.add_argument("--epochs", type=int, default=35)
    p_audit.add_argument("--export-bundle", default=None, help="Path to export production frozen pod.")
    p_audit.add_argument("--evaluation-bundle", default=None, help="Path to export held-out eval pod.")
    p_audit.add_argument(
        "--audit-out",
        default="sr11_7_audit_artifact.json",
        help="Path for SR 11-7 audit JSON artifact.",
    )
    p_audit.add_argument(
        "--local",
        action="store_true",
        default=True,
        help="Enforce socket-level zero network egress and skip MiniLM downloads (default: True).",
    )
    p_audit.add_argument(
        "--with-text-baseline",
        action="store_true",
        help="Include all-MiniLM-L6-v2 text baseline comparison (requires cached model or network).",
    )

    # 3. tabsense serve
    p_serve = sub.add_parser(
        "serve",
        help="Boot the FastAPI + FastMCP air-gapped inference pod.",
    )
    p_serve.add_argument("--bundle", default=None, help="Path to frozen pickle-free .btr pod bundle.")
    p_serve.add_argument("--bundle-sha256", help="Expected SHA-256 for --bundle.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        run_banking_demo(
            bundle_path=args.bundle,
            calibrate_fresh=args.calibrate,
            audit_out=args.audit_out or None,
            enforce_airgap=True,
            as_json=args.json,
            expected_sha256=args.bundle_sha256,
        )
        return 0

    if args.command == "audit":
        from csv_shootout import run_csv_shootout

        skip_text = not args.with_text_baseline
        if args.local and not args.with_text_baseline:
            with zero_egress_guard(allow_loopback=False):
                run_csv_shootout(
                    csv_path=args.csv,
                    entity_col=args.entity_col,
                    time_col=args.time_col,
                    label_col=args.label_col,
                    scarce_label=args.scarce_label,
                    novel_label=args.novel_label,
                    export_bundle=args.export_bundle,
                    epochs=args.epochs,
                    evaluation_bundle=args.evaluation_bundle,
                    skip_text_baseline=skip_text,
                    audit_out=args.audit_out or None,
                    local_egress_blocked=True,
                )
        else:
            run_csv_shootout(
                csv_path=args.csv,
                entity_col=args.entity_col,
                time_col=args.time_col,
                label_col=args.label_col,
                scarce_label=args.scarce_label,
                novel_label=args.novel_label,
                export_bundle=args.export_bundle,
                epochs=args.epochs,
                evaluation_bundle=args.evaluation_bundle,
                skip_text_baseline=skip_text,
                audit_out=args.audit_out or None,
            )
        return 0

    if args.command == "serve":
        import uvicorn

        if args.bundle:
            os.environ["BTR_BUNDLE_PATH"] = args.bundle
        if args.bundle_sha256:
            os.environ["BTR_BUNDLE_SHA256"] = args.bundle_sha256
        uvicorn.run("server:app", host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
