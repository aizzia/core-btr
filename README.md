# Core BTR (`core-btr`)

Core BTR is a local sequential-telemetry retrieval engine using eight view-native 64-dimensional Set Transformer lenses, a calibrated differentiation gate, and a stopping cutoff. It retrieves historically similar windows or returns `EMPTY_BELOW_CUTOFF`. A retrieval result is not a fraud verdict, authorization decision, or guarantee of detection.

## Installation (v0.2.0 release candidate)

The distribution name is `core-btr`. Publication is pending owner approval and verification. For this candidate, install the supplied **wheel** from its release-artifact directory, using a fresh Python 3.12 virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ./core_btr-0.2.0-py3-none-any.whl
tabsense --version
tabsense demo --json --audit-out banking-audit.json
```

Installation may download dependencies. The installed banking demonstration generates synthetic data and reads a bundled frozen model; Python IPv4/IPv6 socket creation is blocked during the demonstration. This guard is not an OS security boundary. For enforced offline operation, use an approved isolated host/container after installation. No proprietary inputs are required. `core-btr` is an equivalent CLI entry point.

## Synthetic evidence

`tabsense demo` evaluates held-out generated authentication/payment-style windows. ISO 8583 is illustrative telemetry, not a production message parser. Labels define synthetic retrieval relevance, not fraud outcomes. The conventional pooled-view nearest-neighbor method receives the same fitted input views, uses normalized mean-pooled similarity, and does not have a rejection threshold. It is a useful ranking control, not a calibrated refusal control.

Historical reference results (not promises):

| Suite | Correct / requested | Correct / returned | Pooled correct / requested | Scarcity | Novel refusals |
|---|---:|---:|---:|---:|---:|
| Synthetic banking | 374/400 | 374/374 | 400/400 | 5/5 | 10/10 |
| Synthetic ARTIQ | 417/420 | 417/417 | 412/420 | 4/5 | 10/10 |

Returned precision and requested-slot precision are different. The synthetic banking pooled control fills more ordinary requested slots correctly. These benchmarks do not establish real-world performance, superiority, compliance or production readiness. Timings vary by hardware, thread configuration and workload. The JSON audit reports repeated live-query latency across cohorts, including sample count, mean, median, p95 and p99.

## Synthetic ARTIQ and local CSV calibration

Run in a new directory (the generator replaces its own `mock_duke_h5` directory):

```bash
python -m make_mock_artiq
python -m artiq_h5_to_csv --h5-dir mock_duke_h5 --out scans.csv
tabsense audit --csv scans.csv --entity-col rid --time-col shot_ts \
  --label-col regime_tag --scarce-label scarce_aom_thermal_droop \
  --novel-label novel_laser_unlock_spike --evaluation-bundle evaluation.btr \
  --audit-out artiq-audit.json
```

This generates 295 mock scans; it is **not** an evaluation on experimental lab data. The evaluation index is held out from lens training. The CSV workflow uses entity-level splitting; labels are excluded from inputs but used for weighting/cutoff calibration on training entities. Distinct evaluation and export paths are required. For your own CSV, substitute its column names and omit scarcity/novel options unless applicable. Minimize sensitive fields before ingestion; entity IDs and numeric data may be retained in artifacts. Hashing categorical values is not anonymization. The optional text comparator needs the `bench` extra and a cached/downloaded model; it is not part of the offline benchmark.

## Local service and model verification

```bash
tabsense serve --host 127.0.0.1 --port 8000
```

The server defaults to the bundled model regardless of unrelated files in the working directory. Explicitly select another trusted safe bundle with `--bundle PATH --bundle-sha256 EXPECTED_HEX`; obtain the expected digest independently. Routes: `GET /health`, `GET /audit`, `GET /similar/{entity_id}`, `POST /match-window`. Streamable HTTP MCP endpoint: `/mcp-server/mcp`, tools `lookup_historical_twins`, `match_live_event_window`, and `diagnose_artiq_run_drift`. Use an authenticated, controlled deployment boundary; do not expose this unauthenticated development service publicly.

Bundles store JSON metadata plus NumPy tensors/slots (`allow_pickle=False`). The runtime rejects legacy pickle archives, verifies member checksums, full lens weight digests, roster and array shape invariants, and verifies the pinned bundled artifact hash. Internal checksums detect corruption but do not authenticate an attacker-controlled archive; supply a digest from a trusted artifact source. The audit JSON is evidence for evaluation, not a regulatory certification.

## Container (pending Docker build/run verification)

After installing dependencies during image build, the Dockerfile intends a non-root UID 10001 runtime. These are proposed commands, not verified container results:

```bash
docker build -t core-btr:0.2.0 .
docker run --rm --network none core-btr:0.2.0 demo --audit-out '' --json
# For a separately scoped local REST server (not network=none):
docker run --rm -p 127.0.0.1:8000:8000 core-btr:0.2.0
```

No-network Docker containers cannot also expose usable host ports; use `--network none` for batch tests or an application client inside the container. Host-published ports do not enforce outbound isolation.

## Architecture

- `core_btr/views.py`: signed categorical hashing and explicit zero/null encoding
- `core_btr/models.py`: view-native training and frozen tensor hashing
- `core_btr/contract.py`: differentiation, ranking, calibrated stopping and vetoes
- `core_btr/bundle.py`: pickle-free persistence and audit JSON
- `core_btr/cli.py`: command-line interface
- `server.py`: local REST and MCP API

## Licensing & Commercial Terms

SPDX-License-Identifier: PolyForm-Small-Business-1.0.0

Required Notice: Copyright 2026 Aizzia (https://tabsense.io)

* **Small Business & Indie Use:** Licensed under the unaltered [PolyForm Small Business License 1.0.0](./LICENSE) for organizations with fewer than 100 total employees/contractors and less than $1,000,000 USD (2019 CPI-adjusted) annual revenue.
* **Academic & Public Research Labs:** Accredited universities and government laboratories receive a free supplemental grant for non-commercial scientific research (see [COMMERCIAL.md](./COMMERCIAL.md)).
* **Enterprise & Financial Institution Licensing:** See [COMMERCIAL.md](./COMMERCIAL.md) for the existing commercial licensing boundaries. Contact **licensing@aizzia.ai**.
* **Version Scope:** The PolyForm Small Business License 1.0.0 applies prospectively; prior MIT-licensed commits or releases remain under the MIT License.
