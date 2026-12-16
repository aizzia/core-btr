import os
from pathlib import Path
from typing import Any, Dict, List
from fastapi import FastAPI, HTTPException, Query
from fastmcp import FastMCP
from pydantic import BaseModel, Field
from core_btr import BUNDLE_FORMAT, ENGINE_VERSION, CoreBTRPod
from core_btr.demo_suite import DEFAULT_DEMO_BUNDLE, load_demo_bundle


def _resolve_bundle_path() -> str:
    env_path = os.environ.get("BTR_BUNDLE_PATH")
    if env_path:
        return env_path
    return str(DEFAULT_DEMO_BUNDLE)


BUNDLE_PATH = _resolve_bundle_path()
pod = load_demo_bundle() if Path(BUNDLE_PATH).resolve() == DEFAULT_DEMO_BUNDLE.resolve() else CoreBTRPod.load(BUNDLE_PATH, expected_sha256=os.environ.get("BTR_BUNDLE_SHA256"))

mcp = FastMCP("CoreBTR-Constellation-Pod")


@mcp.tool()
def lookup_historical_twins(entity_id: str, top_k: int = 5) -> dict:
    """
    Finds historical entities/runs matching `entity_id` across un-flattened Set Transformer lenses.
    Returns EMPTY_BELOW_CUTOFF when no authentic historical twin clears the calibrated cutoff.
    """
    return pod.query_by_id(entity_id=entity_id, top_k=top_k)


@mcp.tool()
def match_live_event_window(events: List[Dict[str, Any]], top_k: int = 5) -> dict:
    """
    Evaluates a live sequential window of structured rows across all admitted frozen lenses.
    Separates explicit 0.0 events from NULL gaps and refuses out-of-regime anomalies cleanly.
    """
    return pod.query_live_events(events=events, top_k=top_k)


@mcp.tool()
def diagnose_artiq_run_drift(scan_steps: List[Dict[str, Any]], top_k: int = 5) -> dict:
    """
    Companion MCP historical-memory tool for Duke DAX / artiq-mcp:
    Compares a live ARTIQ trapped-ion scan against historical `rid`s across un-flattened lenses
    (PMT magnitudes, stage/beam roles, explicit 0-photon dark readouts vs NaN, shot cadence,
    and drift trajectory). Returns EMPTY_BELOW_CUTOFF when metacognitive re-framing or human
    escalation is required.
    """
    return pod.query_live_events(events=scan_steps, top_k=top_k)


mcp_app = mcp.http_app(path="/mcp")
app = FastAPI(title="Core BTR Drop-In Pod", version=ENGINE_VERSION, lifespan=mcp_app.lifespan)
app.mount("/mcp-server", mcp_app)


class LiveWindowRequest(BaseModel):
    events: List[Dict[str, Any]]
    top_k: int = Field(default=5, ge=1, le=1000)


@app.get("/health")
def health():
    return {
        "status": "READY_FROZEN",
        "engine_version": ENGINE_VERSION,
        "bundle_format": BUNDLE_FORMAT,
        "bundle_sha256": pod.bundle_sha256,
        "indexed_entities": len(pod.db_ids),
        "admitted_lenses": pod.audit.admitted_lenses,
        "max_pairwise_spearman": round(pod.audit.max_pairwise_spearman, 4),
        "tau_cutoff": round(pod.audit.tau_cutoff, 4),
        "lens_sha256": pod.lens_hashes,
    }


@app.get("/audit")
def audit():
    return pod.to_sr11_7_audit_dict(local_egress_blocked=False)


@app.get("/similar/{entity_id}")
def similar_by_id(entity_id: str, top_k: int = Query(default=5, ge=1, le=1000)):
    res = pod.query_by_id(entity_id=entity_id, top_k=top_k)
    if res["status"] == "NOT_IN_CORPUS":
        raise HTTPException(status_code=404, detail=res)
    return res


@app.post("/match-window")
def match_window(req: LiveWindowRequest):
    try:
        return pod.query_live_events(events=req.events, top_k=req.top_k)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
