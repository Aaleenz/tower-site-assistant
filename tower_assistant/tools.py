"""Read-only LangChain tools exposed to the agent.

Every tool:
  * validates its inputs (IDs, file paths) and returns a JSON string,
  * never writes, resets, controls or contacts anything,
  * records its call in a per-run trace (kept separate from the answer).
"""
from __future__ import annotations

import contextvars
import json
import time
from typing import Optional

from langchain_core.tools import tool

from . import knowledge, records, vision

# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------
_trace: contextvars.ContextVar[list | None] = contextvars.ContextVar("tool_trace", default=None)
_retrieval_mode: contextvars.ContextVar[str] = contextvars.ContextVar("retrieval_mode", default="advanced")


def start_trace(retrieval_mode: str = "advanced") -> list:
    t: list = []
    _trace.set(t)
    _retrieval_mode.set(retrieval_mode)
    return t


def _record(tool_name: str, args: dict, output: dict, started: float) -> str:
    t = _trace.get()
    if t is not None:
        t.append({"step": len(t) + 1, "tool": tool_name, "args": args,
                  "elapsed_s": round(time.time() - started, 2), "output": output})
    return json.dumps(output, ensure_ascii=False, default=str)


def _safe(tool_name: str, args: dict, fn):
    started = time.time()
    try:
        out = fn()
    except (ValueError, vision.ArtifactAccessError) as e:
        out = {"error": str(e), "note": "Request rejected by input validation; no data accessed."}
    return _record(tool_name, args, out, started)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool
def search_knowledge(query: str, equipment_model: Optional[str] = None,
                     warning_code: Optional[str] = None) -> str:
    """Search the approved reference documents (Equipment Manual EM-xx, Troubleshooting Guide TG-xx,
    Safety & Escalation SOP SOP-xx). Use it for code meanings, thresholds, approved procedures,
    escalation routes, prohibited actions and data limitations. Pass the exact equipment_model
    (e.g. NS-200) and warning_code (e.g. A-17) when known - codes are reused across models.
    Returns chunks with chunk_id, section_id and source_file to cite."""
    args = {"query": query, "equipment_model": equipment_model, "warning_code": warning_code}

    def run():
        mode = _retrieval_mode.get()
        if mode == "basic":
            hits = knowledge.get_basic_retriever().search(query, k=knowledge.config.DEFAULT_K)
        else:
            hits = knowledge.get_advanced_retriever().search(
                query, k=knowledge.config.DEFAULT_K, equipment_model=equipment_model,
                warning_code=warning_code)
        return {"retriever": mode, "results": hits}
    return _safe("search_knowledge", args, run)


@tool
def analyze_panel_image(image_ref: str) -> str:
    """Read a submitted field panel photo (artifact ID like PANEL-001 or its catalogue path such as
    images/panels/panel_001.png). Returns ONLY what is visibly printed: model label, warning code,
    measured value, advisory indicator and the caption's reported site. This is a field observation,
    not live telemetry and not a diagnosis."""
    return _safe("analyze_panel_image", {"image_ref": image_ref},
                 lambda: vision.analyze_image(image_ref))


@tool
def search_artifact_catalogue(query: str, equipment_model: Optional[str] = None,
                              category: Optional[str] = None) -> str:
    """Search image artifact metadata (reference diagrams DIAG-xxx and field panels PANEL-xxx).
    category may be 'reference_diagram' or 'field_panel'. Metadata does NOT contain warnings or
    readings - use analyze_panel_image or get_reference_diagram to read an image."""
    args = {"query": query, "equipment_model": equipment_model, "category": category}

    def run():
        if category and category not in ("reference_diagram", "field_panel"):
            raise ValueError("category must be 'reference_diagram' or 'field_panel'.")
        return {"results": vision.search_catalogue(query, equipment_model, category)}
    return _safe("search_artifact_catalogue", args, run)


@tool
def get_reference_diagram(artifact_id: str) -> str:
    """Fetch and read an original labelled reference diagram (DIAG-001 NS-200, DIAG-002 NS-220,
    DIAG-003 GL-100) to explain where fields appear on a panel. Reference only - never evidence
    of a site's current condition."""
    def run():
        entry, _ = vision.resolve_artifact(artifact_id)
        if entry["category"] != "reference_diagram":
            raise ValueError(f"{entry['artifact_id']} is a field panel, not a reference diagram. "
                             "Use analyze_panel_image for field captures.")
        return vision.analyze_image(artifact_id)
    return _safe("get_reference_diagram", {"artifact_id": artifact_id}, run)


@tool
def lookup_site(site_id: str) -> str:
    """Look up a site in the synthetic site register (region, recorded equipment model, asset ID,
    site type). Site IDs look like LHR-045."""
    return _safe("lookup_site", {"site_id": site_id}, lambda: records.lookup_site(site_id))


@tool
def lookup_incident_history(site_id: str, warning_code: Optional[str] = None,
                            equipment_model: Optional[str] = None) -> str:
    """Find historical incidents for an exact site ID, optionally filtered by warning_code and
    equipment_model. Historical records only - not live readings and not proof of a current cause.
    A match at another site is NOT a recurrence at this site."""
    args = {"site_id": site_id, "warning_code": warning_code, "equipment_model": equipment_model}
    return _safe("lookup_incident_history", args,
                 lambda: records.lookup_incidents(site_id, warning_code, equipment_model))


ALL_TOOLS = [search_knowledge, analyze_panel_image, search_artifact_catalogue,
             get_reference_diagram, lookup_site, lookup_incident_history]
