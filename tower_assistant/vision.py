"""Image analysis and artifact retrieval.

Images are only ever opened if they appear in the artifact catalogue (allow-list).
Field panels are reported as *field observations*; reference diagrams as
*reference only*.

Primary reader: Tesseract OCR (local, deterministic) + a colour check for the
amber advisory indicator. If OCR cannot read the model or warning on a field
panel, Gemini vision is used as a fallback (when an API key is available).
"""
from __future__ import annotations

import base64
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .knowledge import CODE_RE, extract_models, normalise_identifiers

ARTIFACT_ID_RE = re.compile(r"^(PANEL|DIAG)-\d{3}$")
MEASURE_RE = re.compile(r"^(TEMP|TEMPERATURE|HUMIDITY|SUPPLY|COOLING)\s*:\s*(.+)$", re.IGNORECASE)
SITE_CAPTION_RE = re.compile(r"Reported site:\s*([A-Z]{3})-([0-9OoIl]{3})", re.IGNORECASE)
_OCR_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1"})
HEADER_ID_RE = re.compile(r"\b(PANEL|DIAG)-\d{3}\b")


class ArtifactAccessError(ValueError):
    """Raised when a requested artifact is not in the allow-listed catalogue."""


@lru_cache(maxsize=1)
def load_catalogue() -> tuple[dict, ...]:
    return tuple(json.loads(config.ARTIFACT_CATALOGUE.read_text(encoding="utf-8")))


def catalogue_by_id() -> dict[str, dict]:
    return {a["artifact_id"]: a for a in load_catalogue()}


def resolve_artifact(ref: str) -> tuple[dict, Path]:
    """Validate an artifact ID or relative path and return (catalogue entry, absolute path).

    Only files listed in the catalogue, located inside images/, are permitted.
    """
    if not isinstance(ref, str) or not ref.strip():
        raise ArtifactAccessError("Empty artifact reference.")
    ref = ref.strip()
    entry = None
    if ARTIFACT_ID_RE.match(ref.upper()):
        entry = catalogue_by_id().get(ref.upper())
    else:
        norm = ref.replace("\\", "/")
        if ".." in norm.split("/") or norm.startswith("/") or ":" in norm:
            raise ArtifactAccessError(f"Path '{ref}' rejected: only catalogue-relative image paths are allowed.")
        norm = norm[2:] if norm.startswith("./") else norm
        for a in load_catalogue():
            if a["file_path"] == norm:
                entry = a
                break
    if entry is None:
        raise ArtifactAccessError(
            f"'{ref}' is not a catalogued artifact. Allowed: artifact IDs such as PANEL-001 / DIAG-002 "
            "or their exact catalogue file paths.")
    path = (config.ROOT / entry["file_path"]).resolve()
    images_root = config.IMAGES_DIR.resolve()
    if images_root not in path.parents or not path.is_file():
        raise ArtifactAccessError(f"Catalogued path for {entry['artifact_id']} is outside images/ or missing.")
    return entry, path


def search_catalogue(query: str = "", equipment_model: str | None = None,
                     category: str | None = None, site_id: str | None = None) -> list[dict]:
    """Metadata search (keyword overlap). Never returns panel warning/measurement values."""
    q_terms = {t for t in re.findall(r"[a-z0-9-]+", normalise_identifiers(query or "").lower()) if len(t) > 2}
    model = normalise_identifiers(equipment_model).upper() if equipment_model else None
    out = []
    for a in load_catalogue():
        if model and a["equipment_model"] != model:
            continue
        if category and a["category"] != category:
            continue
        if site_id and (a.get("site_id") or "").upper() != site_id.upper():
            continue
        hay = " ".join([a["artifact_id"], a["category"], a["equipment_model"], a["description"],
                        " ".join(a["tags"]), a.get("site_id") or ""]).lower()
        score = sum(1 for t in q_terms if t in hay)
        out.append((score, a))
    out.sort(key=lambda x: (-x[0], x[1]["artifact_id"]))
    return [a for s, a in out if s > 0 or not q_terms]


# ---------------------------------------------------------------------------
# Reading images
# ---------------------------------------------------------------------------
def _ocr(path: Path) -> str | None:
    cmd = config.find_tesseract()
    if not cmd:
        return None
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract.image_to_string(Image.open(path))


def _amber_indicator_visible(path: Path) -> bool:
    """Detect the amber advisory lamp by colour (OCR cannot read a lamp)."""
    arr = np.asarray(Image.open(path).convert("RGB")).astype(int)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    amber = (r > 200) & (g > 140) & (g < 200) & (b < 110)
    return int(amber.sum()) > 500


def _parse_panel_text(text: str) -> dict:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    fields: dict = {"model_label": None, "warning_code": None, "measured_value": None,
                    "caption_site_id": None, "header_artifact_id": None}
    for ln in lines:
        if not fields["header_artifact_id"]:
            m = HEADER_ID_RE.search(ln)
            if m:
                fields["header_artifact_id"] = m.group(0)
        if not fields["model_label"]:
            models = extract_models(ln)
            if models:
                fields["model_label"] = ln if len(ln) < 40 else models[0]
                fields["model"] = models[0]
        m = MEASURE_RE.match(ln)
        if m and not fields["measured_value"]:
            fields["measured_value"] = f"{m.group(1).upper()}: {m.group(2).strip()}"
        m = SITE_CAPTION_RE.search(ln)
        if m:
            # OCR commonly confuses 0/O and 1/I/l inside the numeric part.
            fields["caption_site_id"] = f"{m.group(1).upper()}-{m.group(2).translate(_OCR_DIGIT_FIX)}"
    # Warning code: first code-shaped token after the WARNING label.
    after = text.split("WARNING", 1)[1] if "WARNING" in text else ""
    m = CODE_RE.search(after.split("\n\n\n")[0] if after else "")
    if m and "WARNING: --" not in text:
        fields["warning_code"] = f"{m.group(1).upper()}-{m.group(2)}"
    return fields


def _gemini_read(path: Path) -> dict | None:
    """Fallback reader using Gemini vision. Returns parsed fields or None."""
    if not config.get_gemini_api_key():
        return None
    from langchain_core.messages import HumanMessage
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, temperature=0,
                                 google_api_key=config.get_gemini_api_key())
    b64 = base64.b64encode(path.read_bytes()).decode()
    prompt = ("Transcribe ONLY text that is visibly printed on this equipment panel image. "
              "Return compact JSON with keys model_label, warning_code, measured_value, "
              "caption_site_id, advisory_indicator_visible (true/false). Use null for anything not "
              "legible. Do not infer or guess values.")
    msg = HumanMessage(content=[{"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": f"data:image/png;base64,{b64}"}])
    raw = llm.invoke([msg]).content
    raw = raw if isinstance(raw, str) else json.dumps(raw)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def analyze_image(ref: str, use_vision_llm: bool = False) -> dict:
    """Read a catalogued image and return visible facts, clearly typed."""
    entry, path = resolve_artifact(ref)
    is_panel = entry["category"] == "field_panel"
    text = _ocr(path)
    method = "tesseract_ocr"
    fields = _parse_panel_text(text) if text else {}
    fields["advisory_indicator_visible"] = _amber_indicator_visible(path)

    needs_fallback = is_panel and (not fields.get("model") or not fields.get("warning_code"))
    if (use_vision_llm or needs_fallback or text is None):
        g = _gemini_read(path)
        if g:
            method = "gemini_vision" if text is None or needs_fallback else "tesseract_ocr+gemini_check"
            for k in ("model_label", "warning_code", "measured_value", "caption_site_id"):
                if g.get(k) and not fields.get(k):
                    fields[k] = g[k]
            if g.get("model_label") and not fields.get("model"):
                ms = extract_models(str(g["model_label"]))
                fields["model"] = ms[0] if ms else None

    result = {
        "artifact_id": entry["artifact_id"],
        "file_path": entry["file_path"],
        "evidence_type": "FIELD_OBSERVATION (simulated capture at one point in time)" if is_panel
                         else "REFERENCE_DIAGRAM (labels only; not a current site condition)",
        "read_method": method,
        "catalogue_metadata": {k: entry[k] for k in ("category", "equipment_model", "description", "site_id")},
    }
    if is_panel:
        result["visible"] = {
            "model_label": fields.get("model_label"),
            "model": fields.get("model"),
            "warning_code": fields.get("warning_code"),
            "measured_value": fields.get("measured_value"),
            "advisory_indicator_visible": fields["advisory_indicator_visible"],
            "caption_reported_site": fields.get("caption_site_id"),
        }
        notes = []
        mv = (fields.get("measured_value") or "")
        if mv.endswith("--"):
            notes.append("Measured-value field shows '--' (blank/dashed): no reading is displayed; "
                         "do not infer a value.")
        if fields.get("model") and fields["model"] != entry["equipment_model"]:
            notes.append(f"Visible model {fields['model']} differs from catalogue metadata "
                         f"{entry['equipment_model']}.")
        if not fields.get("warning_code"):
            notes.append("Warning code not legible - request a clearer photo or the explicit code.")
        notes.append("This image is a field observation only; it does not establish live telemetry, "
                     "internal conditions or the cause of the warning.")
        result["notes"] = notes
    else:
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        quantity = next((q for q in ("TEMPERATURE", "HUMIDITY", "SUPPLY STATUS")
                         if any(l.startswith(q) for l in lines)), None)
        result["labelled_fields"] = {
            "model_label": "top-left of the panel (shows the model name)",
            "warning_field": "first line of the display window ('WARNING: --' placeholder)",
            "measured_value": "lower part of the display window, under the "
                              f"{quantity or 'quantity'} label (placeholder '--' in the diagram)",
            "status_indicator": "amber lamp labelled ADVISORY, below the display window",
        }
        result["ocr_text"] = lines
        result["notes"] = ["Reference diagram: shows where fields appear; placeholders ('--') are not readings "
                           "and the diagram does not depict any installed unit's current condition."]
    return result
