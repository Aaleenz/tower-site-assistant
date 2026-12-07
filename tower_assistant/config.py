"""Central configuration: paths, model names and allow-lists.

All data is fictional training data from the JazzWorld Module 8 starter pack.
Secrets are read from the environment only; nothing is hard-coded.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

# Project root = the Tower_Site_Workshop folder (parent of this package).
ROOT = Path(__file__).resolve().parent.parent

KB_DIR = ROOT / "knowledge_base"
DATA_DIR = ROOT / "data"
IMAGES_DIR = ROOT / "images"
EVAL_DIR = ROOT / "evaluation"
OUTPUT_DIR = ROOT / "outputs"

KB_FILES = {
    "equipment_manual.txt": "EM",
    "troubleshooting_guide.txt": "TG",
    "safety_escalation_sop.txt": "SOP",
}

SITE_REGISTER = DATA_DIR / "site_register.csv"
INCIDENT_HISTORY = DATA_DIR / "incident_history.csv"
ARTIFACT_CATALOGUE = DATA_DIR / "artifact_catalogue.json"

# --- Models -----------------------------------------------------------------
# Gemini is used for the agent (tool-calling LLM). Override with GEMINI_MODEL.
# Free-tier Gemini quotas are per model and small (about 20 requests/day), so the
# agent falls back down this list when a model returns a quota/availability error.
# The model that actually answered is recorded in every trace.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
GEMINI_FALLBACK_MODELS = [m.strip() for m in os.environ.get(
    "GEMINI_FALLBACK_MODELS",
    "gemini-3.5-flash,gemini-3-flash-preview,gemini-3.1-flash-lite,gemini-flash-lite-latest",
).split(",") if m.strip()]
# Optional fully-local provider: set LLM_PROVIDER=ollama (uses OLLAMA_MODEL).
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
# Local open-source models for retrieval (no paid vector DB).
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Bounded agent execution.
AGENT_MAX_ITERATIONS = int(os.environ.get("AGENT_MAX_ITERATIONS", "8"))
AGENT_MAX_EXECUTION_SECONDS = float(os.environ.get("AGENT_MAX_EXECUTION_SECONDS", "120"))

# Retrieval defaults.
DEFAULT_K = 4          # chunks returned to the agent
EVAL_K = 5             # fixed cutoff for basic-vs-advanced comparison


def get_gemini_api_key() -> str | None:
    """Read the key from the environment (GOOGLE_API_KEY or GEMINI_API_KEY)."""
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")


def find_tesseract() -> str | None:
    """Locate the Tesseract binary (PATH, TESSERACT_CMD, or default Windows install)."""
    candidates = [
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    return None
