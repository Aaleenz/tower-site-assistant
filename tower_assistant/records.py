"""Read-only lookups over the synthetic site register and incident history."""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from . import config
from .knowledge import KNOWN_MODELS, normalise_identifiers

SITE_ID_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
CODE_ID_RE = re.compile(r"^[A-Z]-\d{2}$")

DATASET_NOTE = ("Synthetic historical records only - not live telemetry. Historical findings are not "
                "confirmed explanations of a new incident, and closure of a past case does not "
                "establish resolution of a new complaint.")


@lru_cache(maxsize=1)
def sites() -> pd.DataFrame:
    return pd.read_csv(config.SITE_REGISTER, dtype=str).fillna("")


@lru_cache(maxsize=1)
def incidents() -> pd.DataFrame:
    return pd.read_csv(config.INCIDENT_HISTORY, dtype=str).fillna("")


def _clean_site(site_id: str) -> str:
    s = (site_id or "").strip().upper()
    if not SITE_ID_RE.match(s):
        raise ValueError(f"Invalid site ID format '{site_id}'. Expected e.g. LHR-045.")
    return s


def lookup_site(site_id: str) -> dict:
    s = _clean_site(site_id)
    row = sites()[sites().site_id == s]
    if row.empty:
        return {"site_id": s, "found": False,
                "message": f"No site {s} in the supplied site register (24 synthetic sites)."}
    r = row.iloc[0].to_dict()
    return {"found": True, **r,
            "note": "Register shows the RECORDED installation; a submitted photo shows only what is "
                    "visible. If they disagree, flag the conflict and request verification (TG-08/EM-01)."}


def lookup_incidents(site_id: str, warning_code: str | None = None,
                     equipment_model: str | None = None) -> dict:
    s = _clean_site(site_id)
    df = incidents()[incidents().site_id == s]
    filters = {"site_id": s}
    if equipment_model:
        m = normalise_identifiers(equipment_model).strip().upper()
        if m not in KNOWN_MODELS:
            raise ValueError(f"Unknown equipment model '{equipment_model}'. Known: {sorted(KNOWN_MODELS)}")
        df = df[df.equipment_model == m]
        filters["equipment_model"] = m
    if warning_code:
        c = normalise_identifiers(warning_code).strip().upper()
        if not CODE_ID_RE.match(c):
            raise ValueError(f"Invalid warning code '{warning_code}'. Expected e.g. A-17.")
        df = df[df.warning_code == c]
        filters["warning_code"] = c

    all_at_site = incidents()[incidents().site_id == s]
    result = {
        "filters": filters,
        "match_count": int(len(df)),
        "matches": df.to_dict(orient="records"),
        # Non-matching records at the same site, so the answer can say e.g.
        # "INC-0006 is A-18, not A-17" instead of silently ignoring them.
        "non_matching_incidents_at_site": all_at_site[~all_at_site.incident_id.isin(df.incident_id)][
            ["incident_id", "equipment_model", "warning_code", "observed_date", "status"]
        ].to_dict(orient="records") if (warning_code or equipment_model) else [],
        "note": DATASET_NOTE,
    }
    if df.empty:
        result["message"] = (f"No matching record exists in the supplied dataset for {filters}. "
                             "This does not mean the event has never occurred (TG-06).")
    return result
