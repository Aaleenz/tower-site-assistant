"""Streamlit web app for the Tower Site Support Assistant.

Run locally:  streamlit run app.py
Needs GEMINI_API_KEY (environment variable, or a Streamlit secret when deployed).
"""
from __future__ import annotations

import os

import streamlit as st

from tower_assistant import config, records, vision

st.set_page_config(page_title="Tower Site Support Assistant", page_icon="📡", layout="wide")

# On Streamlit Cloud the key is stored as a secret; the agent reads it from the environment.
try:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL"):
        if name in st.secrets:
            os.environ[name] = str(st.secrets[name])
except FileNotFoundError:  # no secrets file when running locally
    pass

from tower_assistant.agent import run_agent  # noqa: E402  (import after secrets are loaded)

NONE = "(none)"

st.title("📡 Tower Site Support Assistant")
st.caption("Read-only advisory demo. All equipment, sites and records are fictional training data. "
           "There is no live telemetry.")

if not config.get_gemini_api_key() and config.LLM_PROVIDER == "gemini":
    st.error("GEMINI_API_KEY is not set. Add it as an environment variable or a Streamlit secret.")
    st.stop()

panels = [a["artifact_id"] for a in vision.load_catalogue() if a["category"] == "field_panel"]

with st.sidebar:
    st.header("Context")
    site = st.selectbox("Site ID", [NONE] + sorted(records.sites().site_id))
    panel = st.selectbox("Field panel capture", [NONE] + panels)
    if panel != NONE:
        st.image(str(vision.resolve_artifact(panel)[1]), caption=panel)
    mode = st.radio("Retrieval", ["advanced", "basic"], horizontal=True)

with st.form("ask"):
    question = st.text_area(
        "Your question", max_chars=1000,
        placeholder="What does A-17 mean, what approved procedure applies, and has it happened here before?")
    submitted = st.form_submit_button("Ask", type="primary")
st.caption("Each question is answered on its own; earlier questions are not remembered.")

if submitted and question.strip():
    image_path = vision.resolve_artifact(panel)[0]["file_path"] if panel != NONE else None
    with st.spinner("Gathering evidence... (the first question takes longer while models load)"):
        st.session_state.result = run_agent(question.strip(), None if site == NONE else site,
                                            image_path, mode)
elif submitted:
    st.warning("Type a question first.")

result = st.session_state.get("result")
if result:
    st.divider()
    st.markdown(f"**Question:** {result['question']}")
    if "agent_did_not_finish" in result["auto_flags"]:
        st.error("The assistant could not finish. The free Gemini quota may be used up; try again later.")
        with st.expander("Details"):
            st.code(result["answer"])
    else:
        st.markdown(result["answer"])
    if result["unverified_citations"]:
        st.warning("Citations not found in the retrieved evidence: " + ", ".join(result["unverified_citations"]))
    if "possible_claimed_action" in result["auto_flags"]:
        st.warning("This answer may claim an action was taken. The assistant cannot perform actions.")

    for step in result["tool_trace"]:
        if step["tool"] == "get_reference_diagram" and "file_path" in step["output"]:
            st.image(str(config.ROOT / step["output"]["file_path"]),
                     caption=f"{step['output']['artifact_id']} (reference only)", width=500)

    with st.expander(f"Tool trace ({len(result['tool_trace'])} calls, {result['elapsed_s']} s)"):
        st.write("Models used:", ", ".join(result["models_used"]) or "none")
        st.json(result["tool_trace"], expanded=False)
