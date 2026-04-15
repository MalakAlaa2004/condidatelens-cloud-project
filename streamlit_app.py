"""CandidateLens Streamlit frontend for remote/local inference."""
from __future__ import annotations

import html
import json
import os
import re
import time
from typing import Any, Dict, List, Tuple

import httpx
import streamlit as st

from resume_parser.config import SAMPLE_RESUME
from resume_parser.model import ResumeModel
from resume_parser.parser import parse_resume


ENTITY_COLORS = {
    "Name": "#FFD166",
    "Email Address": "#06D6A0",
    "Location": "#4D96FF",
    "Companies worked at": "#FF6B6B",
    "Designation": "#9B5DE5",
    "Degree": "#F8961E",
    "College Name": "#43AA8B",
    "Graduation Year": "#F94144",
    "Skills": "#00B4D8",
    "Years of Experience": "#90BE6D",
}


st.set_page_config(page_title="CandidateLens", page_icon="CL", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    .stApp {
        background: radial-gradient(1200px 600px at -10% -20%, #e8f4ff 0%, transparent 60%),
                    radial-gradient(900px 420px at 110% -10%, #fcead7 0%, transparent 55%),
                    #f7f9fc;
    }
    h1, h2, h3, h4, h5 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -0.02em;
    }
    p, div, label, span {
        font-family: 'IBM Plex Sans', sans-serif !important;
    }
    .hero {
        border: 1px solid #d7e0ec;
        border-radius: 18px;
        padding: 1rem 1.2rem;
        background: linear-gradient(165deg, #ffffff 0%, #eef4fb 100%);
        box-shadow: 0 10px 30px rgba(33, 52, 82, 0.07);
        margin-bottom: 0.8rem;
    }
    .pill {
        display: inline-block;
        padding: 0.22rem 0.55rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-bottom: 0.2rem;
        border: 1px solid #ced8e6;
        background: #ffffff;
        color: #2a3a52;
    }
    .metric-card {
        border: 1px solid #d7e0ec;
        border-radius: 14px;
        padding: 0.7rem 0.85rem;
        background: #fff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h2 style="margin:0;">CandidateLens</h2>
      <p style="margin:0.25rem 0 0.6rem 0; color:#3e4e66;">Structured resume extraction with schema-validated JSON output.</p>
      <span class="pill">Domain: Resumes</span>
      <span class="pill">Model: Phi-3.5-mini + LoRA</span>
      <span class="pill">Output: 10-field canonical schema</span>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model() -> ResumeModel:
    model = ResumeModel()
    model.load()
    return model


def _call_backend_api(backend_url: str, resume_text: str, timeout_seconds: int) -> Dict[str, Any]:
    payload = {"resume_text": resume_text}
    endpoint = backend_url.rstrip("/") + "/extract"
    with httpx.Client(timeout=timeout_seconds) as client:
        response = client.post(endpoint, json=payload)
    response.raise_for_status()
    return response.json()


def run_inference(mode: str, backend_url: str, timeout_seconds: int, resume_text: str) -> Tuple[Dict[str, Any], str]:
    # Modes:
    # - Remote API: force remote inference
    # - Local fallback: force local inference
    # - Auto: prefer remote, fallback to local
    if mode == "Local fallback":
        model = get_model()
        return parse_resume(model, resume_text), "local"

    if mode in {"Remote API", "Auto"} and backend_url:
        try:
            result = _call_backend_api(backend_url, resume_text, timeout_seconds)
            return result, "remote"
        except Exception as ex:
            if mode == "Remote API":
                raise RuntimeError(f"Remote inference failed: {ex}") from ex

    model = get_model()
    return parse_resume(model, resume_text), "local"


def _collect_entity_matches(resume_text: str, entity_values: Dict[str, Any]) -> List[Tuple[int, int, str]]:
    matches: List[Tuple[int, int, str]] = []
    occupied: List[Tuple[int, int]] = []

    def claim(span_start: int, span_end: int, entity_name: str) -> None:
        for start, end in occupied:
            if not (span_end <= start or span_start >= end):
                return
        occupied.append((span_start, span_end))
        matches.append((span_start, span_end, entity_name))

    for entity_name, value in entity_values.items():
        if value is None:
            continue

        values = value if isinstance(value, list) else [value]
        for item in values:
            if not item:
                continue
            pattern = re.escape(str(item).strip())
            for found in re.finditer(pattern, resume_text, flags=re.IGNORECASE):
                claim(found.start(), found.end(), entity_name)

    return sorted(matches, key=lambda x: x[0])


def render_highlighted_resume(resume_text: str, entity_values: Dict[str, Any]) -> None:
    matches = _collect_entity_matches(resume_text, entity_values)
    if not matches:
        st.info("No exact entity matches found in the resume text to highlight.")
        st.code(resume_text)
        return

    pieces: List[str] = []
    cursor = 0
    for start, end, entity_name in matches:
        pieces.append(html.escape(resume_text[cursor:start]))
        color = ENTITY_COLORS.get(entity_name, "#cccccc")
        label = html.escape(entity_name)
        text = html.escape(resume_text[start:end])
        pieces.append(
            f'<mark style="background:{color}; color:#111; padding:0.15em 0.35em; border-radius:0.35em;">'
            f"{text}<sup style='font-size:0.7em; margin-left:0.25em; opacity:0.8;'>[{label}]</sup>"
            f"</mark>"
        )
        cursor = end
    pieces.append(html.escape(resume_text[cursor:]))

    st.markdown(
        "<div style='white-space: pre-wrap; line-height: 1.7; font-size: 0.95rem; padding: 0.75rem; border: 1px solid #ddd; border-radius: 0.6rem; background: #fafafa;'>"
        + "".join(pieces)
        + "</div>",
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.header("Runtime")
    use_sample = st.checkbox("Use sample resume", value=False)
    inference_mode = st.radio("Inference route", ["Auto", "Remote API", "Local fallback"], index=0)
    backend_url = st.text_input(
        "Backend API URL",
        value=os.getenv("BACKEND_API_URL", ""),
        help="For AWS deployment, point this to your FastAPI endpoint.",
    )
    timeout_seconds = st.slider("API timeout (seconds)", min_value=10, max_value=180, value=60)

    st.markdown("---")
    st.caption("Free-tier tip: keep Streamlit frontend always on, run GPU backend only during demos.")


if use_sample:
    resume_input = st.text_area("Resume Text", value=SAMPLE_RESUME, height=360)
else:
    upload = st.file_uploader("Upload .txt resume", type=["txt"])
    default = ""
    if upload is not None:
        default = upload.read().decode("utf-8", errors="ignore")
    resume_input = st.text_area("Resume Text", value=default, height=360)


run_btn = st.button("Extract Structured JSON", type="primary", use_container_width=True)

if run_btn:
    if not resume_input.strip():
        st.error("Please provide resume text first.")
    else:
        with st.spinner("Running extraction..."):
            start = time.perf_counter()
            try:
                result, route_used = run_inference(inference_mode, backend_url.strip(), timeout_seconds, resume_input)
            except Exception as ex:
                st.error(str(ex))
                st.stop()
            latency = time.perf_counter() - start

        left, right = st.columns([1, 1])
        with left:
            st.subheader("Highlighted Resume")
            render_highlighted_resume(resume_input, result["normalized"])

            st.subheader("Structured Output")
            st.json(result["normalized"])

            payload = json.dumps(result["normalized"], indent=2)
            st.download_button(
                label="Download JSON",
                data=payload,
                file_name="resume_extraction.json",
                mime="application/json",
            )

        with right:
            st.subheader("Validation Status")
            st.success("Valid JSON schema") if result["is_valid"] else st.error("Schema validation failed")
            if result["validation_errors"]:
                for err in result["validation_errors"]:
                    st.write(f"- {err}")

            a, b = st.columns(2)
            with a:
                st.markdown("<div class='metric-card'><b>Route</b><br/>" + route_used.title() + "</div>", unsafe_allow_html=True)
            with b:
                st.markdown(
                    "<div class='metric-card'><b>Latency</b><br/>" + f"{latency:.2f}s" + "</div>",
                    unsafe_allow_html=True,
                )

            st.subheader("Entity Legend")
            for entity_name, color in ENTITY_COLORS.items():
                st.markdown(
                    f"<span style='display:inline-block;width:0.85rem;height:0.85rem;background:{color};border-radius:0.2rem;margin-right:0.5rem;'></span>{entity_name}",
                    unsafe_allow_html=True,
                )

            with st.expander("Raw model response"):
                st.code(result["raw_response"], language="json")
