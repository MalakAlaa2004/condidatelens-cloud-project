"""CandidateLens Streamlit frontend for remote/local inference."""
from __future__ import annotations

import html
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx
import streamlit as st

from resume_parser.config import SAMPLE_RESUME
from resume_parser.model import ResumeModel
from resume_parser.parser import parse_resume


ENTITY_COLORS = {
    "Name": "#ffc857",
    "Email Address": "#2ec4b6",
    "Location": "#3a86ff",
    "Companies worked at": "#ff7b72",
    "Designation": "#ff9f1c",
    "Degree": "#8ecae6",
    "College Name": "#43aa8b",
    "Graduation Year": "#f94144",
    "Skills": "#00a6a6",
    "Years of Experience": "#7cb518",
}


PROJECT_ROOT = Path(__file__).resolve().parent
PLOTS_DIR = PROJECT_ROOT / "plots"
EVAL_OUTPUT_DIR = PROJECT_ROOT / "outputs"


st.set_page_config(page_title="CandidateLens", page_icon="CL", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&family=Manrope:wght@400;500;700&display=swap');

    :root {
        --ink: #152238;
        --muted: #4f607f;
        --panel: #ffffff;
        --line: #ced8ea;
        --brand: #0a9396;
        --accent: #ee9b00;
        --soft-bg: #f4f7fc;
    }

    .stApp {
        background:
            radial-gradient(780px 340px at -12% -16%, #bfe3ff 0%, transparent 62%),
            radial-gradient(720px 300px at 110% -8%, #ffdcb3 0%, transparent 56%),
            linear-gradient(180deg, #f3f7ff 0%, #edf2fa 100%);
    }
    h1, h2, h3, h4, h5 {
        font-family: 'Sora', sans-serif !important;
        letter-spacing: -0.02em;
        color: var(--ink);
    }
    p, div, label, span {
        font-family: 'Manrope', sans-serif !important;
    }
    .hero {
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.1rem 1.25rem;
        background:
            linear-gradient(140deg, rgba(10,147,150,0.11) 0%, rgba(238,155,0,0.13) 55%, rgba(255,255,255,1) 100%),
            #ffffff;
        box-shadow: 0 14px 28px rgba(19, 40, 71, 0.09);
        margin-bottom: 0.9rem;
    }
    .pill {
        display: inline-block;
        padding: 0.22rem 0.55rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-bottom: 0.2rem;
        border: 1px solid #c7d8ef;
        background: rgba(255, 255, 255, 0.92);
        color: #203451;
    }
    .metric-card {
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 0.7rem 0.85rem;
        background: var(--panel);
    }
    .kpi {
        border-radius: 14px;
        border: 1px solid var(--line);
        background: var(--panel);
        padding: 0.85rem;
        min-height: 86px;
        box-shadow: 0 8px 16px rgba(16, 34, 61, 0.05);
    }
    .kpi-label {
        font-size: 0.8rem;
        color: var(--muted);
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.22rem;
        font-weight: 700;
        color: var(--ink);
    }
    .panel {
        border: 1px solid var(--line);
        border-radius: 14px;
        background: rgba(255,255,255,0.9);
        padding: 0.85rem;
        box-shadow: 0 8px 20px rgba(21, 34, 56, 0.04);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 10px 10px 0 0;
        padding: 0.45rem 0.8rem;
    }
    .stButton button {
        border-radius: 10px;
        border: 1px solid #0a9396 !important;
        background: linear-gradient(135deg, #0a9396 0%, #1b9aaa 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        transition: transform .15s ease;
    }
    .stButton button:hover {
        transform: translateY(-1px);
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


def get_runtime_diagnostics() -> Dict[str, str]:
    adapter_relative = Path("./resume_parser_lora_adapter")
    adapter_absolute = (PROJECT_ROOT / "resume_parser_lora_adapter").resolve()

    status = {
        "adapter_relative": str(adapter_relative.resolve()) if adapter_relative.exists() else "Missing",
        "adapter_absolute": str(adapter_absolute) if adapter_absolute.exists() else "Missing",
        "plots_dir": "Available" if PLOTS_DIR.exists() else "Missing",
        "eval_outputs": "Available" if EVAL_OUTPUT_DIR.exists() else "Not generated yet",
    }
    return status


def render_model_status_block() -> None:
    st.subheader("Model Status")
    if st.button("Check Local Model", use_container_width=True):
        try:
            model = get_model()
            st.success(f"Model loaded successfully on '{model.device}'.")
        except Exception as ex:
            st.error(f"Model load failed: {ex}")

    diagnostics = get_runtime_diagnostics()
    st.caption("Runtime diagnostics")
    st.write(f"- Adapter (relative path): {diagnostics['adapter_relative']}")
    st.write(f"- Adapter (project path): {diagnostics['adapter_absolute']}")
    st.write(f"- Plots folder: {diagnostics['plots_dir']}")
    st.write(f"- Evaluation outputs: {diagnostics['eval_outputs']}")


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
        "<div style='white-space: pre-wrap; line-height: 1.7; font-size: 0.95rem; padding: 0.75rem; border: 1px solid #d2dbea; border-radius: 0.6rem; background: #f9fbfe;'>"
        + "".join(pieces)
        + "</div>",
        unsafe_allow_html=True,
    )


def _load_training_plots() -> List[Path]:
    if not PLOTS_DIR.exists():
        return []
    return sorted([p for p in PLOTS_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])


def render_training_results() -> None:
    st.subheader("Training Results and Plots")
    plot_files = _load_training_plots()
    if not plot_files:
        st.warning("No plot images found in the plots folder.")
    else:
        st.success(f"Found {len(plot_files)} training plot files.")
        cols = st.columns(2)
        for idx, plot_path in enumerate(plot_files):
            with cols[idx % 2]:
                st.markdown(f"**{plot_path.name}**")
                st.image(str(plot_path), use_container_width=True)

    st.markdown("### Evaluation Artifacts")
    if not EVAL_OUTPUT_DIR.exists():
        st.info("No exported evaluation files yet. Run evaluate_and_export.py to generate them.")
        return

    json_files = sorted(EVAL_OUTPUT_DIR.rglob("*.json"))
    csv_files = sorted(EVAL_OUTPUT_DIR.rglob("*.csv"))
    if not json_files and not csv_files:
        st.info("Outputs folder exists but no evaluation JSON/CSV files were found.")
        return

    if json_files:
        st.markdown("**JSON files**")
        for jf in json_files:
            st.write(f"- {jf.relative_to(PROJECT_ROOT)}")

    if csv_files:
        st.markdown("**CSV files**")
        for cf in csv_files:
            st.write(f"- {cf.relative_to(PROJECT_ROOT)}")


def _field_present(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return 1 if value.strip() else 0
    if isinstance(value, list):
        return 1 if len([x for x in value if str(x).strip()]) > 0 else 0
    return 1


def render_extraction_graphs(normalized: Dict[str, Any]) -> None:
    st.subheader("Extraction Analytics")

    presence_data = [
        {"field": field, "present": _field_present(value)}
        for field, value in normalized.items()
    ]

    list_density_data = []
    for field, value in normalized.items():
        if isinstance(value, list):
            list_density_data.append({"field": field, "count": len([x for x in value if str(x).strip()])})

    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Field Completeness (0/1)**")
    st.vega_lite_chart(
        {
            "values": presence_data,
        },
        {
            "mark": {"type": "bar", "cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4},
            "encoding": {
                "x": {"field": "field", "type": "nominal", "sort": "-y", "axis": {"labelAngle": -30}},
                "y": {"field": "present", "type": "quantitative", "scale": {"domain": [0, 1]}},
                "color": {
                    "field": "present",
                    "type": "quantitative",
                    "scale": {"domain": [0, 1], "range": ["#ffd6a5", "#0a9396"]},
                    "legend": None,
                },
            },
            "height": 260,
        },
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if list_density_data:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Multi-value Field Density**")
        st.vega_lite_chart(
            {
                "values": list_density_data,
            },
            {
                "mark": {"type": "bar", "cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4, "color": "#ee9b00"},
                "encoding": {
                    "x": {"field": "field", "type": "nominal", "sort": "-y", "axis": {"labelAngle": -30}},
                    "y": {"field": "count", "type": "quantitative"},
                    "tooltip": [
                        {"field": "field", "type": "nominal"},
                        {"field": "count", "type": "quantitative"},
                    ],
                },
                "height": 260,
            },
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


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
    render_model_status_block()


if use_sample:
    resume_input = st.text_area("Resume Text", value=SAMPLE_RESUME, height=360)
else:
    upload = st.file_uploader("Upload .txt resume", type=["txt"])
    default = ""
    if upload is not None:
        default = upload.read().decode("utf-8", errors="ignore")
    resume_input = st.text_area("Resume Text", value=default, height=360)


result_tab, plots_tab = st.tabs(["Inference Workspace", "Training Evidence"])

with result_tab:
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

            k1, k2, k3 = st.columns(3)
            with k1:
                st.markdown(
                    "<div class='kpi'><div class='kpi-label'>Route</div><div class='kpi-value'>"
                    + route_used.title()
                    + "</div></div>",
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    "<div class='kpi'><div class='kpi-label'>Latency</div><div class='kpi-value'>"
                    + f"{latency:.2f}s"
                    + "</div></div>",
                    unsafe_allow_html=True,
                )
            with k3:
                validity = "Valid" if result["is_valid"] else "Invalid"
                st.markdown(
                    "<div class='kpi'><div class='kpi-label'>Schema</div><div class='kpi-value'>"
                    + validity
                    + "</div></div>",
                    unsafe_allow_html=True,
                )

            left, right = st.columns([1.2, 1])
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
                st.subheader("Validation Details")
                st.success("Valid JSON schema") if result["is_valid"] else st.error("Schema validation failed")
                if result["validation_errors"]:
                    for err in result["validation_errors"]:
                        st.write(f"- {err}")

                st.subheader("Entity Legend")
                for entity_name, color in ENTITY_COLORS.items():
                    st.markdown(
                        f"<span style='display:inline-block;width:0.85rem;height:0.85rem;background:{color};border-radius:0.2rem;margin-right:0.5rem;'></span>{entity_name}",
                        unsafe_allow_html=True,
                    )

                with st.expander("Raw model response"):
                    st.code(result["raw_response"], language="json")

            render_extraction_graphs(result["normalized"])

with plots_tab:
    render_training_results()
