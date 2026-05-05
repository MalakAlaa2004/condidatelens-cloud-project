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
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Inter:wght@400;500;600&display=swap');

    :root {
        --ink: #cbd5e1;
        --muted: #94a3b8;
        --panel: rgba(30, 41, 59, 0.65);
        --line: rgba(255, 255, 255, 0.1);
        --brand: #38bdf8;
        --accent: #818cf8;
        --soft-bg: #0f172a;
    }

    /* Core Application Background */
    .stApp {
        background-color: #020617;
        background-image: 
            radial-gradient(at 0% 0%, hsla(253,16%,7%,1) 0, transparent 50%), 
            radial-gradient(at 50% 0%, hsla(225,39%,30%,0.2) 0, transparent 50%), 
            radial-gradient(at 100% 0%, hsla(339,49%,30%,0.2) 0, transparent 50%);
        color: var(--ink);
    }
    
    .stApp > header { background-color: transparent !important; }

    /* Typography */
    h1, h2, h3, h4, h5 {
        font-family: 'Outfit', sans-serif !important;
        letter-spacing: -0.02em;
        color: #f8fafc !important;
    }
    
    p, label, .stMarkdown {
        font-family: 'Inter', sans-serif;
        color: var(--ink);
    }
    
    /* Hero Section */
    .hero {
        border: 1px solid var(--line);
        border-radius: 24px;
        padding: 2.5rem 3rem;
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.1) 0%, rgba(129, 140, 248, 0.15) 100%);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
        margin-bottom: 2.5rem;
        position: relative;
        overflow: hidden;
    }
    
    .hero::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; bottom: 0;
        border-radius: 24px;
        padding: 2px;
        background: linear-gradient(135deg, rgba(255,255,255,0.2), rgba(255,255,255,0));
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
    }
    
    .hero h2 {
        font-size: 2.8rem;
        background: -webkit-linear-gradient(45deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }

    /* Meta Pills */
    .pill {
        display: inline-flex;
        align-items: center;
        padding: 0.4rem 1rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.5rem;
        margin-top: 1.2rem;
        border: 1px solid rgba(255, 255, 255, 0.15);
        background: rgba(15, 23, 42, 0.6);
        color: #e2e8f0 !important;
        backdrop-filter: blur(4px);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: all 0.2s ease;
    }
    
    .pill:hover {
        background: rgba(30, 41, 59, 0.8);
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.4);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.2);
    }

    /* KPI Cards */
    .kpi {
        border-radius: 16px;
        border: 1px solid var(--line);
        background: var(--panel);
        padding: 1.5rem;
        min-height: 110px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        text-align: center;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    
    .kpi:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.3);
        border-color: rgba(56, 189, 248, 0.3);
    }

    .kpi-label {
        font-size: 0.75rem;
        color: var(--muted) !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.75rem;
        font-weight: 700;
    }

    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f8fafc !important;
        font-family: 'Outfit', sans-serif;
        line-height: 1.2;
    }

    /* Content Panels */
    .panel {
        border: 1px solid var(--line);
        border-radius: 16px;
        background: var(--panel);
        padding: 1.5rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        margin-bottom: 1.5rem;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
        padding-bottom: 4px;
    }

    .stTabs [data-baseweb="tab"] {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid var(--line);
        border-bottom: none;
        border-radius: 12px 12px 0 0;
        padding: 0.75rem 1.5rem;
        color: var(--muted);
        transition: all 0.2s ease;
    }
    
    .stTabs [aria-selected="true"] {
        background: rgba(30, 41, 59, 0.8) !important;
        color: #f8fafc !important;
        border-color: rgba(56, 189, 248, 0.5) !important;
        border-bottom: 2px solid #38bdf8 !important;
    }

    /* Buttons */
    .stButton button {
        border-radius: 12px;
        border: none !important;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%) !important;
        color: #ffffff !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        padding: 0.6rem 1.2rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 14px rgba(56, 189, 248, 0.3) !important;
    }

    .stButton button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(56, 189, 248, 0.5) !important;
        background: linear-gradient(135deg, #7dd3fc 0%, #a5b4fc 100%) !important;
    }
    
    /* Code and Markdown specifics */
    .stMarkdown p {
        font-size: 1.05rem;
        line-height: 1.7;
    }
    
    /* Sidebar */
    .stSidebar {
        background-color: rgba(15, 23, 42, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h2 style="margin:0;">CandidateLens</h2>
      <p style="margin:0.5rem 0 0.5rem 0; color:#cbd5e1; font-size:1.15rem; max-width:650px;">
        Structured resume extraction powered by a fine-tuned LoRA adapter. Upload a resume to instantly generate a schema-validated candidate profile.
      </p>
      <div style="margin-top: 1.2rem;">
          <span class="pill">Domain: Resumes</span>
          <span class="pill">Model: Phi-3.5-mini + LoRA</span>
          <span class="pill">Output: 10-field Schema JSON</span>
      </div>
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
    return {}


def render_model_status_block() -> None:
    pass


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
        "<div style='white-space: pre-wrap; line-height: 1.8; font-size: 1rem; padding: 1.5rem; border: 1px solid rgba(255,255,255,0.1); border-radius: 16px; background: rgba(30, 41, 59, 0.6); backdrop-filter: blur(12px); color: #e2e8f0;'>"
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
        st.markdown("### JSON Evaluation Outputs")
        for jf in json_files:
            with st.expander(str(jf.relative_to(PROJECT_ROOT))):
                try:
                    with open(jf, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    st.json(data)
                except Exception as e:
                    st.error(f"Could not read {jf.name}: {e}")

    if csv_files:
        st.markdown("### CSV Evaluation Outputs")
        import pandas as pd
        for cf in csv_files:
            with st.expander(str(cf.relative_to(PROJECT_ROOT))):
                try:
                    df = pd.read_csv(cf)
                    st.dataframe(df, use_container_width=True)
                except Exception as e:
                    st.error(f"Could not read {cf.name}: {e}")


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

    import pandas as pd

    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Field Completeness (0/1)**")
    df_presence = pd.DataFrame(presence_data)
    if not df_presence.empty:
        st.bar_chart(df_presence, x="field", y="present", color="#0a9396", horizontal=False)
    st.markdown("</div>", unsafe_allow_html=True)

    if list_density_data:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Multi-value Field Density**")
        df_density = pd.DataFrame(list_density_data)
        if not df_density.empty:
            st.bar_chart(df_density, x="field", y="count", color="#ee9b00", horizontal=False)
        st.markdown("</div>", unsafe_allow_html=True)


with st.sidebar:
    st.header("Resume Input")
    use_sample = st.checkbox("Use sample resume", value=False)
    
    # 🌩️ Advanced Settings Moved to Sidebar
    with st.expander("Runtime Settings"):
        timeout_seconds = st.slider("API timeout (seconds)", min_value=30, max_value=600, value=300)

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



result_tab, search_tab, manage_tab, review_tab, plots_tab = st.tabs(["Inference Workspace", "Candidate Search", "Candidate Management", "Admin Review Queue", "Training Evidence"])

# ── Session-state candidate pool (FR4) ──────────────────────────────
if "candidate_pool" not in st.session_state:
    st.session_state.candidate_pool = []


def _add_to_candidate_pool(normalized: Dict[str, Any]) -> None:
    """Append a successfully extracted profile to the session candidate pool."""
    # Avoid duplicate entries (match on name + email)
    key = (
        (normalized.get("Name") or "").strip().lower(),
        (normalized.get("Email Address") or "").strip().lower(),
    )
    for existing in st.session_state.candidate_pool:
        existing_key = (
            (existing.get("Name") or "").strip().lower(),
            (existing.get("Email Address") or "").strip().lower(),
        )
        if key == existing_key and key != ("", ""):
            return
    st.session_state.candidate_pool.append(normalized)


def _execute_inference_flow(url: str, mode_label: str, r_text: str) -> None:
    # This helper will be used by both tabs
    if not r_text.strip():
        st.error("Please provide resume text first.")
        return

    st.markdown(f"### Results ({mode_label})")
    with st.spinner(f"Inference in progress on {mode_label}..."):
        start = time.perf_counter()
        try:
            result, route_used = run_inference("Remote API", url.strip(), timeout_seconds, r_text)
        except Exception as ex:
            st.error(f"Inference failed: {ex}")
            return
        latency = time.perf_counter() - start

    # Auto-add valid extractions
    if result["is_valid"]:
        _add_to_candidate_pool(result["normalized"])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"<div class='kpi'><div class='kpi-label'>Backend</div><div class='kpi-value'>{mode_label}</div></div>", unsafe_allow_html=True)
    with k2:
        st.markdown(f"<div class='kpi'><div class='kpi-label'>Latency</div><div class='kpi-value'>{latency:.2f}s</div></div>", unsafe_allow_html=True)
    with k3:
        validity = "Valid" if result["is_valid"] else "Invalid"
        st.markdown(f"<div class='kpi'><div class='kpi-label'>Schema</div><div class='kpi-value'>{validity}</div></div>", unsafe_allow_html=True)
    with k4:
        confidence = result.get("confidence_score", 0)
        color = "green" if confidence >= 80 else "red"
        st.markdown(f"<div class='kpi'><div class='kpi-label'>Confidence</div><div class='kpi-value' style='color:{color}'>{confidence}%</div></div>", unsafe_allow_html=True)

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Highlighted Resume")
        render_highlighted_resume(r_text, result["normalized"])
        st.subheader("Structured Output")
        st.json(result["normalized"])

    with right:
        st.subheader("Entity Legend")
        for entity_name, color in ENTITY_COLORS.items():
            st.markdown(f"<span style='display:inline-block;width:0.85rem;height:0.85rem;background:{color};border-radius:0.2rem;margin-right:0.5rem;'></span>{entity_name}", unsafe_allow_html=True)

    render_extraction_graphs(result["normalized"])
    st.markdown("---")


with result_tab:
    st.subheader("🚀 Production Inference Engine")
    st.success("Connected to High-Performance AWS Fargate Cluster (8 vCPU / 32GB RAM).")
    
    fargate_url = "http://candid-Backe-0vMm7VXV4Bs3-2074004197.us-east-1.elb.amazonaws.com:8000"
    
    col1, col2 = st.columns([2, 1])
    with col1:
        run_fargate = st.button("🚀 Start Deep Extraction", type="primary", use_container_width=True)
    with col2:
        st.info("⚡ Beast Mode Active")

    if run_fargate:
        _execute_inference_flow(fargate_url, "AWS Production", resume_input)


# ── FR4: Candidate Search & Filter ──────────────────────────────────
with search_tab:
    st.subheader("Candidate Search & Filter")
    st.markdown(
        "<p style='color:var(--muted); font-size:0.95rem;'>"
        "Filter extracted candidates by skills and years of experience. "
        "Candidates are added automatically when you extract a resume in the Inference tab."
        "</p>",
        unsafe_allow_html=True,
    )

    # Upload batch of JSON profiles
    with st.expander("Import candidate profiles (JSON)", expanded=False):
        uploaded_json = st.file_uploader(
            "Upload extracted JSON files", type=["json"], accept_multiple_files=True, key="fr4_upload"
        )
        if uploaded_json:
            import_count = 0
            for uf in uploaded_json:
                try:
                    candidate = json.loads(uf.read().decode("utf-8", errors="ignore"))
                    if isinstance(candidate, dict):
                        _add_to_candidate_pool(candidate)
                        import_count += 1
                except Exception:
                    pass
            if import_count:
                st.success(f"Imported {import_count} candidate profile(s).")

    # 🌩️ Cloud Sync Controls
    fargate_url = "http://candid-Backe-0vMm7VXV4Bs3-2074004197.us-east-1.elb.amazonaws.com:8000"
    
    def _fetch_from_dynamodb():
        try:
            import requests
            resp = requests.get(f"{fargate_url}/candidates", timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                for c in candidates:
                    _add_to_candidate_pool(c)
                return len(candidates)
            else:
                st.error(f"Cloud DB Sync Failed: Backend returned {resp.status_code}")
                return 0
        except Exception as e:
            st.error(f"Cloud DB Sync Failed: {e}")
            return 0

    pool = st.session_state.candidate_pool

    # ── Filter controls ──
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    filter_cols = st.columns([2, 1, 1])
    with filter_cols[0]:
        skill_query = st.text_input(
            "Filter by skills (comma-separated, partial match)",
            placeholder="e.g. Python, Machine Learning, AWS",
            key="fr4_skills",
        )
    with filter_cols[1]:
        min_yoe = st.number_input("Min years of experience", min_value=0, max_value=50, value=0, key="fr4_min_yoe")
    with filter_cols[2]:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        sync_col, clear_col = st.columns(2)
        with sync_col:
            sync_cloud = st.button("🔄 Sync Cloud DB", key="fr4_sync")
        with clear_col:
            clear_pool = st.button("🗑️ Clear All", key="fr4_clear")
    st.markdown("</div>", unsafe_allow_html=True)

    if sync_cloud:
        with st.spinner("Fetching from AWS DynamoDB..."):
            count = _fetch_from_dynamodb()
            if count > 0:
                st.success(f"Successfully synced {count} candidates from AWS.")
            else:
                st.warning("No new candidates found in Cloud DB.")
        pool = st.session_state.candidate_pool

    if clear_pool:
        st.session_state.candidate_pool = []
        pool = []
        st.info("Candidate pool cleared.")

    # ── Apply filters ──
    def _parse_yoe(value: Any) -> float:
        """Try to parse years of experience as a number."""
        if value is None:
            return 0.0
        text = str(value).strip()
        numbers = re.findall(r"[\d]+\.?[\d]*", text)
        if numbers:
            return float(numbers[0])
        return 0.0

    def _match_skills(candidate: Dict[str, Any], queries: List[str]) -> bool:
        """Return True if candidate has ALL queried skills (partial match)."""
        skills = candidate.get("Skills")
        if not skills:
            return False
        if isinstance(skills, str):
            skills = [skills]
        skill_text = " ".join(str(s).lower() for s in skills)
        return all(q.strip().lower() in skill_text for q in queries if q.strip())

    filtered = pool
    skill_keywords = [s.strip() for s in skill_query.split(",") if s.strip()] if skill_query else []

    if skill_keywords:
        filtered = [c for c in filtered if _match_skills(c, skill_keywords)]
    if min_yoe > 0:
        filtered = [c for c in filtered if _parse_yoe(c.get("Years of Experience")) >= min_yoe]

    # ── Display results ──
    st.markdown(
        f"<div style='margin: 1rem 0 0.5rem 0;'>"
        f"<span class='pill'>Pool: {len(pool)} candidates</span>"
        f"<span class='pill'>Matches: {len(filtered)}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if not pool:
        st.info("No candidates in pool yet. Extract resumes in the **Inference Workspace** tab to build your candidate pool.")
    elif not filtered:
        st.warning("No candidates match your current filters. Try broadening your search.")
    else:
        for idx, candidate in enumerate(filtered):
            name = candidate.get("Name") or "Unknown"
            email = candidate.get("Email Address") or "—"
            location = candidate.get("Location") or "—"
            yoe = candidate.get("Years of Experience") or "—"
            designation = candidate.get("Designation")
            if isinstance(designation, list):
                designation = ", ".join(designation)
            designation = designation or "—"

            companies = candidate.get("Companies worked at")
            if isinstance(companies, list):
                companies = ", ".join(companies)
            companies = companies or "—"

            degrees = candidate.get("Degree")
            if isinstance(degrees, list):
                degrees = ", ".join(degrees)
            degrees = degrees or "—"

            colleges = candidate.get("College Name")
            if isinstance(colleges, list):
                colleges = ", ".join(colleges)
            colleges = colleges or "—"

            skills = candidate.get("Skills")
            if isinstance(skills, list):
                skills_html = " ".join(
                    f"<span style='display:inline-block; background:rgba(0,166,166,0.2); color:#00a6a6; "
                    f"border:1px solid rgba(0,166,166,0.35); border-radius:6px; padding:0.15rem 0.55rem; "
                    f"font-size:0.78rem; margin:0.15rem;'>{html.escape(s)}</span>"
                    for s in skills
                )
            elif skills:
                skills_html = f"<span style='color:#00a6a6;'>{html.escape(str(skills))}</span>"
            else:
                skills_html = "<span style='color:var(--muted);'>—</span>"

            st.markdown(
                f"""<div class='panel' style='margin-bottom: 1rem;'>
                    <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:0.75rem;'>
                        <div>
                            <span style='font-family:Outfit,sans-serif; font-size:1.3rem; font-weight:700; color:#f8fafc;'>{html.escape(name)}</span>
                            <span style='color:var(--muted); margin-left:0.75rem; font-size:0.9rem;'>{html.escape(designation)}</span>
                        </div>
                        <span class='pill' style='margin-top:0;'>{html.escape(str(yoe))} YoE</span>
                    </div>
                    <div style='display:grid; grid-template-columns: 1fr 1fr; gap:0.5rem 2rem; margin-bottom:0.75rem; font-size:0.9rem;'>
                        <div><span style='color:var(--muted);'>📧</span> {html.escape(email)}</div>
                        <div><span style='color:var(--muted);'>📍</span> {html.escape(location)}</div>
                        <div><span style='color:var(--muted);'>🏢</span> {html.escape(companies)}</div>
                        <div><span style='color:var(--muted);'>🎓</span> {html.escape(degrees)} — {html.escape(colleges)}</div>
                    </div>
                    <div style='border-top:1px solid var(--line); padding-top:0.6rem;'>
                        <span style='font-size:0.75rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.08em; font-weight:700;'>Skills</span>
                        <div style='margin-top:0.3rem;'>{skills_html}</div>
                    </div>
                </div>""",
                unsafe_allow_html=True,
            )

        # ── Export filtered candidates ──
        if filtered:
            export_payload = json.dumps(filtered, indent=2)
            st.download_button(
                label=f"Download {len(filtered)} Filtered Candidate(s) as JSON",
                data=export_payload,
                file_name="filtered_candidates.json",
                mime="application/json",
                key="fr4_download",
            )

with manage_tab:
    st.subheader("Candidate Management Dashboard")
    st.markdown("Preview all parsed candidates, manage their hiring status, and delete records.")
    
    fargate_url_manage = "http://candid-Backe-0vMm7VXV4Bs3-2074004197.us-east-1.elb.amazonaws.com:8000"
    
    if st.button("🔄 Refresh Database"):
        st.session_state["manage_trigger"] = True

    try:
        import requests
        import pandas as pd
        
        # Fetch main DB candidates
        main_resp = requests.get(f"{fargate_url_manage}/candidates", timeout=10)
        main_candidates = main_resp.json().get("candidates", []) if main_resp.status_code == 200 else []
        
        # Fetch queue candidates
        queue_resp = requests.get(f"{fargate_url_manage}/review_queue", timeout=10)
        queue_candidates = queue_resp.json().get("queue", []) if queue_resp.status_code == 200 else []
        
        if not main_candidates and not queue_candidates:
            st.info("No candidates found in the database or queue.")
        else:
            df_data = []
            for c in main_candidates:
                df_data.append({
                    "ID": c.get("_id", ""),
                    "Name": c.get("Name", "Unknown"),
                    "Role": c.get("Designation", ""),
                    "Location": c.get("Location", ""),
                    "Status": c.get("_status", "Auto-approved"),
                    "Hiring Status": c.get("_hiring_status", "Pending"),
                    "Audit": c.get("_audit", "")
                })
            for q in queue_candidates:
                df_data.append({
                    "ID": q.get("CandidateId", ""),
                    "Name": q.get("Data", {}).get("Name", "Unknown"),
                    "Role": q.get("Data", {}).get("Designation", ""),
                    "Location": q.get("Data", {}).get("Location", ""),
                    "Status": "Pending Review",
                    "Hiring Status": "N/A",
                    "Audit": "Needs Correction"
                })
            
            df = pd.DataFrame(df_data)
            
            # Filters
            col1, col2 = st.columns(2)
            with col1:
                status_filter = st.multiselect("Filter by Extraction Status", options=df["Status"].unique(), default=df["Status"].unique())
            with col2:
                hiring_filter = st.multiselect("Filter by Hiring Status", options=df["Hiring Status"].unique(), default=df["Hiring Status"].unique())
                
            filtered_df = df[df["Status"].isin(status_filter) & df["Hiring Status"].isin(hiring_filter)]
            
            st.dataframe(filtered_df, use_container_width=True, hide_index=True)
            
            st.markdown("### Actions")
            col_action1, col_action2 = st.columns(2)
            with col_action1:
                if not filtered_df.empty:
                    selected_id = st.selectbox("Select Candidate ID", options=filtered_df["ID"].tolist())
                    
                    # Identify if selected is in queue
                    is_in_queue = selected_id in [q.get("CandidateId") for q in queue_candidates]
                    
                    if not is_in_queue:
                        new_hiring_status = st.selectbox("Set Hiring Status", ["Pending", "Under Consideration", "Hired", "Rejected"])
                        if st.button("Update Hiring Status"):
                            res = requests.post(f"{fargate_url_manage}/update_hiring_status", json={"candidate_id": selected_id, "status": new_hiring_status})
                            if res.status_code == 200:
                                st.success("Updated successfully!")
                                st.rerun()
                            else:
                                st.error("Failed to update.")
                    else:
                        st.info("Candidate is in the Review Queue. Approve them in the Review tab before changing hiring status.")
            with col_action2:
                if not filtered_df.empty:
                    st.write("")
                    st.write("")
                    if st.button("🗑️ Delete Selected Candidate"):
                        res = requests.post(f"{fargate_url_manage}/delete_candidate", json={"candidate_id": selected_id, "is_queue": is_in_queue})
                        if res.status_code == 200:
                            st.success("Deleted successfully!")
                            st.rerun()
                        else:
                            st.error("Failed to delete.")
                        
    except Exception as e:
        st.error(f"Failed to fetch data: {e}")

with review_tab:
    st.subheader("Admin Review Queue (Low Confidence Extractions)")
    st.markdown("Review and approve candidates that the AI model flagged with low confidence (<80%).")
    
    fargate_url_review = "http://candid-Backe-0vMm7VXV4Bs3-2074004197.us-east-1.elb.amazonaws.com:8000"
    
    if st.button("🔄 Refresh Review Queue"):
        st.session_state["review_queue_trigger"] = True
        
    try:
        import requests
        resp = requests.get(f"{fargate_url_review}/review_queue", timeout=10)
        if resp.status_code == 200:
            queue = resp.json().get("queue", [])
            if not queue:
                st.success("The review queue is empty! All resumes were parsed with high confidence.")
            else:
                for item in queue:
                    candidate_id = item.get("CandidateId")
                    confidence = item.get("Confidence", 0)
                    raw_data = item.get("Data", {})
                    
                    st.markdown(f"<div class='panel'>", unsafe_allow_html=True)
                    st.markdown(f"**Candidate ID:** `{candidate_id}` | **Confidence:** `{confidence}%`")
                    
                    # Editable JSON text area
                    edited_json = st.text_area(
                        "Correct the JSON below:", 
                        value=json.dumps(raw_data, indent=2), 
                        height=250,
                        key=f"edit_{candidate_id}"
                    )
                    
                    if st.button("✅ Approve & Save to Main DB", key=f"approve_{candidate_id}"):
                        try:
                            corrected_data = json.loads(edited_json)
                            payload = {
                                "candidate_id": candidate_id,
                                "corrected_data": corrected_data,
                                "reviewer": "Admin (Demo)"
                            }
                            approve_resp = requests.post(f"{fargate_url_review}/approve_review", json=payload)
                            if approve_resp.status_code == 200 and approve_resp.json().get("success"):
                                st.success("Candidate approved and saved to DynamoDB with an Audit Trail!")
                                st.rerun()
                            else:
                                st.error("Failed to approve.")
                        except json.JSONDecodeError:
                            st.error("Invalid JSON format. Please correct it before approving.")
                    st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.error("Failed to fetch review queue.")
    except Exception as e:
        st.error(f"Error connecting to backend: {e}")

with plots_tab:
    render_training_results()

