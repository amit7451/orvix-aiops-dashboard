"""
ORVIX: A Two-Tier Framework for Log Anomaly Detection and Failure-Onset Localization.
Streamlit AIOps Monitoring & Failure-Onset Localization Dashboard.

Run with:
    streamlit run app.py
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from orvix.benchmarks import get_reported_benchmarks
from orvix.config import (
    CHECKPOINTS_DIR,
    DEFAULT_SAMPLE_LOG,
    DEMO_SHORT_LOG,
    NORMAL_SAMPLE_LOG,
    OPERATING_POINT_LABELS,
)
from orvix.inference import ORVIXPipeline, PipelineInferenceResult, WindowInferenceResult
from orvix.preprocessing import LogWindow, ParseSummary, parse_bgl_stream

st.set_page_config(
    page_title="ORVIX | Two-Tier Log Anomaly & Onset Localization",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Theme & Styling Helpers
# ---------------------------------------------------------------------------
def inject_theme_css(dark_mode: bool) -> None:
    if dark_mode:
        palette = {
            "bg": "#0B1120",
            "panel": "#111827",
            "card": "#162033",
            "border": "#263449",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "accent": "#38BDF8",
            "danger_bg": "rgba(239, 68, 68, 0.16)",
            "danger_bd": "#EF4444",
            "warn_bg": "rgba(245, 158, 11, 0.15)",
            "warn_bd": "#F59E0B",
            "ok_bg": "rgba(16, 185, 129, 0.14)",
            "ok_bd": "#10B981",
            "code_bg": "#0F172A",
        }
    else:
        palette = {
            "bg": "#F8FAFC",
            "panel": "#FFFFFF",
            "card": "#FFFFFF",
            "border": "#E2E8F0",
            "text": "#0F172A",
            "muted": "#475569",
            "accent": "#2563EB",
            "danger_bg": "rgba(239, 68, 68, 0.10)",
            "danger_bd": "#DC2626",
            "warn_bg": "rgba(245, 158, 11, 0.12)",
            "warn_bd": "#D97706",
            "ok_bg": "rgba(16, 185, 129, 0.10)",
            "ok_bd": "#059669",
            "code_bg": "#F1F5F9",
        }

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {palette["bg"]};
            color: {palette["text"]};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {palette["panel"]};
            border-right: 1px solid {palette["border"]};
        }}
        .orvix-header {{
            padding: 0.9rem 1.2rem;
            border-radius: 10px;
            background: {palette["card"]};
            border: 1px solid {palette["border"]};
            margin-bottom: 1rem;
        }}
        .orvix-title {{
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: {palette["text"]};
            margin: 0;
        }}
        .orvix-subtitle {{
            font-size: 0.92rem;
            color: {palette["muted"]};
            margin-top: 0.25rem;
            margin-bottom: 0;
        }}
        .orvix-kpi {{
            background: {palette["card"]};
            border: 1px solid {palette["border"]};
            border-radius: 10px;
            padding: 0.85rem 1rem;
            height: 100%;
        }}
        .orvix-kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {palette["muted"]};
            margin-bottom: 0.25rem;
        }}
        .orvix-kpi-value {{
            font-size: 1.5rem;
            font-weight: 700;
            color: {palette["text"]};
            line-height: 1.2;
        }}
        .orvix-kpi-sub {{
            font-size: 0.78rem;
            color: {palette["muted"]};
            margin-top: 0.2rem;
        }}
        .orvix-badge-ok {{
            display: inline-block;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: {palette["ok_bg"]};
            border: 1px solid {palette["ok_bd"]};
            color: {palette["ok_bd"]};
        }}
        .orvix-badge-warn {{
            display: inline-block;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: {palette["warn_bg"]};
            border: 1px solid {palette["warn_bd"]};
            color: {palette["warn_bd"]};
        }}
        .orvix-badge-danger {{
            display: inline-block;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: {palette["danger_bg"]};
            border: 1px solid {palette["danger_bd"]};
            color: {palette["danger_bd"]};
        }}
        .log-box {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.80rem;
            background: {palette["code_bg"]};
            border: 1px solid {palette["border"]};
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
            margin-bottom: 0.35rem;
            overflow-x: auto;
            white-space: pre-wrap;
        }}
        .log-onset {{
            background: {palette["danger_bg"]};
            border-left: 4px solid {palette["danger_bd"]};
        }}
        .log-elevated {{
            background: {palette["warn_bg"]};
            border-left: 4px solid {palette["warn_bd"]};
        }}
        .log-normal {{
            border-left: 4px solid {palette["border"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="orvix-kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="orvix-kpi">
            <div class="orvix-kpi-label">{label}</div>
            <div class="orvix-kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def fmt_epoch(epoch: int) -> str:
    if epoch <= 0:
        return "N/A"
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Cached Model & Benchmark Resource Loaders (Load Once per Process)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ORVIX Tier-1 & Tier-2 checkpoints...")
def load_orvix_pipeline() -> ORVIXPipeline:
    return ORVIXPipeline()


@st.cache_data(show_spinner=False)
def load_benchmarks_cached() -> Dict[str, Any]:
    return get_reported_benchmarks()


def read_sample_log_bytes(path: Path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def run_cached_analysis(
    pipeline: ORVIXPipeline,
    raw_bytes: bytes,
    source_name: str,
    tier1_threshold: float,
    d1_threshold: float,
    decoder_name: str,
    promote_all: bool,
    pad_partial: bool,
) -> Dict[str, Any]:
    parse_summary = parse_bgl_stream(raw_bytes, pad_partial=pad_partial)
    inference_res: Optional[PipelineInferenceResult] = None
    if parse_summary.windows and pipeline.status.tier1_ready:
        inference_res = pipeline.run_pipeline(
            windows=parse_summary.windows,
            tier1_threshold=tier1_threshold,
            d1_onset_threshold=d1_threshold,
            decoder_name=decoder_name,
            promote_all_to_tier2=promote_all,
        )
    return {
        "source_name": source_name,
        "parse_summary": parse_summary,
        "inference": inference_res,
    }


# ---------------------------------------------------------------------------
# Section A: Live Detection
# ---------------------------------------------------------------------------
def render_live_detection(
    pipeline: ORVIXPipeline,
    plotly_template: str,
    tier1_threshold: float,
    d1_threshold: float,
    decoder_name: str,
    promote_all: bool,
    pad_partial: bool,
) -> None:
    st.markdown(
        """
        <div class="orvix-header">
            <div class="orvix-title">Live Two-Tier Log Anomaly Detection</div>
            <p class="orvix-subtitle">
                Tier-1 CPU screening (Word TF-IDF + Logistic Regression) filters 100-line BGL windows and escalates
                suspicious windows to Tier-2 Model C (all-MiniLM-L6-v2 + Δt + 3-layer Transformer).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not pipeline.status.tier1_ready:
        st.error(
            "Model checkpoints are missing or incomplete. Live inference is disabled rather than generating "
            "synthetic outputs. Run `python train_models.py` locally (or rebuild with checkpoints) and refresh."
        )
        for err in pipeline.status.errors:
            st.code(err)
        return

    if not pipeline.status.all_ready:
        st.warning(
            "Tier-1 checkpoint is loaded, but Tier-2 Model C or its MiniLM encoder is unavailable. "
            "Tier-1 screening can still run; failure-onset localization requires Tier-2."
        )

    with st.expander("Data Handling & Operational Scope Guarantees", expanded=False):
        st.markdown(
            "- **Zero label/metadata leakage**: Ground-truth alert tags (`Field [0]`) and formatted metadata/severity headers (`Fields [2]-[8]`) are strictly excluded from both Tier-1 and Tier-2 model inputs.\n"
            "- **Deterministic masking**: Models receive only regex-masked log payloads (`<HEX>`, `<NUM>`, `<PATH>`, `<NODE>`, `<IP>`, `<CORE>`) and Unix timestamps (`Field [1]`) for chronological ordering and inter-arrival `Δt` calculation.\n"
            "- **Operational proxy notice**: Tier-2 localizes the **predicted earliest alert line** (`k*`) as an operational proxy for failure onset, not verified causal root-cause analysis."
        )

    col_src, col_act = st.columns([3, 1])
    with col_src:
        input_mode = st.radio(
            "Log Input Source",
            ["Sample BGL Dataset", "Upload BGL Log (.log / .txt)"],
            horizontal=True,
        )

    raw_bytes: Optional[bytes] = None
    source_name = ""

    if input_mode == "Sample BGL Dataset":
        sample_options = {}
        if DEMO_SHORT_LOG.exists():
            sample_options["Quick Live Demo (bgl_demo_short.log — 500 lines, 5 windows: Normal + Cascades)"] = DEMO_SHORT_LOG
        if DEFAULT_SAMPLE_LOG.exists():
            sample_options["BGL Test-Stream Sample (bgl_test_sample.log — 1,200 lines, 12 windows)"] = DEFAULT_SAMPLE_LOG
        if NORMAL_SAMPLE_LOG.exists():
            sample_options["BGL Normal Baseline Sample (BGL_top_2k.log — 2,000 normal lines)"] = NORMAL_SAMPLE_LOG

        if not sample_options:
            st.error("No sample BGL log files were found in `data/sample_dataset/`.")
            return

        chosen_label = st.selectbox("Choose Sample BGL Stream", list(sample_options.keys()))
        chosen_path = sample_options[chosen_label]
        raw_bytes = read_sample_log_bytes(chosen_path)
        source_name = chosen_path.name
        st.download_button(
            label=f"Download `{source_name}` for Upload Testing",
            data=raw_bytes,
            file_name=source_name,
            mime="text/plain",
        )
    else:
        uploaded = st.file_uploader("Upload BGL-formatted log file (.log or .txt)", type=["log", "txt"])
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            source_name = uploaded.name

    with col_act:
        st.write("")
        st.write("")
        run_clicked = st.button("Run ORVIX Pipeline", type="primary", width="stretch")

    # Auto-run on initial sample load, new file upload, or lightweight (<2 MB) config changes
    run_params_key = (
        source_name,
        len(raw_bytes) if raw_bytes is not None else 0,
        round(tier1_threshold, 6),
        round(d1_threshold, 6),
        decoder_name,
        promote_all,
        pad_partial,
    )
    prev_source = st.session_state.get("last_source_name")
    prev_params = st.session_state.get("last_params_key")
    is_new_source = source_name != "" and source_name != prev_source
    is_small_param_change = (
        raw_bytes is not None
        and len(raw_bytes) < 2_000_000
        and run_params_key != prev_params
    )
    should_run = run_clicked or is_new_source or is_small_param_change

    if raw_bytes is not None and should_run:
        with st.spinner(f"Running ORVIX two-tier pipeline on `{source_name}`..."):
            st.session_state["last_source_name"] = source_name
            st.session_state["last_params_key"] = run_params_key
            st.session_state["analysis_bundle"] = run_cached_analysis(
                pipeline=pipeline,
                raw_bytes=raw_bytes,
                source_name=source_name,
                tier1_threshold=tier1_threshold,
                d1_threshold=d1_threshold,
                decoder_name=decoder_name,
                promote_all=promote_all,
                pad_partial=pad_partial,
            )
            # Select highest-priority anomalous window automatically for Failure Analysis
            inf_res: Optional[PipelineInferenceResult] = st.session_state["analysis_bundle"]["inference"]
            if inf_res and inf_res.results:
                verified = [r.window_index for r in inf_res.results if r.tier2_verified_anomaly]
                flagged = [r.window_index for r in inf_res.results if r.tier1_flagged]
                if verified:
                    st.session_state["selected_window_idx"] = verified[0]
                elif flagged:
                    st.session_state["selected_window_idx"] = flagged[0]
                else:
                    st.session_state["selected_window_idx"] = 0
    elif raw_bytes is not None and run_params_key != prev_params and "analysis_bundle" in st.session_state:
        st.info("Pipeline settings or file updated — click **Run ORVIX Pipeline** to refresh results.")

    bundle = st.session_state.get("analysis_bundle")
    if not bundle:
        st.info("Select a sample log or upload a `.log` / `.txt` file, then click **Run ORVIX Pipeline**.")
        return

    parse_summary: ParseSummary = bundle["parse_summary"]
    inf: Optional[PipelineInferenceResult] = bundle["inference"]

    st.caption(f"Active log stream: **`{bundle['source_name']}`**")
    for warn in parse_summary.warnings:
        st.warning(warn)

    if parse_summary.malformed_samples:
        with st.expander(f"Sample skipped malformed lines ({parse_summary.malformed_lines} total)"):
            for ln, txt in parse_summary.malformed_samples:
                st.text(f"Line {ln}: {txt}")

    if inf is None or inf.total_windows == 0:
        return

    for warn in inf.warnings:
        st.warning(warn)

    # Top KPI cards
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            "Processed Log Lines",
            f"{parse_summary.valid_lines:,}",
            f"Raw: {parse_summary.total_raw_lines:,} | Malformed skipped: {parse_summary.malformed_lines}",
        )
    with k2:
        render_kpi_card(
            "100-Line Windows",
            f"{inf.total_windows:,}",
            f"Trailing omitted: {parse_summary.trailing_partial_lines}",
        )
    with k3:
        render_kpi_card(
            "Normal Windows",
            f"{inf.normal_count:,}",
            f"Cleared by pipeline",
        )
    with k4:
        anom_val = inf.tier2_verified_anomalies if inf.tier2_executed else inf.tier1_flagged_count
        anom_sub = (
            f"Tier-1 flagged: {inf.tier1_flagged_count} | Tier-2 verified: {inf.tier2_verified_anomalies}"
            if inf.tier2_executed
            else f"Tier-1 flagged: {inf.tier1_flagged_count} (Tier-2 skipped/unavailable)"
        )
        render_kpi_card("Anomalous Windows", f"{anom_val:,}", anom_sub)
    with k5:
        skip_pct = (1.0 - inf.tier2_analyzed_count / max(inf.total_windows, 1)) * 100.0
        render_kpi_card(
            "Pipeline Latency",
            f"{inf.total_ms:.1f} ms",
            f"T1: {inf.tier1_ms:.1f} ms | T2: {inf.tier2_ms:.1f} ms ({skip_pct:.0f}% skipped T2)",
        )

    # Tier status bar
    st.markdown("---")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown(
            f"**Tier-1 Screening Status:** <span class='orvix-badge-ok'>CPU Screener Complete</span> "
            f"&nbsp; Flagged **{inf.tier1_flagged_count} / {inf.total_windows}** windows at gate `τ₁ = {inf.tier1_threshold:.4f}`.",
            unsafe_allow_html=True,
        )
    with s2:
        if inf.tier2_executed:
            st.markdown(
                f"**Tier-2 Processing Status:** <span class='orvix-badge-ok'>Model C L3 Complete</span> "
                f"&nbsp; Analyzed **{inf.tier2_analyzed_count}** window(s) via `{inf.decoder_name}` decoder.",
                unsafe_allow_html=True,
            )
        elif inf.tier1_flagged_count == 0 and not promote_all:
            st.markdown(
                "**Tier-2 Processing Status:** <span class='orvix-badge-ok'>Standby (0 Flagged)</span> "
                "&nbsp; All windows cleared by Tier-1; zero Tier-2 invocations needed.",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "**Tier-2 Processing Status:** <span class='orvix-badge-warn'>Tier-2 Not Executed</span>",
                unsafe_allow_html=True,
            )

    # Window-level probability chart
    win_ids = [r.window_index for r in inf.results]
    t1_probs = [r.tier1_prob for r in inf.results]
    t2_x = [r.window_index for r in inf.results if r.tier2_ran]
    t2_y = [r.tier2_det_prob for r in inf.results if r.tier2_ran]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=win_ids,
            y=t1_probs,
            name="Tier-1 Anomaly Probability (TF-IDF + LR)",
            marker_color=[
                "#EF4444" if r.tier2_verified_anomaly else ("#F59E0B" if r.tier1_flagged else "#3B82F6")
                for r in inf.results
            ],
            hovertemplate="Window %{x}<br>Tier-1 Prob: %{y:.4f}<extra></extra>",
        )
    )
    if t2_x:
        fig.add_trace(
            go.Scatter(
                x=t2_x,
                y=t2_y,
                mode="markers+lines",
                name="Tier-2 Model C Probability (ŷ_w)",
                marker=dict(size=10, color="#10B981", symbol="diamond"),
                line=dict(color="#10B981", width=2, dash="dot"),
                hovertemplate="Window %{x}<br>Tier-2 Prob: %{y:.4f}<extra></extra>",
            )
        )
    fig.add_hline(
        y=inf.tier1_threshold,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Tier-1 Gate τ₁ = {inf.tier1_threshold:.4f}",
        annotation_position="top right",
    )
    fig.update_layout(
        template=plotly_template,
        title="Window-Level Anomaly Probabilities Across Processed Stream",
        xaxis_title="100-Line Window Index",
        yaxis_title="Anomaly Probability",
        yaxis=dict(range=[0.0, 1.05]),
        height=370,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=60, b=40),
    )
    st.plotly_chart(fig, width="stretch")

    # Window inspection table & quick jump to Failure Analysis
    st.subheader("Window Screening & Localization Summary")
    table_rows = []
    for r in inf.results:
        table_rows.append(
            {
                "Window #": r.window_index,
                "Log Lines": f"{r.line_start}–{r.line_end}",
                "Start Time (UTC)": fmt_epoch(r.epoch_start),
                "Tier-1 Prob": round(r.tier1_prob, 4),
                "Tier-1 Flagged": "Yes" if r.tier1_flagged else "No",
                "Tier-2 Prob": round(r.tier2_det_prob, 4) if r.tier2_det_prob is not None else None,
                "Status": r.status_label,
                "Predicted Onset Pos (0–99)": r.predicted_onset_pos,
                "File Line #": r.predicted_onset_line_number,
                "Predicted Onset Message": (r.predicted_onset_message[:90] + "…")
                if r.predicted_onset_message and len(r.predicted_onset_message) > 90
                else (r.predicted_onset_message or "—"),
            }
        )
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    c_sel, c_btn = st.columns([3, 1])
    with c_sel:
        default_idx = st.session_state.get("selected_window_idx", 0)
        if default_idx not in win_ids:
            default_idx = 0
        chosen_win = st.selectbox(
            "Select a window to inspect in Failure Analysis",
            options=win_ids,
            index=win_ids.index(default_idx),
            format_func=lambda i: (
                f"Window #{i} (Lines {inf.results[i].line_start}-{inf.results[i].line_end}) — "
                f"{inf.results[i].status_label}"
            ),
        )
        st.session_state["selected_window_idx"] = chosen_win
    with c_btn:
        st.write("")
        st.write("")
        if st.button("Inspect in Failure Analysis →", width="stretch"):
            st.session_state["nav_page"] = "Failure Analysis"
            st.rerun()


# ---------------------------------------------------------------------------
# Section B: Failure Analysis
# ---------------------------------------------------------------------------
def render_failure_analysis(
    pipeline: ORVIXPipeline,
    plotly_template: str,
    d1_threshold: float,
    decoder_name: str,
) -> None:
    st.markdown(
        """
        <div class="orvix-header">
            <div class="orvix-title">Failure-Onset Localization & Window Forensics</div>
            <p class="orvix-subtitle">
                Inspect all 100 log lines of a flagged window, line-level onset scores from Model C (L3),
                and the predicted earliest alert line (operational failure-onset proxy).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bundle = st.session_state.get("analysis_bundle")
    if not bundle or bundle.get("inference") is None or bundle["inference"].total_windows == 0:
        st.info("Run detection in **Live Detection** first to inspect a window here.")
        return

    inf: PipelineInferenceResult = bundle["inference"]
    win_ids = [r.window_index for r in inf.results]
    default_idx = st.session_state.get("selected_window_idx", 0)
    if default_idx not in win_ids:
        default_idx = 0

    selected_idx = st.selectbox(
        "Select Window to Inspect",
        options=win_ids,
        index=win_ids.index(default_idx),
        format_func=lambda i: (
            f"Window #{i} (Lines {inf.results[i].line_start}-{inf.results[i].line_end}) | "
            f"T1={inf.results[i].tier1_prob:.4f} | {inf.results[i].status_label}"
        ),
    )
    st.session_state["selected_window_idx"] = selected_idx
    win: LogWindow = inf.windows[selected_idx]
    res: WindowInferenceResult = inf.results[selected_idx]

    # Allow on-demand Tier-2 evaluation if this window was skipped by Tier-1 gate
    if not res.tier2_ran:
        st.warning(
            f"Window #{selected_idx} had Tier-1 probability `{res.tier1_prob:.4f}` (below gate `{inf.tier1_threshold:.4f}`), "
            "so Tier-2 Model C was skipped for efficiency."
        )
        if pipeline.status.tier2_ready and pipeline.status.encoder_ready:
            if st.button("Run On-Demand Tier-2 Model C Inspection on This Window", type="primary"):
                with st.spinner("Encoding 100 lines with frozen MiniLM & running Model C..."):
                    single_res = pipeline.run_pipeline(
                        windows=[win],
                        tier1_threshold=0.0,
                        d1_onset_threshold=d1_threshold,
                        decoder_name=decoder_name,
                        promote_all_to_tier2=True,
                    ).results[0]
                    # Update this window in place cleanly
                    single_res.window_index = res.window_index
                    single_res.tier1_flagged = res.tier1_flagged
                    single_res.status_label = (
                        "Tier-2 Verified (On-Demand)"
                        if single_res.tier2_verified_anomaly
                        else "Normal (On-Demand T2 Checked)"
                    )
                    inf.results[selected_idx] = single_res
                    st.rerun()
        return

    assert res.line_probs is not None and res.predicted_onset_pos is not None
    onset_pos = res.predicted_onset_pos
    onset_line = win.lines[onset_pos]

    st.info(
        "**Scope Note:** Model C identifies the **predicted earliest alert line** (`k*`) as an operational proxy for "
        "failure onset; verified causal root-cause analysis requires service dependency graphs and telemetry beyond raw logs."
    )

    # Summary KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Tier-2 Anomaly Confidence",
            f"{res.tier2_det_prob:.4f}" if res.tier2_det_prob is not None else "N/A",
            f"Tier-1 Prob: {res.tier1_prob:.4f} | Status: {res.status_label}",
        )
    with c2:
        render_kpi_card(
            "Predicted Onset Position",
            f"Line {onset_pos} / 99",
            f"Absolute file line: #{onset_line.line_number}",
        )
    with c3:
        render_kpi_card(
            "Onset Line Score σ(z_k*)",
            f"{float(res.line_probs[onset_pos]):.4f}",
            f"Decoder: {res.decoder_used} | D1 τ={inf.d1_onset_threshold:.2f}",
        )
    with c4:
        render_kpi_card(
            "Max Inter-Arrival Δt",
            f"{float(np.max(win.delta_t)):.1f} s",
            f"Window span: {max(0, win.epoch_end - win.epoch_start)} s",
        )

    # Line-level probability profile chart
    positions = list(range(len(win.lines)))
    line_probs = res.line_probs.astype(float)
    bar_colors = [
        "#EF4444" if i == onset_pos else ("#F59E0B" if line_probs[i] >= inf.d1_onset_threshold else "#64748B")
        for i in positions
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=positions,
            y=line_probs,
            marker_color=bar_colors,
            name="Line Alert Score σ(z_i)",
            hovertemplate="Pos %{x} (File line %{customdata[0]})<br>Score: %{y:.4f}<br>%{customdata[1]}<extra></extra>",
            customdata=[[ln.line_number, ln.masked_message[:80]] for ln in win.lines],
        )
    )
    if str(res.decoder_used).startswith("D1"):
        fig.add_hline(
            y=inf.d1_onset_threshold,
            line_dash="dash",
            line_color="#F59E0B",
            annotation_text=f"D1 Threshold τ = {inf.d1_onset_threshold:.2f}",
        )
    fig.add_trace(
        go.Scatter(
            x=[onset_pos],
            y=[min(1.03, float(line_probs[onset_pos]) + 0.05)],
            mode="markers+text",
            text=[f"Predicted Onset (pos {onset_pos})"],
            textposition="top center",
            marker=dict(color="#EF4444", size=12, symbol="star"),
            name="Predicted Earliest Alert",
        )
    )
    fig.update_layout(
        template=plotly_template,
        title=f"Window #{selected_idx} Line-Level Onset Localization Profile (Lines 0–99)",
        xaxis_title="Intra-Window Line Position (0–99)",
        yaxis_title="Line-Level Score σ(z_i)",
        yaxis=dict(range=[0.0, 1.12]),
        height=360,
        showlegend=False,
        margin=dict(l=40, r=20, t=55, b=40),
    )
    st.plotly_chart(fig, width="stretch")

    # Surrounding context spotlight (k* - 3 to k* + 4)
    st.subheader("Surrounding Context Around Predicted Failure-Onset Line")
    ctx_start = max(0, onset_pos - 3)
    ctx_end = min(len(win.lines), onset_pos + 5)
    for pos in range(ctx_start, ctx_end):
        rec = win.lines[pos]
        prob = float(line_probs[pos])
        if pos == onset_pos:
            cls = "log-box log-onset"
            tag = "PREDICTED ONSET"
        elif prob >= inf.d1_onset_threshold:
            cls = "log-box log-elevated"
            tag = "ELEVATED SCORE"
        else:
            cls = "log-box log-normal"
            tag = "NORMAL"
        st.markdown(
            f"<div class='{cls}'><strong>[pos={pos:02d} | line={rec.line_number} | Δt={rec.delta_t:.1f}s | "
            f"score={prob:.4f} | {tag}]</strong><br/>"
            f"Raw: {rec.raw_message or '(empty)'}<br/>"
            f"<span style='opacity:0.75'>Masked input: {rec.masked_message}</span></div>",
            unsafe_allow_html=True,
        )

    # Complete 100-line inspection table
    st.subheader("All 100 Log Lines in Window")
    filter_choice = st.radio(
        "Row Filter",
        ["All 100 Lines", "Elevated & Onset Lines Only"],
        horizontal=True,
    )
    line_rows = []
    for pos, rec in enumerate(win.lines):
        prob = float(line_probs[pos])
        if pos == onset_pos:
            role = "PREDICTED ONSET"
        elif prob >= inf.d1_onset_threshold:
            role = "Elevated Alert Score"
        else:
            role = "Normal"
        if filter_choice == "Elevated & Onset Lines Only" and role == "Normal":
            continue
        line_rows.append(
            {
                "Pos": pos,
                "File Line #": rec.line_number,
                "Δt (s)": round(rec.delta_t, 1),
                "Line Score": round(prob, 4),
                "Prediction Role": role,
                "Raw Payload Message": rec.raw_message,
                "Masked Model Input": rec.masked_message,
            }
        )

    df_lines = pd.DataFrame(line_rows)

    def _style_row(row: pd.Series) -> List[str]:
        if row["Prediction Role"] == "PREDICTED ONSET":
            return ["background-color: rgba(239, 68, 68, 0.28); font-weight: 600;"] * len(row)
        if row["Prediction Role"] == "Elevated Alert Score":
            return ["background-color: rgba(245, 158, 11, 0.18);"] * len(row)
        return [""] * len(row)

    st.dataframe(
        df_lines.style.apply(_style_row, axis=1),
        width="stretch",
        height=440,
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Section C: Model Evaluation (Reported Research Benchmarks)
# ---------------------------------------------------------------------------
def render_model_evaluation(plotly_template: str) -> None:
    st.markdown(
        """
        <div class="orvix-header">
            <div class="orvix-title">ORVIX Research Benchmark Evaluation</div>
            <p class="orvix-subtitle">
                Chronological leak-free IBM BlueGene/L (BGL) evaluation (4,747,963 log lines, 214.43 days;
                9,338 post-gap test windows with 805 anomalous windows over 61.41 days).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "**Reported Research Results Notice:** The figures and metrics below are **reported benchmark results from the ORVIX paper** "
        "on the full chronological IBM BGL test split — **not** newly measured live results on uploaded log files."
    )

    bench = load_benchmarks_cached()
    summary = bench["summary"]

    # 6 Core Reported KPI Cards
    m1, m2, m3 = st.columns(3)
    with m1:
        render_kpi_card("Tier-1 AUPRC (Reported)", f"{summary['tier1_auprc']:.4f}", "Word TF-IDF (10k, 1-2) + LR (C=1.0)")
    with m2:
        render_kpi_card("Tier-1 AUROC (Reported)", f"{summary['tier1_auroc']:.4f}", f"Unseen Drift AUPRC: {summary['tier1_unseen_auprc']:.4f}")
    with m3:
        render_kpi_card("Tier-1 False Alarms / Day", f"{summary['tier1_fa_per_day']:.2f}", "CPU inference: 0.841 ms/win (0 MB VRAM)")

    m4, m5, m6 = st.columns(3)
    with m4:
        render_kpi_card(
            "Model C AUPRC (Reported)",
            summary["model_c_auprc_reported"],
            f"Definitive dual-head 5-seed: {summary['model_c_auprc_definitive_5seed']} (Seed 42: {summary['model_c_auprc_seed42']:.4f})",
        )
    with m5:
        render_kpi_card(
            "Model C D1 First-Alert HR@1",
            summary["model_c_d1_first_hr1"],
            f"5-seed L3 Joint Supervision (D0: {summary['model_c_d0_first_hr1']})",
        )
    with m6:
        render_kpi_card(
            "End-to-End D1 HR@1 (98%-Val-Rec)",
            summary["e2e_r98_d1_hr1"],
            f"Skips 58.39% traffic | T2-verified FA/day: {summary['e2e_r98_t2_verified_fa_day']:.2f}",
        )

    st.markdown("---")

    # 1. Precision-Recall & ROC Curves
    curves = bench["curves"]
    if curves:
        st.subheader("1. Precision-Recall & ROC Curves (BGL Test Stream — Reported Benchmark)")
        fig_pr = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Precision-Recall Curves", "Receiver Operating Characteristic (ROC)"),
        )
        for name, info in curves.items():
            fig_pr.add_trace(
                go.Scatter(
                    x=info["rec"],
                    y=info["prec"],
                    mode="lines",
                    name=name,
                    line=dict(color=info["color"], width=2.3, dash=info["dash"]),
                ),
                row=1,
                col=1,
            )
            fig_pr.add_trace(
                go.Scatter(
                    x=info["fpr"],
                    y=info["tpr"],
                    mode="lines",
                    name=name,
                    showlegend=False,
                    line=dict(color=info["color"], width=2.3, dash=info["dash"]),
                ),
                row=1,
                col=2,
            )
        fig_pr.add_hline(y=0.2954, line_dash="dash", line_color="#EC4899", row=1, col=1, annotation_text="DeepLog AUPRC (0.2954)")
        fig_pr.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"), row=1, col=2)
        fig_pr.update_xaxes(title_text="Recall", range=[0, 1], row=1, col=1)
        fig_pr.update_yaxes(title_text="Precision", range=[0, 1.02], row=1, col=1)
        fig_pr.update_xaxes(title_text="False Positive Rate", range=[0, 1], row=1, col=2)
        fig_pr.update_yaxes(title_text="True Positive Rate", range=[0, 1.02], row=1, col=2)
        fig_pr.update_layout(
            template=plotly_template,
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
            margin=dict(l=40, r=20, t=80, b=40),
        )
        st.plotly_chart(fig_pr, width="stretch")

    # 2. Model Comparison Chart (Table II)
    st.subheader("2. Model Comparison Across Detection & Drift Generalization (Table II)")
    df_t2 = bench["table_ii"]
    c_bar, c_fa = st.columns(2)
    with c_bar:
        fig_cmp = go.Figure()
        fig_cmp.add_trace(
            go.Bar(name="Test AUPRC", x=df_t2["Model"], y=df_t2["AUPRC_num"], marker_color="#2563EB")
        )
        fig_cmp.add_trace(
            go.Bar(name="Test AUROC", x=df_t2["Model"], y=df_t2["AUROC_num"], marker_color="#10B981")
        )
        fig_cmp.add_trace(
            go.Bar(name="Unseen-Drift AUPRC", x=df_t2["Model"], y=df_t2["Unseen_num"], marker_color="#8B5CF6")
        )
        fig_cmp.update_layout(
            template=plotly_template,
            barmode="group",
            title="AUPRC, AUROC & Unseen-Message Generalization",
            yaxis=dict(range=[0, 1.05]),
            height=390,
            margin=dict(l=40, r=20, t=55, b=80),
        )
        st.plotly_chart(fig_cmp, width="stretch")
    with c_fa:
        fig_fa = go.Figure(
            go.Bar(
                x=df_t2["Model"],
                y=df_t2["FA_num"],
                marker_color=["#2563EB" if v < 1.0 else "#EF4444" for v in df_t2["FA_num"]],
                text=[f"{v:.2f}" for v in df_t2["FA_num"]],
                textposition="outside",
            )
        )
        fig_fa.update_layout(
            template=plotly_template,
            title="Operational False Alarms per Day (61.41 Test Days, Lower is Better)",
            yaxis_title="False Alarms / Day",
            height=390,
            margin=dict(l=40, r=20, t=55, b=80),
        )
        st.plotly_chart(fig_fa, width="stretch")

    st.dataframe(
        df_t2[["Model", "AUPRC", "AUROC", "FA/day", "Unseen AUPRC", "Notes"]],
        width="stretch",
        hide_index=True,
    )

    # 3. Anomaly Distribution & 4. Window-Level Anomaly Timeline
    bgl_stats = bench["bgl_stats"]
    st.subheader("3. BGL Anomaly Distribution & Chronological Split Profile")
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        df_sp = bgl_stats["splits"]
        fig_sp = go.Figure()
        fig_sp.add_trace(go.Bar(name="Normal (y=0)", x=df_sp["Split"], y=df_sp["Normal"], marker_color="#3B82F6"))
        fig_sp.add_trace(go.Bar(name="Anomalous (y=1)", x=df_sp["Split"], y=df_sp["Anomalous"], marker_color="#EF4444"))
        fig_sp.update_layout(
            template=plotly_template,
            barmode="stack",
            title="Chronological Window Split Distribution (46,954 Post-Gap Windows)",
            yaxis_title="100-Line Windows",
            height=360,
        )
        st.plotly_chart(fig_sp, width="stretch")
    with d_col2:
        df_cat = bgl_stats["test_categories"]
        fig_cat = go.Figure(
            go.Bar(
                x=df_cat["Windows"][::-1],
                y=df_cat["Category"][::-1],
                orientation="h",
                marker_color="#F59E0B",
                text=df_cat["Windows"][::-1],
                textposition="outside",
            )
        )
        fig_cat.update_layout(
            template=plotly_template,
            title="Top 10 Alert Categories Among 805 Anomalous Test Windows",
            xaxis_title="Anomalous Test Windows",
            height=360,
        )
        st.plotly_chart(fig_cat, width="stretch")

    st.subheader("4. Window-Level Anomaly Timeline (214.43-Day Operational Stream)")
    daily_df = bgl_stats["daily_timeline"]
    if not daily_df.empty:
        fig_tl = make_subplots(specs=[[{"secondary_y": True}]])
        fig_tl.add_trace(
            go.Bar(
                x=daily_df["day_index"],
                y=daily_df["total_windows"],
                name="Total Windows / Day",
                marker_color="rgba(59, 130, 246, 0.45)",
            ),
            secondary_y=False,
        )
        fig_tl.add_trace(
            go.Scatter(
                x=daily_df["day_index"],
                y=daily_df["anomalous_windows"],
                name="Anomalous Windows / Day",
                mode="lines+markers",
                line=dict(color="#EF4444", width=2),
                marker=dict(size=4),
            ),
            secondary_y=True,
        )
        train_end_day = int(daily_df[daily_df["split"] == "train"]["day_index"].max())
        val_end_day = int(daily_df[daily_df["split"] == "val"]["day_index"].max())
        fig_tl.add_vline(x=train_end_day, line_dash="dash", line_color="#10B981", annotation_text="Train→Val Split")
        fig_tl.add_vline(x=val_end_day, line_dash="dash", line_color="#F59E0B", annotation_text="Val→Test Split")
        fig_tl.update_layout(
            template=plotly_template,
            title="Daily Window Volume & Anomaly Spikes Across BGL Stream",
            xaxis_title="Operational Day Index (0–214)",
            height=370,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_tl.update_yaxes(title_text="Total Windows / Day", secondary_y=False)
        fig_tl.update_yaxes(title_text="Anomalous Windows / Day", secondary_y=True)
        st.plotly_chart(fig_tl, width="stretch")
    else:
        st.info("Full daily timeline requires `data/manifest.parquet`.")

    # 5. First-Alert Localization Performance (Table III & Table VI)
    st.subheader("5. First-Alert Localization Performance & Two-Tier Cascade (Tables III & VI)")
    df_t3 = bench["table_iii"]
    df_t6 = bench["table_vi"]
    loc1, loc2 = st.columns(2)
    with loc1:
        fig_loc = go.Figure()
        fig_loc.add_trace(
            go.Bar(name="D1 First-Alert HR@1 (%)", x=df_t3["Loss / Baseline"], y=df_t3["D1_num"], marker_color="#10B981")
        )
        fig_loc.add_trace(
            go.Bar(name="D0 Argmax HR@1 (%)", x=df_t3["Loss / Baseline"], y=df_t3["D0_num"], marker_color="#3B82F6")
        )
        fig_loc.add_hline(y=57.52, line_dash="dot", line_color="#EF4444", annotation_text="Index-0 Baseline (57.52%)")
        fig_loc.update_layout(
            template=plotly_template,
            barmode="group",
            title="First-Alert HR@1 (%) by Loss & Decoder (805 Anomalous Windows)",
            yaxis=dict(range=[0, 105]),
            height=400,
            margin=dict(l=40, r=20, t=55, b=90),
        )
        st.plotly_chart(fig_loc, width="stretch")
    with loc2:
        fig_cas = go.Figure()
        fig_cas.add_trace(
            go.Scatter(
                x=df_t6["Pass-Through (%)"],
                y=df_t6["E2E_D1_num"],
                mode="markers+lines+text",
                text=[op.split(":")[1].strip() if ":" in op else op for op in df_t6["Operating Point"]],
                textposition="top center",
                marker=dict(size=11, color="#2563EB"),
                line=dict(color="#2563EB", width=2),
                name="E2E D1 HR@1 (%)",
            )
        )
        fig_cas.update_layout(
            template=plotly_template,
            title="End-to-End Two-Tier Cascade: Tier-2 Traffic (%) vs D1 HR@1 (%)",
            xaxis_title="Windows Forwarded to Tier-2 (%)",
            yaxis_title="End-to-End D1 First-Alert HR@1 (%)",
            yaxis=dict(range=[70, 100]),
            height=400,
        )
        st.plotly_chart(fig_cas, width="stretch")

    st.markdown("**Table III — First-Alert HR@1 (%) by Loss Formulation & Decoder (Reported)**")
    st.dataframe(
        df_t3[["Loss / Baseline", "D0 (%)", "D1 (%)", "D2 (%)", "D3 (%)", "Any-alert HR@1 (%)"]],
        width="stretch",
        hide_index=True,
    )
    st.markdown("**Table VI — End-to-End Two-Tier Cascade Operating Points (Reported 5-Seed Mean ± SD)**")
    st.dataframe(
        df_t6[["Operating Point", "Pass-Through (%)", "T1 Recall (%)", "T1 FA/day", "T2-Ver. FA/day", "T2-Ver. F1", "E2E D1 HR@1"]],
        width="stretch",
        hide_index=True,
    )

    verified_report = CHECKPOINTS_DIR / "verified_evaluation_report.json"
    if verified_report.exists():
        with st.expander("Locally Verified Checkpoint Evaluation Report (`checkpoints/verified_evaluation_report.json`)"):
            with open(verified_report, "r", encoding="utf-8") as f:
                st.json(json.load(f))


# ---------------------------------------------------------------------------
# Main App Shell & Sidebar Navigation
# ---------------------------------------------------------------------------
def main() -> None:
    pipeline = load_orvix_pipeline()

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Live Detection"

    with st.sidebar:
        st.markdown("## ORVIX AIOps Console")
        st.caption("Two-Tier Log Anomaly Detection & Failure-Onset Localization")

        nav_options = ["Live Detection", "Failure Analysis", "Model Evaluation"]
        current_idx = nav_options.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in nav_options else 0
        page = st.radio("Navigation", nav_options, index=current_idx)
        st.session_state["nav_page"] = page

        st.markdown("---")
        theme_choice = st.radio("Interface Theme", ["Dark", "Light"], horizontal=True)
        dark_mode = theme_choice == "Dark"
        plotly_template = "plotly_dark" if dark_mode else "plotly_white"

        st.markdown("---")
        st.markdown("### Pipeline Configuration")
        op_label = st.selectbox(
            "Tier-1 Screening Operating Point",
            list(OPERATING_POINT_LABELS.keys()),
            index=0,
        )
        op_key = OPERATING_POINT_LABELS[op_label]
        if op_key == "custom":
            tier1_threshold = st.slider(
                "Custom Tier-1 Threshold (τ₁)",
                min_value=0.01,
                max_value=0.99,
                value=float(pipeline.calibration.get("tier1_98_val_recall", 0.0699)),
                step=0.005,
                format="%.4f",
            )
        else:
            tier1_threshold = float(pipeline.calibration.get(op_key, 0.0699))
            st.caption(f"Calibrated gate `τ₁ = {tier1_threshold:.4f}`")

        decoder_choice = st.selectbox(
            "Tier-2 Onset Decoder",
            [
                "D1: First Threshold (Paper Winner)",
                "D0: Honest Argmax",
                "D2: Score Jump",
                "D3: Position Penalty",
            ],
            index=0,
        )
        decoder_code = decoder_choice.split(":")[0]
        d1_threshold = st.slider(
            "D1 Onset Threshold (τ_onset)",
            min_value=0.05,
            max_value=0.95,
            value=float(pipeline.calibration.get("tier2_d1_tau", 0.30)),
            step=0.05,
            disabled=(decoder_code != "D1"),
        )
        promote_all = st.checkbox("Diagnostic: Run Tier-2 on all windows", value=False)
        pad_partial = st.checkbox("Pad trailing lines (<100) into final window", value=False)

        st.markdown("---")
        st.markdown("### Checkpoint Readiness")
        st.write(f"Device: `{pipeline.status.device}`")
        st.write(f"Tier-1 TF-IDF+LR: {'✅ Ready' if pipeline.status.tier1_ready else '❌ Missing'}")
        st.write(f"Tier-2 Model C (L3): {'✅ Ready' if pipeline.status.tier2_ready else '❌ Missing'}")
        st.write(f"MiniLM-L6-v2 Encoder: {'✅ Ready' if pipeline.status.encoder_ready else '❌ Missing'}")

    inject_theme_css(dark_mode)

    if page == "Live Detection":
        render_live_detection(
            pipeline=pipeline,
            plotly_template=plotly_template,
            tier1_threshold=tier1_threshold,
            d1_threshold=d1_threshold,
            decoder_name=decoder_code,
            promote_all=promote_all,
            pad_partial=pad_partial,
        )
    elif page == "Failure Analysis":
        render_failure_analysis(
            pipeline=pipeline,
            plotly_template=plotly_template,
            d1_threshold=d1_threshold,
            decoder_name=decoder_code,
        )
    else:
        render_model_evaluation(plotly_template=plotly_template)


if __name__ == "__main__":
    main()
