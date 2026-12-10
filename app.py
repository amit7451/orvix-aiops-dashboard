"""
ORVIX: Two-Tier Log Anomaly Detection and Failure-Onset Localization.
Modern Apple-inspired Streamlit web dashboard with lightweight CSS transitions.

Run with:
    streamlit run app.py
"""

import base64
from datetime import datetime, timezone
import html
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
    ICON_PATH,
    LOGO_PATH,
    NORMAL_SAMPLE_LOG,
    PAPER_PDF_PATH,
)
from orvix.inference import ORVIXPipeline, PipelineInferenceResult, WindowInferenceResult
from orvix.preprocessing import LogWindow, ParseSummary, parse_bgl_stream

st.set_page_config(
    page_title="ORVIX · Log Anomaly & Onset Localization",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

GITHUB_REPO_URL = "https://github.com/amit7451/orvix-aiops-dashboard"

SENSITIVITY_PRESETS: Dict[str, str] = {
    "Balanced · 98% Recall (Default)": "tier1_98_val_recall",
    "Standard · 95% Recall": "tier1_95_val_recall",
    "Strict · Max F1": "tier1_max_f1",
}


# ---------------------------------------------------------------------------
# Modern Apple-Style CSS & Lightweight Micro-Animations
# ---------------------------------------------------------------------------
def inject_apple_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --apple-bg: #F5F5F7;
            --apple-surface: #FFFFFF;
            --apple-surface-glass: rgba(255, 255, 255, 0.82);
            --apple-border: #E5E5EA;
            --apple-border-hover: #D2D2D7;
            --apple-ink: #1D1D1F;
            --apple-muted: #6E6E73;
            --apple-subtle: #86868B;
            --apple-blue: #0071E3;
            --apple-blue-hover: #0077ED;
            --apple-green: #34C759;
            --apple-amber: #FF9500;
            --apple-red: #FF3B30;
            --ease-apple: cubic-bezier(0.22, 1, 0.36, 1);
        }

        @keyframes appleFadeUp {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes softPulse {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.45; transform: scale(0.9); }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
            }
        }

        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Inter", system-ui, sans-serif;
            -webkit-font-smoothing: antialiased;
        }

        .stApp {
            background: radial-gradient(circle at 12% 0%, #FFFFFF 0%, #F5F5F7 48%, #EFEFF4 100%);
            color: var(--apple-ink);
        }

        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 3rem;
            max-width: 1240px;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border-right: 1px solid var(--apple-border);
        }

        section[data-testid="stSidebar"] [role="radiogroup"] {
            gap: 0.3rem;
        }

        section[data-testid="stSidebar"] [role="radiogroup"] label {
            border-radius: 10px;
            padding: 0.48rem 0.7rem;
            white-space: nowrap;
            transition: background-color 0.16s var(--ease-apple), transform 0.16s var(--ease-apple);
            cursor: pointer;
        }

        /* Clean wrapped HTML table for research steps & findings (prevents dataframe cell clipping) */
        .apple-clean-table {
            width: 100%;
            border-collapse: collapse;
            background: #FFFFFF;
            border: 1px solid var(--apple-border);
            border-radius: 14px;
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
            margin-bottom: 1.15rem;
            font-size: 0.87rem;
        }

        .apple-clean-table th {
            text-align: left;
            padding: 0.72rem 1rem;
            background: #FAFAFC;
            color: var(--apple-muted);
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            border-bottom: 1px solid var(--apple-border);
        }

        .apple-clean-table td {
            padding: 0.78rem 1rem;
            color: var(--apple-ink);
            border-bottom: 1px solid #F2F2F7;
            vertical-align: top;
            line-height: 1.5;
            overflow-wrap: anywhere;
        }

        .apple-clean-table tr:last-child td {
            border-bottom: none;
        }

        .apple-clean-table tr:hover td {
            background: #FAFAFC;
        }

        section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background-color: #F2F2F7;
            transform: translateX(2px);
        }

        section[data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background-color: rgba(0, 113, 227, 0.10);
        }

        section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
            color: var(--apple-blue);
            font-weight: 600;
        }

        /* Hide unintended Streamlit toolbar clutter while keeping sidebar toggle clickable */
        header[data-testid="stHeader"] {
            background: transparent !important;
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            box-shadow: none !important;
            pointer-events: none;
        }

        header[data-testid="stHeader"] button {
            pointer-events: auto;
        }

        [data-testid="stToolbarActions"],
        [data-testid="stMainMenu"],
        [data-testid="stDeployButton"],
        [data-testid="stAppDeployButton"],
        [data-testid="stStatusWidget"],
        [data-testid="stDecoration"],
        #MainMenu {
            display: none !important;
        }

        .apple-fixed-header {
            position: sticky;
            top: 0.75rem;
            z-index: 95;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.85rem;
            background: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(22px);
            -webkit-backdrop-filter: blur(22px);
            border: 1px solid rgba(229, 229, 234, 0.95);
            box-shadow: 0 6px 24px rgba(0, 0, 0, 0.055), 0 0 0 1px rgba(255, 255, 255, 0.8) inset;
            border-radius: 16px;
            padding: 0.72rem 1.25rem;
            margin-bottom: 1.25rem;
            animation: appleFadeUp 0.34s var(--ease-apple) both;
        }

        .apple-gh-btn {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.32rem 0.78rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            text-decoration: none !important;
            color: #1D1D1F !important;
            background: #FFFFFF;
            border: 1px solid var(--apple-border-hover);
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
            transition: transform 0.18s var(--ease-apple), background-color 0.18s ease, color 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
            white-space: nowrap;
        }

        .apple-gh-btn svg {
            width: 15px;
            height: 15px;
            fill: currentColor;
            flex-shrink: 0;
        }

        .apple-gh-btn:hover {
            background: #1D1D1F;
            color: #FFFFFF !important;
            border-color: #1D1D1F;
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.14);
        }

        .apple-brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }

        .apple-nav-icon {
            width: 36px;
            height: 36px;
            border-radius: 9px;
            display: block;
            flex-shrink: 0;
        }

        .apple-brand-text {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            gap: 0.6rem;
        }

        .apple-brand-name {
            font-size: 1.38rem;
            font-weight: 800;
            letter-spacing: -0.035em;
            line-height: 1.05;
            color: var(--apple-ink);
            margin: 0;
        }

        .apple-brand-accent {
            color: var(--apple-blue);
        }

        .apple-brand-tagline {
            font-size: 0.86rem;
            font-weight: 500;
            color: var(--apple-muted);
            letter-spacing: -0.01em;
            margin: 0;
        }

        .apple-header-right {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
        }

        /* Modern Website Landing Hero */
        .apple-landing-hero {
            position: relative;
            overflow: hidden;
            background: radial-gradient(circle at 88% 18%, rgba(0, 113, 227, 0.30) 0%, rgba(0, 113, 227, 0.0) 52%),
                        linear-gradient(135deg, #181A20 0%, #1F2432 58%, #192136 100%);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 22px;
            padding: 2rem 2.15rem 1.85rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 18px 42px rgba(15, 23, 42, 0.14);
            color: #F5F5F7;
            animation: appleFadeUp 0.4s var(--ease-apple) both;
        }

        .apple-landing-top {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.9rem;
            margin-bottom: 1.15rem;
        }

        .apple-landing-logo {
            height: 48px;
            width: auto;
            display: block;
            border-radius: 10px;
        }

        .apple-landing-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            background: rgba(255, 255, 255, 0.10);
            color: #D6E6FF;
            border: 1px solid rgba(255, 255, 255, 0.14);
        }

        .apple-landing-title {
            font-size: 2.1rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            line-height: 1.14;
            color: #FFFFFF;
            margin: 0 0 0.6rem 0;
            max-width: 820px;
        }

        .apple-landing-sub {
            font-size: 0.98rem;
            color: #C2C8D6;
            line-height: 1.55;
            margin: 0 0 1.45rem 0;
            max-width: 760px;
        }

        .apple-landing-stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 0.75rem;
        }

        .apple-landing-stat {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 14px;
            padding: 0.82rem 1rem;
            backdrop-filter: blur(8px);
        }

        .apple-landing-stat-val {
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }

        .apple-landing-stat-lbl {
            font-size: 0.76rem;
            color: #A6B0C3;
            margin-top: 0.15rem;
        }

        .apple-section-divider {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            margin: 1.35rem 0 0.75rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid var(--apple-border);
        }

        .apple-section-title {
            font-size: 1.18rem;
            font-weight: 650;
            letter-spacing: -0.02em;
            color: var(--apple-ink);
        }

        .apple-section-caption {
            font-size: 0.82rem;
            color: var(--apple-muted);
        }

        /* Section Sub-Hero Header (Secondary Pages) */
        .apple-hero {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            background: var(--apple-surface-glass);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid rgba(255, 255, 255, 0.95);
            box-shadow: 0 3px 14px rgba(0, 0, 0, 0.03), 0 0 0 1px rgba(0, 0, 0, 0.04);
            border-radius: 16px;
            padding: 1rem 1.35rem;
            margin-bottom: 1.25rem;
            animation: appleFadeUp 0.36s var(--ease-apple) both;
        }

        .apple-eyebrow {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--apple-blue);
            margin-bottom: 0.2rem;
        }

        .apple-page-title {
            font-size: 1.5rem;
            font-weight: 650;
            letter-spacing: -0.025em;
            color: var(--apple-ink);
            margin: 0 0 0.18rem 0;
            line-height: 1.15;
        }

        .apple-page-sub {
            font-size: 0.90rem;
            color: var(--apple-muted);
            margin: 0;
            line-height: 1.45;
        }

        /* Team Footer */
        .apple-footer {
            margin-top: 2.5rem;
            background: var(--apple-surface);
            border: 1px solid var(--apple-border);
            border-radius: 18px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.025);
        }

        .apple-footer-top {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.5rem;
            padding-bottom: 0.9rem;
            margin-bottom: 1rem;
            border-bottom: 1px solid #F2F2F7;
        }

        .apple-footer-brand {
            font-size: 1.02rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--apple-ink);
        }

        .apple-footer-dept {
            font-size: 0.80rem;
            color: var(--apple-muted);
        }

        .apple-team-section-label {
            font-size: 0.72rem;
            font-weight: 650;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--apple-subtle);
            margin-bottom: 0.5rem;
        }

        .apple-team-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
            gap: 0.65rem;
        }

        .apple-member-card {
            background: #FAFAFC;
            border: 1px solid var(--apple-border);
            border-radius: 12px;
            padding: 0.72rem 0.9rem;
            transition: transform 0.18s var(--ease-apple), border-color 0.18s ease, background-color 0.18s ease;
        }

        .apple-member-card:hover {
            transform: translateY(-1px);
            border-color: var(--apple-border-hover);
            background: #FFFFFF;
        }

        .apple-member-mentor {
            background: rgba(0, 113, 227, 0.05);
            border-color: rgba(0, 113, 227, 0.24);
            margin-bottom: 0.9rem;
            display: inline-flex;
            flex-direction: column;
            min-width: 260px;
        }

        .apple-member-name {
            font-size: 0.88rem;
            font-weight: 600;
            color: var(--apple-ink);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.45rem;
        }

        .apple-member-email {
            font-size: 0.75rem;
            color: var(--apple-muted);
            margin-top: 0.18rem;
            word-break: break-all;
        }

        /* Elevated KPI & Content Cards */
        .apple-card {
            background: var(--apple-surface);
            border: 1px solid var(--apple-border);
            border-radius: 16px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
            transition: transform 0.22s var(--ease-apple), box-shadow 0.22s var(--ease-apple), border-color 0.22s ease;
            animation: appleFadeUp 0.4s var(--ease-apple) both;
            height: 100%;
        }

        .apple-card:hover {
            transform: translateY(-2px);
            border-color: var(--apple-border-hover);
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.055);
        }

        .apple-kpi-label {
            font-size: 0.75rem;
            font-weight: 550;
            color: var(--apple-muted);
            letter-spacing: 0.015em;
            margin-bottom: 0.35rem;
        }

        .apple-kpi-value {
            font-size: 1.65rem;
            font-weight: 650;
            letter-spacing: -0.025em;
            color: var(--apple-ink);
            line-height: 1.15;
        }

        .apple-kpi-sub {
            font-size: 0.78rem;
            color: var(--apple-subtle);
            margin-top: 0.32rem;
        }

        /* Compact Two-Tier Flow Strip */
        .apple-flow-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.55rem;
            background: var(--apple-surface);
            border: 1px solid var(--apple-border);
            border-radius: 14px;
            padding: 0.72rem 1rem;
            margin-bottom: 1rem;
            font-size: 0.83rem;
            color: var(--apple-muted);
            animation: appleFadeUp 0.42s var(--ease-apple) both;
        }

        .apple-flow-arrow {
            color: var(--apple-subtle);
            font-weight: 600;
        }

        /* Status Pills & Live Dot */
        .apple-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            padding: 0.26rem 0.72rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 550;
            background: #F2F2F7;
            color: var(--apple-ink);
            border: 1px solid var(--apple-border);
            white-space: nowrap;
        }

        .apple-pill-ok {
            background: rgba(52, 199, 89, 0.12);
            color: #1A7F37;
            border-color: rgba(52, 199, 89, 0.32);
        }

        .apple-pill-blue {
            background: rgba(0, 113, 227, 0.10);
            color: #0066CC;
            border-color: rgba(0, 113, 227, 0.25);
        }

        .apple-pill-warn {
            background: rgba(255, 149, 0, 0.12);
            color: #B25E00;
            border-color: rgba(255, 149, 0, 0.3);
        }

        .apple-pill-red {
            background: rgba(255, 59, 48, 0.12);
            color: #C91E15;
            border-color: rgba(255, 59, 48, 0.3);
        }

        .apple-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: var(--apple-green);
            display: inline-block;
            animation: softPulse 2.4s ease-in-out infinite;
        }

        /* Modern Tactile Apple Pill Buttons */
        div[data-testid="stButton"] > button,
        div[data-testid="stDownloadButton"] > button {
            border-radius: 980px !important;
            font-weight: 550 !important;
            font-size: 0.88rem !important;
            padding: 0.48rem 1.15rem !important;
            transition: transform 0.18s var(--ease-apple), box-shadow 0.2s var(--ease-apple), background-color 0.18s ease, border-color 0.18s ease !important;
        }

        div[data-testid="stButton"] > button[kind="primary"],
        div[data-testid="stDownloadButton"] > button[kind="primary"] {
            background: linear-gradient(180deg, #147CE5 0%, #0071E3 100%) !important;
            border: 1px solid #006AD4 !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 10px rgba(0, 113, 227, 0.22) !important;
        }

        div[data-testid="stButton"] > button[kind="primary"]:hover,
        div[data-testid="stDownloadButton"] > button[kind="primary"]:hover {
            background: linear-gradient(180deg, #1E85ED 0%, #0077ED 100%) !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 6px 18px rgba(0, 113, 227, 0.30) !important;
        }

        div[data-testid="stButton"] > button[kind="secondary"],
        div[data-testid="stDownloadButton"] > button[kind="secondary"] {
            background: #FFFFFF !important;
            border: 1px solid var(--apple-border-hover) !important;
            color: var(--apple-ink) !important;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
        }

        div[data-testid="stButton"] > button[kind="secondary"]:hover,
        div[data-testid="stDownloadButton"] > button[kind="secondary"]:hover {
            background: #F5F5F7 !important;
            border-color: #AEAEB2 !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06) !important;
        }

        div[data-testid="stButton"] > button:active,
        div[data-testid="stDownloadButton"] > button:active {
            transform: scale(0.98) !important;
        }

        /* Segmented Apple Tabs */
        .stTabs [data-baseweb="tab-list"] {
            background: #E8E8ED;
            padding: 4px;
            border-radius: 12px;
            gap: 4px;
            width: fit-content;
            border-bottom: none !important;
            margin-bottom: 1rem;
        }

        .stTabs [data-baseweb="tab"] {
            height: 34px;
            border-radius: 9px !important;
            padding: 0 16px !important;
            font-size: 0.86rem !important;
            font-weight: 500 !important;
            color: var(--apple-muted) !important;
            background: transparent !important;
            border: none !important;
            transition: background-color 0.2s var(--ease-apple), color 0.2s ease, box-shadow 0.2s ease !important;
        }

        .stTabs [data-baseweb="tab"]:hover {
            color: var(--apple-ink) !important;
        }

        .stTabs [aria-selected="true"] {
            background: #FFFFFF !important;
            color: var(--apple-ink) !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08) !important;
        }

        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Chart & DataFrame Card Wrappers */
        div[data-testid="stPlotlyChart"] {
            background: #FFFFFF;
            border: 1px solid var(--apple-border);
            border-radius: 16px;
            padding: 0.65rem 0.75rem 0.25rem;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
            transition: border-color 0.22s ease, box-shadow 0.22s ease;
            animation: appleFadeUp 0.42s var(--ease-apple) both;
        }

        div[data-testid="stPlotlyChart"]:hover {
            border-color: var(--apple-border-hover);
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.045);
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid var(--apple-border);
            border-radius: 14px;
            overflow: hidden;
            background: #FFFFFF;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
        }

        /* File Uploader Dropzone */
        div[data-testid="stFileUploaderDropzone"] {
            background: #FFFFFF;
            border: 1.5px dashed var(--apple-border-hover);
            border-radius: 14px;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }

        div[data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--apple-blue);
            background: rgba(0, 113, 227, 0.025);
        }

        /* Context Log List */
        .apple-context-list {
            background: var(--apple-surface);
            border: 1px solid var(--apple-border);
            border-radius: 16px;
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
            margin-bottom: 1.25rem;
            animation: appleFadeUp 0.42s var(--ease-apple) both;
        }

        .apple-context-row {
            padding: 0.75rem 1.05rem;
            border-bottom: 1px solid #F2F2F7;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.81rem;
            line-height: 1.48;
            overflow-wrap: anywhere;
            word-break: break-word;
            transition: background-color 0.16s ease;
        }

        .apple-context-row:last-child {
            border-bottom: none;
        }

        .apple-row-onset {
            background: rgba(255, 59, 48, 0.08);
            border-left: 3.5px solid var(--apple-red);
        }

        .apple-row-elevated {
            background: rgba(255, 149, 0, 0.06);
            border-left: 3.5px solid var(--apple-amber);
        }

        .apple-row-normal {
            background: #FFFFFF;
            border-left: 3.5px solid transparent;
        }

        .apple-row-normal:hover {
            background: #FAFAFC;
        }

        .apple-row-meta {
            color: var(--apple-muted);
            font-size: 0.74rem;
            margin-bottom: 0.2rem;
        }

        /* Clean Expander */
        div[data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid var(--apple-border);
            border-radius: 14px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_image_b64(path_str: str) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _navigate_to(target_page: str) -> None:
    """Callback that updates navigation state cleanly before the next rerun."""
    st.session_state["nav_page"] = target_page


def _render_clean_html_table(rows: List[Dict[str, str]]) -> None:
    """Renders a responsive wrapped HTML table so multi-sentence research cells never truncate."""
    if not rows:
        return
    cols = list(rows[0].keys())
    th_html = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body_html = ""
    for row in rows:
        tds = "".join(
            f"<td><strong>{html.escape(str(row[c]))}</strong></td>"
            if idx == 0
            else f"<td>{html.escape(str(row[c]))}</td>"
            for idx, c in enumerate(cols)
        )
        body_html += f"<tr>{tds}</tr>"
    st.markdown(
        _flat_html(
            f'<table class="apple-clean-table"><thead><tr>{th_html}</tr></thead><tbody>{body_html}</tbody></table>'
        ),
        unsafe_allow_html=True,
    )


def _flat_html(markup: str) -> str:
    """Flattens indented multi-line HTML so CommonMark never splits tags into code blocks."""
    return "".join(line.strip() for line in markup.splitlines() if line.strip())


def render_fixed_header(pipeline: ORVIXPipeline, active_page: str) -> None:
    icon_b64 = get_image_b64(str(ICON_PATH))
    icon_img = (
        f'<img class="apple-nav-icon" src="data:image/png;base64,{icon_b64}" alt="ORVIX icon" />'
        if icon_b64
        else ""
    )
    status_badge = (
        f'<span class="apple-pill apple-pill-ok"><span class="apple-dot"></span>Two-Tier Ready · {pipeline.status.device.upper()}</span>'
        if pipeline.status.all_ready
        else '<span class="apple-pill apple-pill-warn">Checkpoints Required</span>'
    )
    page_badge = f'<span class="apple-pill apple-pill-blue">{html.escape(active_page)}</span>'
    github_svg = (
        '<svg viewBox="0 0 24 24" aria-hidden="true">'
        '<path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56 '
        '0-.28-.01-1.02-.02-2-3.2.69-3.88-1.54-3.88-1.54-.52-1.33-1.28-1.68-1.28-1.68-1.05-.72.08-.7.08-.7 '
        '1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.69 '
        '0-1.26.45-2.29 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11.03 11.03 0 0 1 5.78 0c2.2-1.49 '
        '3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.8 1.19 1.83 1.19 3.09 0 4.42-2.69 5.4-5.26 5.68.41.36.78 '
        '1.06.78 2.14 0 1.54-.01 2.79-.01 3.17 0 .31.21.67.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5z"/>'
        "</svg>"
    )
    github_link = (
        f'<a class="apple-gh-btn" href="{GITHUB_REPO_URL}" target="_blank" '
        f'rel="noopener noreferrer" aria-label="View ORVIX on GitHub">{github_svg}<span>GitHub</span></a>'
    )
    st.markdown(
        _flat_html(
            f"""
            <div class="apple-fixed-header">
                <div class="apple-brand-wrap">
                    {icon_img}
                    <div class="apple-brand-text">
                        <span class="apple-brand-name">ORVIX<span class="apple-brand-accent">.</span></span>
                        <span class="apple-brand-tagline">Two-Tier Log Anomaly &amp; Onset Localization</span>
                    </div>
                </div>
                <div class="apple-header-right">
                    {page_badge}
                    {status_badge}
                    {github_link}
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_landing_hero() -> None:
    logo_b64 = get_image_b64(str(LOGO_PATH))
    logo_html = (
        f'<img class="apple-landing-logo" src="data:image/png;base64,{logo_b64}" alt="ORVIX Logo" />'
        if logo_b64
        else '<div style="font-size:1.8rem;font-weight:800;color:#FFFFFF;">ORVIX</div>'
    )
    st.markdown(
        _flat_html(
            f"""
            <section class="apple-landing-hero">
                <div class="apple-landing-top">
                    {logo_html}
                    <span class="apple-landing-badge">AIOps Research Framework · IBM BlueGene/L</span>
                </div>
                <h1 class="apple-landing-title">Two-Tier Log Anomaly Detection &amp; Failure-Onset Localization</h1>
                <p class="apple-landing-sub">
                    Screen 100-line log windows on CPU in under a millisecond with Word TF-IDF + Logistic Regression,
                    then escalate flagged windows to Model C (frozen MiniLM + inter-arrival timing + 3-layer Transformer)
                    to pinpoint the earliest initiating alert line.
                </p>
                <div class="apple-landing-stats">
                    <div class="apple-landing-stat">
                        <div class="apple-landing-stat-val">0.9133</div>
                        <div class="apple-landing-stat-lbl">Tier-1 AUPRC · 0.11 FA/day</div>
                    </div>
                    <div class="apple-landing-stat">
                        <div class="apple-landing-stat-val">94.76%</div>
                        <div class="apple-landing-stat-lbl">Model C D1 First-Alert HR@1</div>
                    </div>
                    <div class="apple-landing-stat">
                        <div class="apple-landing-stat-val">58.39%</div>
                        <div class="apple-landing-stat-lbl">Tier-2 Traffic Skipped at 98% Recall</div>
                    </div>
                </div>
            </section>
            """
        ),
        unsafe_allow_html=True,
    )
    cta_1, cta_2, _ = st.columns([1.15, 1.25, 2.2])
    with cta_1:
        st.button(
            "Explore Benchmarks →",
            key="landing_eval_btn",
            on_click=_navigate_to,
            args=("Model Evaluation",),
            width="stretch",
        )
    with cta_2:
        st.button(
            "Read Research & Paper →",
            key="landing_res_btn",
            on_click=_navigate_to,
            args=("ORVIX Model Research",),
            width="stretch",
        )

    st.markdown(
        _flat_html(
            """
            <div class="apple-section-divider">
                <span class="apple-section-title">Live Detection Workspace</span>
                <span class="apple-section-caption">Select a demo stream or upload a BGL log file</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    authors = [
        ("Anjali Gurjar", "gurjaranjali677@gmail.com"),
        ("Archie Jindal", "archiejindal06@gmail.com"),
        ("Amit Kumar", "amitkumarstm1507@gmail.com"),
        ("Avinash Sharma", "avinashsh.006@gmail.com"),
        ("Akshat Saxena", "akshatsaxena728@gmail.com"),
    ]
    author_cards = "".join(
        _flat_html(
            f"""
            <div class="apple-member-card">
                <div class="apple-member-name">
                    <span>{name}</span>
                    <span class="apple-pill">Author</span>
                </div>
                <div class="apple-member-email">{email}</div>
            </div>
            """
        )
        for name, email in authors
    )

    st.markdown(
        _flat_html(
            f"""
            <footer class="apple-footer">
                <div class="apple-footer-top">
                    <div class="apple-footer-brand">ORVIX · Two-Tier Log Anomaly &amp; Onset Localization</div>
                    <div class="apple-footer-dept">Department of Computer Science and Engineering (AIML) · KIET Deemed to be University, Uttar Pradesh, India</div>
                </div>
                <div class="apple-team-section-label">Project Mentor</div>
                <div class="apple-member-card apple-member-mentor">
                    <div class="apple-member-name">
                        <span>Anuraag Raj Narayan</span>
                        <span class="apple-pill apple-pill-blue">Mentor</span>
                    </div>
                    <div class="apple-member-email">anurag.narayan@kiet.edu</div>
                </div>
                <div class="apple-team-section-label">Research Authors</div>
                <div class="apple-team-grid">
                    {author_cards}
                </div>
            </footer>
            """
        ),
        unsafe_allow_html=True,
    )


def render_hero(eyebrow: str, title: str, subtitle: str, badge_html: str = "") -> None:
    right_html = f"<div>{badge_html}</div>" if badge_html else ""
    st.markdown(
        _flat_html(
            f"""
            <div class="apple-hero">
                <div>
                    <div class="apple-eyebrow">{eyebrow}</div>
                    <h1 class="apple-page-title">{title}</h1>
                    <p class="apple-page-sub">{subtitle}</p>
                </div>
                {right_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="apple-kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        _flat_html(
            f"""
            <div class="apple-card">
                <div class="apple-kpi-label">{label}</div>
                <div class="apple-kpi-value">{value}</div>
                {sub_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def fmt_epoch(epoch: int) -> str:
    if epoch <= 0:
        return "—"
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def apply_apple_plotly_layout(fig: go.Figure, title: str = "", height: int = 350) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(size=14, color="#1D1D1F"), x=0.0, xanchor="left") if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="-apple-system, BlinkMacSystemFont, Inter, sans-serif", color="#1D1D1F", size=12),
        height=height,
        margin=dict(l=48, r=22, t=48 if title else 24, b=46),
        xaxis=dict(showgrid=False, linecolor="#E5E5EA", zeroline=False, automargin=True),
        yaxis=dict(gridcolor="#F2F2F7", linecolor="#E5E5EA", zeroline=False, automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#1D1D1F", bordercolor="#1D1D1F", font=dict(color="#FFFFFF", size=12)),
    )
    return fig


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ORVIX models...")
def load_orvix_pipeline() -> ORVIXPipeline:
    return ORVIXPipeline()


@st.cache_data(show_spinner=False)
def load_benchmarks_cached() -> Dict[str, Any]:
    return get_reported_benchmarks()


def read_file_bytes(path: Path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def run_analysis(
    pipeline: ORVIXPipeline,
    raw_bytes: bytes,
    source_name: str,
    tier1_threshold: float,
    d1_threshold: float,
) -> Dict[str, Any]:
    parse_summary = parse_bgl_stream(raw_bytes, pad_partial=False)
    inference_res: Optional[PipelineInferenceResult] = None
    if parse_summary.windows and pipeline.status.tier1_ready:
        inference_res = pipeline.run_pipeline(
            windows=parse_summary.windows,
            tier1_threshold=tier1_threshold,
            d1_onset_threshold=d1_threshold,
            decoder_name="D1",
            promote_all_to_tier2=False,
        )
    return {
        "source_name": source_name,
        "parse_summary": parse_summary,
        "inference": inference_res,
    }


# ---------------------------------------------------------------------------
# Page 1: Live Detection
# ---------------------------------------------------------------------------
def render_live_detection(pipeline: ORVIXPipeline, tier1_threshold: float, d1_threshold: float) -> None:
    render_landing_hero()

    if not pipeline.status.tier1_ready:
        st.error("Checkpoints are missing. Run `python train_models.py` locally and refresh.")
        return

    c_mode, c_input = st.columns([1.15, 2.85])
    with c_mode:
        input_mode = st.radio("Log Source", ["Sample Log", "Upload File"], horizontal=True)

    raw_bytes: Optional[bytes] = None
    source_name = ""

    with c_input:
        if input_mode == "Sample Log":
            samples = {}
            if DEMO_SHORT_LOG.exists():
                samples["Quick Demo · 500 lines (Normal + Cascading Failures)"] = DEMO_SHORT_LOG
            if DEFAULT_SAMPLE_LOG.exists():
                samples["Test Sample · 1,200 lines (12 Windows)"] = DEFAULT_SAMPLE_LOG
            if NORMAL_SAMPLE_LOG.exists():
                samples["Normal Baseline · 2,000 lines (20 Windows)"] = NORMAL_SAMPLE_LOG

            if not samples:
                st.error("No sample BGL logs found in `data/sample_dataset/`.")
                return

            chosen = st.selectbox("Select Demo Stream", list(samples.keys()))
            sample_path = samples[chosen]
            raw_bytes = read_file_bytes(sample_path)
            source_name = sample_path.name
        else:
            uploaded = st.file_uploader("Upload BGL log (.log or .txt)", type=["log", "txt"])
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                source_name = uploaded.name

    run_key = (source_name, len(raw_bytes) if raw_bytes else 0, round(tier1_threshold, 6))
    is_small = raw_bytes is not None and len(raw_bytes) < 2_000_000
    manual_trigger = False
    if raw_bytes is not None and not is_small:
        manual_trigger = st.button("Analyze Log File", type="primary")

    if raw_bytes is not None and (manual_trigger or (is_small and st.session_state.get("last_run_key") != run_key)):
        with st.spinner(f"Analyzing `{source_name}`..."):
            st.session_state["last_run_key"] = run_key
            st.session_state["analysis_bundle"] = run_analysis(
                pipeline=pipeline,
                raw_bytes=raw_bytes,
                source_name=source_name,
                tier1_threshold=tier1_threshold,
                d1_threshold=d1_threshold,
            )
            inf_res: Optional[PipelineInferenceResult] = st.session_state["analysis_bundle"]["inference"]
            if inf_res and inf_res.results:
                verified = [r.window_index for r in inf_res.results if r.tier2_verified_anomaly]
                flagged = [r.window_index for r in inf_res.results if r.tier1_flagged]
                st.session_state["selected_window_idx"] = verified[0] if verified else (flagged[0] if flagged else 0)

    bundle = st.session_state.get("analysis_bundle")
    if not bundle:
        st.info("Upload a BGL `.log` or `.txt` file above to begin.")
        return

    parse_summary: ParseSummary = bundle["parse_summary"]
    inf: Optional[PipelineInferenceResult] = bundle["inference"]

    for warn in parse_summary.warnings:
        if "omitted per the ORVIX" not in warn:
            st.warning(warn)

    if inf is None or inf.total_windows == 0:
        return

    # 4 Clean KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        extra = f" · {parse_summary.malformed_lines} malformed skipped" if parse_summary.malformed_lines else ""
        render_kpi("Log Lines", f"{parse_summary.valid_lines:,}", f"Source: {bundle['source_name']}{extra}")
    with k2:
        render_kpi("100-Line Windows", f"{inf.total_windows:,}", f"Normal windows: {inf.normal_count}")
    with k3:
        anom_cnt = inf.tier2_verified_anomalies if inf.tier2_executed else inf.tier1_flagged_count
        render_kpi(
            "Anomalous Windows",
            f"{anom_cnt:,}",
            f"Tier-1 flagged: {inf.tier1_flagged_count} · Tier-2 verified: {inf.tier2_verified_anomalies}",
        )
    with k4:
        render_kpi(
            "Pipeline Latency",
            f"{inf.total_ms:.0f} ms",
            f"Tier-1: {inf.tier1_ms:.1f} ms · Tier-2: {inf.tier2_ms:.1f} ms",
        )

    st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)

    # Compact two-tier flow indicator
    t2_badge = (
        f'<span class="apple-pill apple-pill-ok">Tier 2 · Model C verified {inf.tier2_verified_anomalies}/{inf.tier2_analyzed_count}</span>'
        if inf.tier2_executed
        else '<span class="apple-pill">Tier 2 · Standby (0 flagged)</span>'
    )
    st.markdown(
        _flat_html(
            f"""
            <div class="apple-flow-strip">
                <span class="apple-pill apple-pill-blue">Tier 1 · CPU TF-IDF Gate (τ₁ = {inf.tier1_threshold:.4f})</span>
                <span class="apple-flow-arrow">→</span>
                <span>Forwarded <strong>{inf.tier1_flagged_count}</strong> of {inf.total_windows} windows</span>
                <span class="apple-flow-arrow">→</span>
                {t2_badge}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # Window Anomaly Probability Timeline
    win_ids = [r.window_index for r in inf.results]
    t1_probs = [r.tier1_prob for r in inf.results]
    t2_x = [r.window_index for r in inf.results if r.tier2_ran]
    t2_y = [r.tier2_det_prob for r in inf.results if r.tier2_ran]

    bar_colors = [
        "#FF3B30" if r.tier2_verified_anomaly else ("#FF9500" if r.tier1_flagged else "#0071E3")
        for r in inf.results
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=win_ids,
            y=t1_probs,
            name="Tier-1 Score (TF-IDF + LR)",
            marker=dict(color=bar_colors, cornerradius=6),
            hovertemplate="Window %{x}<br>Tier-1 Prob: %{y:.4f}<extra></extra>",
        )
    )
    if t2_x:
        fig.add_trace(
            go.Scatter(
                x=t2_x,
                y=t2_y,
                mode="markers+lines",
                name="Tier-2 Verified (Model C)",
                marker=dict(size=9, color="#1D1D1F", line=dict(width=1.5, color="#FFFFFF")),
                line=dict(color="#1D1D1F", width=1.8, dash="dot"),
                hovertemplate="Window %{x}<br>Tier-2 Prob: %{y:.4f}<extra></extra>",
            )
        )
    fig.add_hline(
        y=inf.tier1_threshold,
        line_dash="dash",
        line_color="#86868B",
        annotation_text=f"Gate τ₁ = {inf.tier1_threshold:.4f}",
        annotation_position="top left",
        annotation_bgcolor="rgba(255,255,255,0.88)",
    )
    apply_apple_plotly_layout(fig, title="Window Anomaly Scores", height=330)
    fig.update_xaxes(title_text="Window Index", dtick=1 if len(win_ids) <= 20 else None)
    fig.update_yaxes(title_text="Probability", range=[0.0, 1.08])
    st.plotly_chart(fig, width="stretch")

    # Window Summary Table & Clean Jump Action
    rows = []
    for r in inf.results:
        rows.append(
            {
                "Window": f"#{r.window_index}",
                "Log Lines": f"{r.line_start}–{r.line_end}",
                "Time (UTC)": fmt_epoch(r.epoch_start),
                "Tier-1 Prob": round(r.tier1_prob, 4),
                "Tier-2 Prob": round(r.tier2_det_prob, 4) if r.tier2_det_prob is not None else None,
                "Status": "Anomalous" if r.tier2_verified_anomaly else ("Tier-1 Cleared" if not r.tier1_flagged else "Flagged · Normal"),
                "Onset Pos": r.predicted_onset_pos,
                "Predicted Earliest Alert": r.predicted_onset_message or "—",
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
        column_config={
            "Predicted Earliest Alert": st.column_config.TextColumn(
                "Predicted Earliest Alert",
                width="large",
            ),
        },
    )

    st.markdown("<div style='height: 0.45rem'></div>", unsafe_allow_html=True)
    c_pick, c_go, c_dl = st.columns([2.4, 1.15, 1.15])
    with c_pick:
        cur_idx = st.session_state.get("selected_window_idx", 0)
        if cur_idx not in win_ids:
            cur_idx = 0
        chosen_win = st.selectbox(
            "Inspect Window",
            options=win_ids,
            index=win_ids.index(cur_idx),
            label_visibility="collapsed",
            format_func=lambda i: (
                f"Window #{i} (Lines {inf.results[i].line_start}–{inf.results[i].line_end}) · "
                f"{'Anomalous' if inf.results[i].tier2_verified_anomaly else 'Normal'}"
            ),
        )
        st.session_state["selected_window_idx"] = chosen_win
    with c_go:
        st.button(
            "Failure Analysis →",
            type="primary",
            width="stretch",
            key="live_to_failure_btn",
            on_click=_navigate_to,
            args=("Failure Analysis",),
        )
    with c_dl:
        if input_mode == "Sample Log" and raw_bytes is not None:
            st.download_button(
                "Download Sample",
                data=raw_bytes,
                file_name=source_name,
                mime="text/plain",
                width="stretch",
            )


# ---------------------------------------------------------------------------
# Page 2: Failure Analysis
# ---------------------------------------------------------------------------
def render_failure_analysis(pipeline: ORVIXPipeline, d1_threshold: float) -> None:
    render_hero(
        eyebrow="ORVIX · ONSET LOCALIZATION",
        title="Failure Analysis",
        subtitle="Pinpoint the predicted earliest alert line inside a 100-line window (operational onset proxy).",
        badge_html='<span class="apple-pill apple-pill-blue">Model C · D1 Decoder</span>',
    )

    bundle = st.session_state.get("analysis_bundle")
    if not bundle or bundle.get("inference") is None or bundle["inference"].total_windows == 0:
        st.info("Analyze a log stream in **Live Detection** first to inspect windows here.")
        return

    inf: PipelineInferenceResult = bundle["inference"]
    win_ids = [r.window_index for r in inf.results]
    cur_idx = st.session_state.get("selected_window_idx", 0)
    if cur_idx not in win_ids:
        cur_idx = 0

    selected_idx = st.selectbox(
        "Window",
        options=win_ids,
        index=win_ids.index(cur_idx),
        format_func=lambda i: (
            f"Window #{i} · Lines {inf.results[i].line_start}–{inf.results[i].line_end} · "
            f"{'Anomalous' if inf.results[i].tier2_verified_anomaly else 'Normal'} "
            f"(T1={inf.results[i].tier1_prob:.3f})"
        ),
    )
    st.session_state["selected_window_idx"] = selected_idx
    win: LogWindow = inf.windows[selected_idx]
    res: WindowInferenceResult = inf.results[selected_idx]

    if not res.tier2_ran:
        st.info(
            f"Window #{selected_idx} scored `{res.tier1_prob:.4f}` (below Tier-1 gate `{inf.tier1_threshold:.4f}`), "
            "so Tier-2 was skipped to save compute."
        )
        if pipeline.status.tier2_ready and pipeline.status.encoder_ready:
            if st.button("Run Tier-2 Inspection on This Window", type="primary"):
                with st.spinner("Running Model C on this window..."):
                    single_res = pipeline.run_pipeline(
                        windows=[win],
                        tier1_threshold=0.0,
                        d1_onset_threshold=d1_threshold,
                        decoder_name="D1",
                        promote_all_to_tier2=True,
                    ).results[0]
                    single_res.window_index = res.window_index
                    single_res.tier1_flagged = res.tier1_flagged
                    inf.results[selected_idx] = single_res
                    st.rerun()
        return

    assert res.line_probs is not None and res.predicted_onset_pos is not None
    onset_pos = res.predicted_onset_pos
    onset_line = win.lines[onset_pos]

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi(
            "Tier-2 Anomaly Confidence",
            f"{res.tier2_det_prob:.4f}" if res.tier2_det_prob is not None else "—",
            f"Tier-1 screening score: {res.tier1_prob:.4f}",
        )
    with c2:
        render_kpi(
            "Predicted Earliest Alert",
            f"Line {onset_pos} of 99",
            f"File line #{onset_line.line_number} · Δt = {onset_line.delta_t:.1f}s",
        )
    with c3:
        render_kpi(
            "Peak Onset Score",
            f"{float(res.line_probs[onset_pos]):.4f}",
            f"Decoder D1 (threshold {inf.d1_onset_threshold:.2f})",
        )

    st.markdown("<div style='height: 0.9rem'></div>", unsafe_allow_html=True)

    positions = list(range(len(win.lines)))
    line_probs = res.line_probs.astype(float)
    bar_colors = [
        "#FF3B30" if i == onset_pos else ("#FF9500" if line_probs[i] >= inf.d1_onset_threshold else "#D1D1D6")
        for i in positions
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=positions,
            y=line_probs,
            marker=dict(color=bar_colors, cornerradius=4),
            hovertemplate="Pos %{x} (Line %{customdata[0]})<br>Score: %{y:.4f}<br>%{customdata[1]}<extra></extra>",
            customdata=[[ln.line_number, ln.raw_message[:75] or ln.masked_message[:75]] for ln in win.lines],
        )
    )
    fig.add_hline(
        y=inf.d1_onset_threshold,
        line_dash="dash",
        line_color="#86868B",
        annotation_text=f"D1 τ = {inf.d1_onset_threshold:.2f}",
        annotation_position="top left",
        annotation_bgcolor="rgba(255,255,255,0.88)",
    )
    onset_text_pos = "top right" if onset_pos < 8 else ("top left" if onset_pos > 91 else "top center")
    fig.add_trace(
        go.Scatter(
            x=[onset_pos],
            y=[min(1.06, float(line_probs[onset_pos]) + 0.05)],
            mode="markers+text",
            text=[f"Onset · Pos {onset_pos}"],
            textposition=onset_text_pos,
            marker=dict(color="#FF3B30", size=10, symbol="circle"),
            showlegend=False,
        )
    )
    apply_apple_plotly_layout(fig, title=f"Line-Level Alert Scores · Window #{selected_idx}", height=325)
    fig.update_xaxes(title_text="Intra-Window Line Position (0–99)")
    fig.update_yaxes(title_text="Alert Score", range=[0.0, 1.22])
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Context Around Predicted Onset")
    ctx_start = max(0, onset_pos - 3)
    ctx_end = min(len(win.lines), onset_pos + 5)
    rows_html = ['<div class="apple-context-list">']
    for pos in range(ctx_start, ctx_end):
        rec = win.lines[pos]
        prob = float(line_probs[pos])
        if pos == onset_pos:
            row_cls = "apple-row-onset"
            badge = '<span class="apple-pill apple-pill-red">PREDICTED ONSET</span>'
        elif prob >= inf.d1_onset_threshold:
            row_cls = "apple-row-elevated"
            badge = '<span class="apple-pill apple-pill-warn">ELEVATED</span>'
        else:
            row_cls = "apple-row-normal"
            badge = '<span class="apple-pill">NORMAL</span>'
        msg_text = html.escape(rec.raw_message or rec.masked_message or "(empty)")
        rows_html.append(
            f'<div class="apple-context-row {row_cls}">'
            f'<div class="apple-row-meta">pos {pos:02d} · line #{rec.line_number} · Δt {rec.delta_t:.1f}s · score {prob:.4f} &nbsp; {badge}</div>'
            f"<div>{msg_text}</div>"
            f"</div>"
        )
    rows_html.append("</div>")
    st.markdown("".join(rows_html), unsafe_allow_html=True)

    st.markdown("#### All 100 Log Lines")
    view_filter = st.radio("Show", ["All 100 Lines", "Elevated & Onset Only"], horizontal=True, label_visibility="collapsed")
    line_rows = []
    for pos, rec in enumerate(win.lines):
        prob = float(line_probs[pos])
        if pos == onset_pos:
            role = "Predicted Onset"
        elif prob >= inf.d1_onset_threshold:
            role = "Elevated"
        else:
            role = "Normal"
        if view_filter == "Elevated & Onset Only" and role == "Normal":
            continue
        line_rows.append(
            {
                "Pos": pos,
                "Line #": rec.line_number,
                "Δt (s)": round(rec.delta_t, 1),
                "Score": round(prob, 4),
                "Role": role,
                "Log Message": rec.raw_message or rec.masked_message,
            }
        )

    df_lines = pd.DataFrame(line_rows)

    def _row_tint(row: pd.Series) -> List[str]:
        if row["Role"] == "Predicted Onset":
            return ["background-color: rgba(255, 59, 48, 0.14); font-weight: 600;"] * len(row)
        if row["Role"] == "Elevated":
            return ["background-color: rgba(255, 149, 0, 0.10);"] * len(row)
        return [""] * len(row)

    st.dataframe(
        df_lines.style.apply(_row_tint, axis=1),
        width="stretch",
        height=420,
        hide_index=True,
        column_config={
            "Log Message": st.column_config.TextColumn("Log Message", width="large"),
        },
    )


# ---------------------------------------------------------------------------
# Page 3: Model Evaluation (Reported Benchmarks)
# ---------------------------------------------------------------------------
def render_model_evaluation() -> None:
    render_hero(
        eyebrow="ORVIX · REPORTED BENCHMARKS",
        title="Model Evaluation",
        subtitle="Reported IBM BGL test-split benchmarks (9,338 windows · 805 anomalous · 61.41 days), separate from live inference.",
        badge_html='<span class="apple-pill">Reported Paper Metrics</span>',
    )

    bench = load_benchmarks_cached()
    s = bench["summary"]

    r1_c1, r1_c2, r1_c3 = st.columns(3)
    with r1_c1:
        render_kpi("Tier-1 AUPRC", f"{s['tier1_auprc']:.4f}", "Word TF-IDF (10k, 1–2) + LR (C=1.0)")
    with r1_c2:
        render_kpi("Tier-1 AUROC", f"{s['tier1_auroc']:.4f}", f"Unseen drift AUPRC: {s['tier1_unseen_auprc']:.4f}")
    with r1_c3:
        render_kpi("Tier-1 False Alarms / Day", f"{s['tier1_fa_per_day']:.2f}", "0.841 ms/window on CPU")

    st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    with r2_c1:
        render_kpi(
            "Model C AUPRC",
            s["model_c_auprc_reported"],
            f"Dual-head 5-seed: {s['model_c_auprc_definitive_5seed']} · Seed 42: {s['model_c_auprc_seed42']:.4f}",
        )
    with r2_c2:
        render_kpi("Model C D1 First-Alert HR@1", s["model_c_d1_first_hr1"], f"D0 Argmax: {s['model_c_d0_first_hr1']}")
    with r2_c3:
        render_kpi("End-to-End D1 HR@1", s["e2e_r98_d1_hr1"], "98%-Val-Recall gate · 0.20 verified FA/day")

    st.markdown("<div style='height: 1.1rem'></div>", unsafe_allow_html=True)

    tab_det, tab_data, tab_loc = st.tabs(["Detection & Models", "Dataset & Timeline", "Onset Localization"])

    with tab_det:
        curves = bench["curves"]
        df_t2 = bench["table_ii"]
        col_pr, col_cmp = st.columns(2)
        with col_pr:
            if curves:
                fig_pr = go.Figure()
                for name, info in curves.items():
                    fig_pr.add_trace(
                        go.Scatter(
                            x=info["rec"],
                            y=info["prec"],
                            mode="lines",
                            name=name,
                            line=dict(color=info["color"], width=2.3, dash=info["dash"]),
                        )
                    )
                fig_pr.add_hline(y=0.2954, line_dash="dash", line_color="#FF9500", annotation_text="DeepLog (0.2954)")
                apply_apple_plotly_layout(fig_pr, title="Precision-Recall Curves (Reported Test Stream)", height=360)
                fig_pr.update_xaxes(title_text="Recall", range=[0, 1])
                fig_pr.update_yaxes(title_text="Precision", range=[0, 1.03])
                st.plotly_chart(fig_pr, width="stretch")

        t2_short = [
            "TF-IDF+LR",
            "Model C (Seed 42)",
            "Model C (5-Seed)",
            "Model C (3-Head)",
            "DistilBERT",
            "DeepLog",
            "LogBERT",
        ]
        with col_cmp:
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(name="AUPRC", x=t2_short, y=df_t2["AUPRC_num"], marker=dict(color="#0071E3", cornerradius=5)))
            fig_cmp.add_trace(go.Bar(name="Unseen AUPRC", x=t2_short, y=df_t2["Unseen_num"], marker=dict(color="#34C759", cornerradius=5)))
            apply_apple_plotly_layout(fig_cmp, title="Detection & Drift Generalization (Table II)", height=365)
            fig_cmp.update_layout(barmode="group")
            fig_cmp.update_xaxes(tickangle=-18, automargin=True)
            fig_cmp.update_yaxes(range=[0, 1.06])
            st.plotly_chart(fig_cmp, width="stretch")

        st.dataframe(
            df_t2[["Model", "AUPRC", "AUROC", "FA/day", "Unseen AUPRC", "Notes"]],
            width="stretch",
            hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn("Model", width="medium"),
                "Notes": st.column_config.TextColumn("Notes", width="large"),
            },
        )

    with tab_data:
        bgl = bench["bgl_stats"]
        c_sp, c_cat = st.columns(2)
        with c_sp:
            df_sp = bgl["splits"]
            fig_sp = go.Figure()
            fig_sp.add_trace(go.Bar(name="Normal", x=df_sp["Split"], y=df_sp["Normal"], marker=dict(color="#0071E3", cornerradius=5)))
            fig_sp.add_trace(go.Bar(name="Anomalous", x=df_sp["Split"], y=df_sp["Anomalous"], marker=dict(color="#FF3B30", cornerradius=5)))
            apply_apple_plotly_layout(fig_sp, title="BGL Split Class Distribution", height=340)
            fig_sp.update_layout(barmode="stack")
            fig_sp.update_yaxes(title_text="Windows")
            st.plotly_chart(fig_sp, width="stretch")

        with c_cat:
            df_cat = bgl["test_categories"]
            fig_cat = go.Figure(
                go.Bar(
                    x=df_cat["Windows"][::-1],
                    y=df_cat["Category"][::-1],
                    orientation="h",
                    marker=dict(color="#FF9500", cornerradius=5),
                )
            )
            apply_apple_plotly_layout(fig_cat, title="Top 10 Alert Categories (Test Split)", height=340)
            fig_cat.update_xaxes(title_text="Anomalous Windows")
            st.plotly_chart(fig_cat, width="stretch")

        daily_df = bgl["daily_timeline"]
        if not daily_df.empty:
            fig_tl = make_subplots(specs=[[{"secondary_y": True}]])
            fig_tl.add_trace(
                go.Bar(
                    x=daily_df["day_index"],
                    y=daily_df["total_windows"],
                    name="Total Windows / Day",
                    marker=dict(color="rgba(0, 113, 227, 0.35)", cornerradius=3),
                ),
                secondary_y=False,
            )
            fig_tl.add_trace(
                go.Scatter(
                    x=daily_df["day_index"],
                    y=daily_df["anomalous_windows"],
                    name="Anomalous Windows / Day",
                    mode="lines",
                    line=dict(color="#FF3B30", width=2),
                ),
                secondary_y=True,
            )
            apply_apple_plotly_layout(fig_tl, title="214-Day Window-Level Anomaly Timeline", height=340)
            fig_tl.update_xaxes(title_text="Operational Day Index")
            fig_tl.update_yaxes(title_text="Total Windows", secondary_y=False)
            fig_tl.update_yaxes(title_text="Anomalous Windows", secondary_y=True)
            st.plotly_chart(fig_tl, width="stretch")

    with tab_loc:
        df_t3 = bench["table_iii"]
        df_t6 = bench["table_vi"]
        c_l1, c_l2 = st.columns(2)
        t3_short = [
            "L0 (MIL)",
            "L1 (Line BCE)",
            "L2 (Onset CE)",
            "L3 (Seed 42)",
            "L3 (5-Seed)",
            "Line TF-IDF",
        ]
        with c_l1:
            fig_loc = go.Figure()
            fig_loc.add_trace(go.Bar(name="D1 First-Alert HR@1 (%)", x=t3_short, y=df_t3["D1_num"], marker=dict(color="#34C759", cornerradius=5)))
            fig_loc.add_trace(go.Bar(name="D0 Argmax HR@1 (%)", x=t3_short, y=df_t3["D0_num"], marker=dict(color="#0071E3", cornerradius=5)))
            fig_loc.add_hline(
                y=57.52,
                line_dash="dot",
                line_color="#FF3B30",
                annotation_text="Index-0 (57.5%)",
                annotation_position="top right",
                annotation_bgcolor="rgba(255,255,255,0.88)",
            )
            apply_apple_plotly_layout(fig_loc, title="First-Alert HR@1 by Loss & Decoder (Table III)", height=365)
            fig_loc.update_layout(barmode="group")
            fig_loc.update_xaxes(tickangle=-18, automargin=True)
            fig_loc.update_yaxes(range=[0, 108])
            st.plotly_chart(fig_loc, width="stretch")

        cas_positions = ["top right", "bottom right", "top left", "top center", "top right", "bottom left"]
        with c_l2:
            fig_cas = go.Figure(
                go.Scatter(
                    x=df_t6["Pass-Through (%)"],
                    y=df_t6["E2E_D1_num"],
                    mode="markers+lines+text",
                    text=[op.split(":")[1].strip() if ":" in op else op for op in df_t6["Operating Point"]],
                    textposition=cas_positions[: len(df_t6)],
                    marker=dict(size=10, color="#0071E3", line=dict(width=1.5, color="#FFFFFF")),
                    line=dict(color="#0071E3", width=2.2),
                )
            )
            apply_apple_plotly_layout(fig_cas, title="Two-Tier Cascade Tradeoff (Table VI)", height=365)
            fig_cas.update_xaxes(title_text="Windows Promoted to Tier-2 (%)", range=[-2, 114])
            fig_cas.update_yaxes(title_text="End-to-End D1 HR@1 (%)", range=[72, 100])
            st.plotly_chart(fig_cas, width="stretch")

        st.dataframe(
            df_t6[["Operating Point", "Pass-Through (%)", "T1 Recall (%)", "T2-Ver. FA/day", "E2E D1 HR@1"]],
            width="stretch",
            hide_index=True,
            column_config={
                "Operating Point": st.column_config.TextColumn("Operating Point", width="large"),
            },
        )

    verified_report = CHECKPOINTS_DIR / "verified_evaluation_report.json"
    if verified_report.exists():
        with st.expander("Local Checkpoint Verification Report"):
            with open(verified_report, "r", encoding="utf-8") as f:
                st.json(json.load(f))


# ---------------------------------------------------------------------------
# Page 4: ORVIX Model Research
# ---------------------------------------------------------------------------
def render_model_research() -> None:
    render_hero(
        eyebrow="ORVIX · RESEARCH OVERVIEW",
        title="ORVIX Model Research",
        subtitle="Anti-leakage BGL preprocessing, dual-tier model design, empirical findings, and full conference paper.",
        badge_html='<span class="apple-pill apple-pill-blue">IEEE Double-Column Paper</span>',
    )

    tab_prep, tab_arch, tab_res, tab_paper = st.tabs(
        ["Data & Preprocessing", "Methods & Models", "Research Results", "Research Paper"]
    )

    with tab_prep:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi("IBM BGL Corpus", "4,747,963", "214.43 operational days")
        with c2:
            render_kpi("Alert Lines", "348,460", "7.34% of stream · 41 categories")
        with c3:
            render_kpi("100-Line Windows", "47,479", "46,954 post-gap · 525 gap isolated")
        with c4:
            render_kpi("Test Unseen Drift", "55.0%", "46.29% OOV tokens · 9.5× anomaly shift")

        st.markdown("<div style='height: 0.9rem'></div>", unsafe_allow_html=True)
        st.markdown("#### Four Anti-Leakage Preprocessing Steps")
        steps_rows = [
            {
                "Step": "1. Time-Based Splitting",
                "Protocol": "Chronological split into Train (34,184 windows · 108.85d), Val (3,432 · 44.17d), Test (9,338 · 61.41d)",
                "Leakage Prevented": "Eliminates future crash vocabulary leakage; isolates 525 boundary windows (300s gap).",
            },
            {
                "Step": "2. Drift-Driven Mining",
                "Protocol": "Drain3 template miner fitted strictly on Train split (295 unique templates)",
                "Leakage Prevented": "Preserves natural operational drift (46.29% OOV tokens in test stream).",
            },
            {
                "Step": "3. Field Exclusion & Masking",
                "Protocol": "Exclude Field [0] alert tag & Fields [2]–[8] headers; mask Fields [9+] into <HEX>, <NUM>, <PATH>, <NODE>, <IP>, <CORE>",
                "Leakage Prevented": "Prevents memorizing severity header FATAL (99.98% of alerts vs 11.52% of normal lines).",
            },
            {
                "Step": "4. Honest FA/Day Span",
                "Protocol": "Normalize test false alarms strictly by the 61.41-day test span",
                "Leakage Prevented": "Avoids ~3.5× false-alarm understatement from dividing by full 214.43-day corpus.",
            },
        ]
        _render_clean_html_table(steps_rows)

        st.markdown("#### Target Variables & Operational Proxy Audit")
        st.markdown(
            _flat_html(
                """
                <div class="apple-card">
                    <div style="font-size:0.9rem; line-height:1.65;">
                        <strong>Window Label (y ∈ {0, 1}):</strong> 1 if window contains at least one alert line, else 0.<br/>
                        <strong>Onset Position (k* ∈ {0, …, 99}):</strong> Index of the earliest alert line when y = 1. Because BGL has no causal dependency graph, <code>k*</code> serves as an operational proxy for failure initiation rather than causal root-cause proof.<br/>
                        <strong>40-Burst Stratified Audit (10–352 alerts, 11 subsystems):</strong> 38/40 (95.0%) earliest alerts matched initiating hardware/kernel/runtime fault triggers (e.g., <code>KERNSTOR</code>, <code>KERNREC</code>, <code>KERNRTSP</code>, <code>KERNTERM</code>, <code>KERNPOW</code>); 2/40 (5.0%) were low-severity hardware precursors one line prior.
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    with tab_arch:
        m_left, m_right = st.columns(2)
        with m_left:
            st.markdown(
                _flat_html(
                    """
                    <div class="apple-card">
                        <div class="apple-kpi-label">TIER 1 · LIGHTWEIGHT SCREENER</div>
                        <div style="font-size:1.15rem; font-weight:600; margin-bottom:0.5rem;">Word TF-IDF + Logistic Regression</div>
                        <ul style="margin:0; padding-left:1.15rem; font-size:0.88rem; color:#3A3A3C; line-height:1.65;">
                            <li><strong>Input:</strong> Space-joined masked payloads across 100-line window</li>
                            <li><strong>Vectorizer:</strong> Sublinear word TF-IDF, n-grams (1, 2), vocab 10,000</li>
                            <li><strong>Classifier:</strong> L2 Logistic Regression (C = 1.0, lbfgs)</li>
                            <li><strong>Compute:</strong> CPU-only, 0.841 ms/window, 0 MB GPU VRAM</li>
                            <li><strong>Gate:</strong> Validation-calibrated 98%-recall threshold (τ₁ = 0.0699) skips 58.39% of traffic</li>
                        </ul>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
        with m_right:
            st.markdown(
                _flat_html(
                    """
                    <div class="apple-card">
                        <div class="apple-kpi-label">TIER 2 · SEMANTIC LOCALIZER</div>
                        <div style="font-size:1.15rem; font-weight:600; margin-bottom:0.5rem;">Model C (L3 Dual-Head Transformer)</div>
                        <ul style="margin:0; padding-left:1.15rem; font-size:0.88rem; color:#3A3A3C; line-height:1.65;">
                            <li><strong>Embeddings:</strong> Frozen <code>all-MiniLM-L6-v2</code> (unnormalized mean pool, max_len=128, 384-D)</li>
                            <li><strong>Temporal Feature:</strong> δᵢ = log(1 + max(0, Δtᵢ)) concatenated → 385-D → 384-D</li>
                            <li><strong>Backbone:</strong> 3-layer Pre-LN Transformer (6 heads, FFN 1024, GELU, dropout 0.1, 4.43M params)</li>
                            <li><strong>Window Head:</strong> Softmax attention pooling + MLP (384 → 128 → 1)</li>
                            <li><strong>Onset Head:</strong> Element-wise MLP (384 → 128 → 1) scoring all 100 lines</li>
                        </ul>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 0.9rem'></div>", unsafe_allow_html=True)
        st.markdown("#### L3 Joint Multi-Task Loss & Onset Decoders")
        st.latex(r"\mathcal{L}_3 = \mathcal{L}_{\mathrm{det}} + 1.0\,\mathcal{L}_{\mathrm{line\_bce}} + 2.0\,\mathcal{L}_{\mathrm{onset\_ce}}, \qquad \mathcal{L}_{\mathrm{onset\_ce}} = -\log \frac{\exp(z_{k^*})}{\sum_{j=0}^{W-1} \exp(z_j)}")
        dec_rows = [
            {"Decoder": "D1 · First Threshold (Winner)", "Rule": "Earliest line i where σ(zᵢ) ≥ τ_val (fallback to D0)", "5-Seed First-Alert HR@1": "94.76% ± 1.64%"},
            {"Decoder": "D3 · Position Penalty", "Rule": "argmax_i (scoreᵢ − γ · i/W)", "5-Seed First-Alert HR@1": "94.36% ± 2.20%"},
            {"Decoder": "D0 · Honest Argmax", "Rule": "Highest logit zᵢ with 100-permutation tie breaking", "5-Seed First-Alert HR@1": "90.91% ± 1.69%"},
            {"Decoder": "D2 · Score Jump", "Rule": "Line with maximum positive inflection over previous line", "5-Seed First-Alert HR@1": "86.46% ± 4.54%"},
        ]
        _render_clean_html_table(dec_rows)

    with tab_res:
        st.markdown("#### Core Research Findings (9,338 Test Windows · 805 Anomalous)")
        findings_rows = [
            {
                "Study Axis": "Window Detection Equivalence",
                "Key Result": "Word TF-IDF + LR (0.9133 AUPRC, 0.11 FA/day) statistically ties Model C (0.9305 ± 0.0170 definitive; p = 0.656) while running on CPU in 0.841 ms.",
            },
            {
                "Study Axis": "Template-ID SSL Collapse",
                "Key Result": "DeepLog (0.2954 AUPRC, 65.30 FA/day) and LogBERT (0.1420 AUPRC, 58.62 FA/day) collapse under vocabulary drift & class imbalance.",
            },
            {
                "Study Axis": "Multi-Category Cascades (N=117)",
                "Key Result": "Model C (L3) achieves 93.85% ± 1.95% D1 HR@1 on multi-category windows (vs 34.19% Pos-0 baseline; 92.55% when onset ≠ majority category).",
            },
            {
                "Study Axis": "Calibration & Imbalance (60 Runs)",
                "Key Result": "Natural unweighted training preserves calibration (Model C ECE 0.0094 legacy / 0.0140 dual-head); focal loss & weighting degrade ECE without improving Model C AUPRC (p > 0.05).",
            },
            {
                "Study Axis": "2×2 Representation × Objective",
                "Key Result": "Dense MiniLM + supervised objective yields +0.3950 AUPRC interaction lift (p < 0.001) over discrete templates and unsupervised reconstruction.",
            },
            {
                "Study Axis": "Architecture & Encoder Ablations",
                "Key Result": "all-MiniLM-L6-v2 balances encoding speed (10.12 ms/win) and accuracy (0.9474 AUPRC Seed 42); 3-layer Transformer beats 1-layer onset HR@1 (93.91% vs 88.57%).",
            },
        ]
        _render_clean_html_table(findings_rows)

    with tab_paper:
        st.markdown(
            _flat_html(
                """
                <div class="apple-card">
                    <div class="apple-kpi-label">CONFERENCE PAPER · IEEE DOUBLE-COLUMN</div>
                    <div style="font-size:1.2rem; font-weight:600; color:#1D1D1F; margin-bottom:0.35rem;">
                        ORVIX: A Two-Tier Framework for Log Anomaly Detection and Root Cause Localization
                    </div>
                    <div style="font-size:0.86rem; color:#6E6E73; margin-bottom:0.8rem;">
                        Anjali Gurjar, Archie Jindal, Amit Kumar, Avinash Sharma, Akshat Saxena, Anuraag Raj Narayan<br/>
                        Department of Computer Science and Engineering (AIML), KIET Deemed to be University, Uttar Pradesh, India
                    </div>
                    <div style="font-size:0.9rem; color:#1D1D1F; line-height:1.58;">
                        <strong>Abstract:</strong> Logs contain vital signals about system failures, yet scale and cascade noise make pinpointing the initiating failure line difficult. ORVIX pairs a lightweight CPU Tier-1 TF-IDF + Logistic Regression screener with a Tier-2 semantic Transformer (Model C) combining frozen all-MiniLM-L6-v2 embeddings, log inter-arrival timing, and joint L3 supervision over window detection, line classification, and onset localization on the IBM BlueGene/L corpus.
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)

        if PAPER_PDF_PATH.exists():
            with open(PAPER_PDF_PATH, "rb") as pdf_file:
                pdf_bytes = pdf_file.read()
            st.download_button(
                label=f"Download Full Research Paper (PDF · {len(pdf_bytes) / 1024:.0f} KB)",
                data=pdf_bytes,
                file_name="ORVIX_ICMCSI_PAPER.pdf",
                mime="application/pdf",
                type="primary",
            )
        else:
            st.info("Research PDF (`ORVIX_ICMCSI_PAPER.pdf`) is not bundled in this local directory.")

        with st.expander("Paper Structure Summary (Sections I–V)"):
            st.markdown(
                "- **I. Introduction**: Motivates separating coarse anomaly screening from earliest-alert initiation localization.\n"
                "- **II. Literature Survey**: Contrasts clustering, supervised ML (He et al.), sequential/template models (DeepLog, LogBERT, LogAnomaly, LogRobust), parser-free BERT (Le & Zhang), and LLM-assisted diagnosis.\n"
                "- **III. Methodology**: Details BGL dataset (4,747,963 lines, 214.43 days), 4-step leak-free preprocessing, Tier-1 TF-IDF + LR, Tier-2 dual-head Model C with L3 joint loss, and onset decoders D0–D3.\n"
                "- **IV. Results**: Reports window detection (Table II), onset HR@1 ablation (Table III), multi-category cascades (Table IV), calibration (Table V), two-tier cascade operating points (Table VI), and one-factor sensitivity ablations (Table VII).\n"
                "- **V. Conclusion & Future Work**: Summarizes two-tier compute savings (58.39% Tier-2 bypass at 98% recall) and outlines Loghub expansion, drift adaptation, multimodal telemetry, and LLM remediation."
            )


# ---------------------------------------------------------------------------
# Sidebar Shell
# ---------------------------------------------------------------------------
def main() -> None:
    inject_apple_css()
    pipeline = load_orvix_pipeline()

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Live Detection"

    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=190)
        else:
            st.markdown("### ORVIX")
        st.caption("Two-Tier Log Anomaly & Onset Localization")
        st.markdown("---")

        nav_options = ["Live Detection", "Failure Analysis", "Model Evaluation", "ORVIX Model Research"]
        page = st.radio("Navigation", nav_options, key="nav_page", label_visibility="collapsed")

        st.markdown("---")
        preset = st.selectbox("Tier-1 Sensitivity", list(SENSITIVITY_PRESETS.keys()), key="sensitivity_preset")
        preset_key = SENSITIVITY_PRESETS[preset]
        tier1_threshold = float(pipeline.calibration.get(preset_key, 0.0699))
        d1_threshold = float(pipeline.calibration.get("tier2_d1_tau", 0.30))
        st.caption(f"Gate τ₁ = {tier1_threshold:.4f} · Onset τ = {d1_threshold:.2f}")

        st.markdown("---")
        if pipeline.status.all_ready:
            st.markdown(
                f'<span class="apple-pill apple-pill-ok"><span class="apple-dot"></span>Ready · {pipeline.status.device.upper()}</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="apple-pill apple-pill-warn">Checkpoints Missing</span>',
                unsafe_allow_html=True,
            )

    render_fixed_header(pipeline, active_page=page)

    if page == "Live Detection":
        render_live_detection(pipeline, tier1_threshold=tier1_threshold, d1_threshold=d1_threshold)
    elif page == "Failure Analysis":
        render_failure_analysis(pipeline, d1_threshold=d1_threshold)
    elif page == "Model Evaluation":
        render_model_evaluation()
    else:
        render_model_research()

    render_footer()


if __name__ == "__main__":
    main()
