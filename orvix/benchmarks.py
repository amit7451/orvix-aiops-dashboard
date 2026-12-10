"""
Loads reported research benchmark artifacts from `data/` and `data/revision_experiments/`
for the Model Evaluation view (strictly separated from live inference outputs).
"""

import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .config import (
    DATA_DIR,
    REPORTED_PAPER_SUMMARY,
    REPORTED_TABLE_II,
    REPORTED_TABLE_III,
    REPORTED_TABLE_VI,
    REVISION_DIR,
)


def load_pr_roc_curves() -> Dict[str, Dict[str, Any]]:
    """Loads saved test-stream PR and ROC arrays from the paper's benchmark files."""
    specs = [
        ("Word TF-IDF + LR (Tier-1)", DATA_DIR / "tfidf_test_scores.npz", "#2563EB", "solid"),
        ("Model C (Semantic Transformer)", DATA_DIR / "modelc_test_scores.npz", "#10B981", "dash"),
        ("DistilBERT", DATA_DIR / "distilbert_test_scores.npz", "#8B5CF6", "dashdot"),
        ("LogBERT (Template IDs)", DATA_DIR / "logbert_test_scores.npz", "#EF4444", "dot"),
    ]
    curves: Dict[str, Dict[str, Any]] = {}
    for label, path, color, dash in specs:
        if not path.exists():
            continue
        arr = np.load(path)
        curves[label] = {
            "prec": arr["prec_arr"],
            "rec": arr["rec_arr"],
            "fpr": arr["fpr_arr"],
            "tpr": arr["tpr_arr"],
            "color": color,
            "dash": dash,
        }
    return curves


def load_bgl_distribution_and_timeline() -> Dict[str, Any]:
    """
    Loads chronological split distribution, daily volume / anomaly timeline, and
    test-set alert category breakdown from `manifest.parquet`.
    """
    manifest_path = DATA_DIR / "manifest.parquet"
    if not manifest_path.exists():
        # Static fallback directly matching Section III-C and III-D of the paper
        return {
            "source": "reported_constants",
            "splits": pd.DataFrame([
                {"Split": "Train", "Normal": 30479, "Anomalous": 3705, "Total": 34184, "Anomaly Rate (%)": 10.84},
                {"Split": "Validation", "Normal": 3140, "Anomalous": 292, "Total": 3432, "Anomaly Rate (%)": 8.51},
                {"Split": "Test", "Normal": 8533, "Anomalous": 805, "Total": 9338, "Anomaly Rate (%)": 8.62},
            ]),
            "daily_timeline": pd.DataFrame(),
            "test_categories": pd.DataFrame([
                {"Category": "APPSEV", "Windows": 456},
                {"Category": "KERNRTSP", "Windows": 88},
                {"Category": "KERNMC", "Windows": 85},
                {"Category": "KERNREC", "Windows": 59},
                {"Category": "KERNTERM", "Windows": 59},
                {"Category": "APPRES", "Windows": 38},
                {"Category": "KERNMNTF", "Windows": 33},
                {"Category": "APPTO", "Windows": 25},
                {"Category": "KERNSOCK", "Windows": 21},
                {"Category": "MASABNORM", "Windows": 19},
            ]),
        }

    df = pd.read_parquet(manifest_path)

    split_rows = []
    for sp, name in [("train", "Train"), ("val", "Validation"), ("test", "Test")]:
        sub = df[df["split"] == sp]
        total = int(len(sub))
        anom = int(sub["label"].sum())
        norm = total - anom
        split_rows.append({
            "Split": name,
            "Normal": norm,
            "Anomalous": anom,
            "Total": total,
            "Anomaly Rate (%)": round(anom / max(total, 1) * 100.0, 2),
        })

    daily = (
        df.groupby(["day_index", "split"], as_index=False)
        .agg(
            total_windows=("win_idx", "count"),
            anomalous_windows=("label", "sum"),
        )
        .sort_values("day_index")
    )
    daily["total_lines"] = daily["total_windows"] * 100

    test_anom = df[(df["split"] == "test") & (df["label"] == 1)]
    cat_counts = (
        test_anom["category_primary"]
        .value_counts()
        .head(10)
        .rename_axis("Category")
        .reset_index(name="Windows")
    )

    return {
        "source": "manifest.parquet",
        "splits": pd.DataFrame(split_rows),
        "daily_timeline": daily,
        "test_categories": cat_counts,
    }


def load_definitive_revision_summary() -> Dict[str, Any]:
    """Loads definitive 5-seed reconciliation metrics from `definitive_summary.json` if available."""
    summary_path = REVISION_DIR / "definitive_summary.json"
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def get_reported_benchmarks() -> Dict[str, Any]:
    """Returns all reported paper benchmark tables and saved evaluation curves."""
    return {
        "summary": REPORTED_PAPER_SUMMARY,
        "table_ii": pd.DataFrame(REPORTED_TABLE_II),
        "table_iii": pd.DataFrame(REPORTED_TABLE_III),
        "table_vi": pd.DataFrame(REPORTED_TABLE_VI),
        "curves": load_pr_roc_curves(),
        "bgl_stats": load_bgl_distribution_and_timeline(),
        "definitive_json": load_definitive_revision_summary(),
    }
