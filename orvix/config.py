"""Configuration, model hyperparameters, paths, and reported paper benchmarks for ORVIX."""

import os
from pathlib import Path
from typing import Dict, Any

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "orvix_logo.png"
ICON_PATH = ASSETS_DIR / "orvix_icon.png"
DATA_DIR = Path(os.environ.get("ORVIX_DATA_DIR", str(ROOT_DIR / "data")))
CHECKPOINTS_DIR = Path(os.environ.get("ORVIX_CHECKPOINTS_DIR", str(ROOT_DIR / "checkpoints")))
REVISION_DIR = DATA_DIR / "revision_experiments"
SAMPLE_DIR = DATA_DIR / "sample_dataset"

# Checkpoint paths
TIER1_CHECKPOINT_PATH = CHECKPOINTS_DIR / "tier1_tfidf_lr.joblib"
TIER2_CHECKPOINT_PATH = CHECKPOINTS_DIR / "tier2_model_c_l3_seed42.pt"
LEGACY_FALLBACK_TIER2_PATH = REVISION_DIR / "definitive_modelc_checkpoints" / "L3_definitive_seed42.pt"
CALIBRATION_CONFIG_PATH = CHECKPOINTS_DIR / "calibration_config.json"

# Model hyperparameters (Sections III-E & III-F of ORVIX_ICMCSI_PAPER.pdf)
WINDOW_SIZE = 100
TIER1_MAX_FEATURES = 10000
TIER1_NGRAM_RANGE = (1, 2)
TIER1_C = 1.0

EMBEDDING_MODEL_ID = os.environ.get("ORVIX_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_DIM = 384
D_MODEL = 384
NHEAD = 6
NUM_LAYERS = 3
DIM_FEEDFORWARD = 1024
DROPOUT = 0.1
MAX_SEQ_LENGTH = 128

# L3 Joint Supervision loss weights (Equation 3)
LAMBDA_LINE_BCE = 1.0
LAMBDA_ONSET_CE = 2.0

# Split & corpus constants from meta.json / Section III-C
TEST_SPAN_DAYS = 61.4084
CORPUS_SPAN_DAYS = 214.43

# Default calibration metadata (populated/overridden by calibration_config.json when present)
DEFAULT_THRESHOLDS: Dict[str, float] = {
    "tier1_max_f1": 0.4618,
    "tier1_95_val_recall": 0.0759,
    "tier1_98_val_recall": 0.0699,
    "tier2_det_tau": 0.725065,
    "tier2_d1_tau": 0.3000,
    "tier2_d3_lambda": 0.05,
}

OPERATING_POINT_LABELS: Dict[str, str] = {
    "98%-Val-Recall Gate (Paper Default)": "tier1_98_val_recall",
    "95%-Val-Recall Gate": "tier1_95_val_recall",
    "Max-F1 Gate (High Precision)": "tier1_max_f1",
    "Custom Threshold": "custom",
}

# Sample log files
DEMO_SHORT_LOG = SAMPLE_DIR / "bgl_demo_short.log"
DEFAULT_SAMPLE_LOG = SAMPLE_DIR / "bgl_test_sample.log"
NORMAL_SAMPLE_LOG = SAMPLE_DIR / "BGL_top_2k.log"

# Research paper PDF location (root in research workspace, docs/ in lean deploy repo)
PAPER_PDF_PATH = (
    ROOT_DIR / "docs" / "ORVIX_ICMCSI_PAPER.pdf"
    if (ROOT_DIR / "docs" / "ORVIX_ICMCSI_PAPER.pdf").exists()
    else ROOT_DIR / "ORVIX_ICMCSI_PAPER.pdf"
)

# Reported research benchmarks (strictly from ORVIX_ICMCSI_PAPER.pdf Tables II, III, IV, VI)
REPORTED_PAPER_SUMMARY: Dict[str, Any] = {
    "tier1_auprc": 0.9133,
    "tier1_auroc": 0.9621,
    "tier1_fa_per_day": 0.11,
    "tier1_unseen_auprc": 0.9065,
    "tier1_cpu_ms_per_win": 0.841,
    "model_c_auprc_reported": "0.9335 ± 0.0191",
    "model_c_auprc_definitive_5seed": "0.9305 ± 0.0170",
    "model_c_auprc_seed42": 0.9474,
    "model_c_d1_first_hr1": "94.76% ± 1.64%",
    "model_c_d0_first_hr1": "90.91% ± 1.69%",
    "e2e_r98_d1_hr1": "93.62% ± 1.58%",
    "e2e_r98_pass_through_pct": 41.61,
    "e2e_r98_t1_recall_pct": 98.39,
    "e2e_r98_t2_verified_fa_day": 0.20,
    "test_windows": 9338,
    "test_anomalous_windows": 805,
    "test_days": 61.41,
}

REPORTED_TABLE_II = [
    {
        "Model": "Word TF-IDF + LR (Tier-1)",
        "AUPRC": "0.9133",
        "AUPRC_num": 0.9133,
        "AUROC": "0.9621",
        "AUROC_num": 0.9621,
        "FA/day": "0.11",
        "FA_num": 0.11,
        "Unseen AUPRC": "0.9065",
        "Unseen_num": 0.9065,
        "Notes": "CPU only, 0.841 ms/win",
    },
    {
        "Model": "Model C (Definitive, Seed 42)",
        "AUPRC": "0.9474",
        "AUPRC_num": 0.9474,
        "AUROC": "0.9897",
        "AUROC_num": 0.9897,
        "FA/day": "0.50",
        "FA_num": 0.50,
        "Unseen AUPRC": "0.9475",
        "Unseen_num": 0.9475,
        "Notes": "Deployed Tier-2 checkpoint",
    },
    {
        "Model": "Model C (Definitive Dual-Head, 5-Seed)",
        "AUPRC": "0.9305 ± 0.0170",
        "AUPRC_num": 0.9305,
        "AUROC": "0.9739 ± 0.0190",
        "AUROC_num": 0.9739,
        "FA/day": "0.33 ± 0.23",
        "FA_num": 0.33,
        "Unseen AUPRC": "0.9346 ± 0.0193",
        "Unseen_num": 0.9346,
        "Notes": "Section III-F dual-head L3",
    },
    {
        "Model": "Model C (Legacy 3-Head, 5-Seed)",
        "AUPRC": "0.9335 ± 0.0191",
        "AUPRC_num": 0.9335,
        "AUROC": "0.9696 ± 0.0246",
        "AUROC_num": 0.9696,
        "FA/day": "0.26 ± 0.12",
        "FA_num": 0.26,
        "Unseen AUPRC": "0.9310 ± 0.0225",
        "Unseen_num": 0.9310,
        "Notes": "Earlier 3-head benchmark",
    },
    {
        "Model": "DistilBERT",
        "AUPRC": "0.9247",
        "AUPRC_num": 0.9247,
        "AUROC": "0.9659",
        "AUROC_num": 0.9659,
        "FA/day": "0.05",
        "FA_num": 0.05,
        "Unseen AUPRC": "0.9241",
        "Unseen_num": 0.9241,
        "Notes": "28.5 ms/win, 850 MB VRAM",
    },
    {
        "Model": "DeepLog",
        "AUPRC": "0.2954",
        "AUPRC_num": 0.2954,
        "AUROC": "0.7751",
        "AUROC_num": 0.7751,
        "FA/day": "65.30",
        "FA_num": 65.30,
        "Unseen AUPRC": "0.1404",
        "Unseen_num": 0.1404,
        "Notes": "Template-ID SSL baseline",
    },
    {
        "Model": "LogBERT",
        "AUPRC": "0.1420",
        "AUPRC_num": 0.1420,
        "AUROC": "0.6840",
        "AUROC_num": 0.6840,
        "FA/day": "58.62",
        "FA_num": 58.62,
        "Unseen AUPRC": "0.0810",
        "Unseen_num": 0.0810,
        "Notes": "Template-ID SSL baseline",
    },
]

REPORTED_TABLE_III = [
    {"Loss / Baseline": "L0 (MIL attention, 2-seed)", "D0 (%)": "2.30", "D1 (%)": "51.43", "D2 (%)": "16.89", "D3 (%)": "57.95", "Any-alert HR@1 (%)": "57.70", "D1_num": 51.43, "D0_num": 2.30},
    {"Loss / Baseline": "L1 (line BCE, 2-seed)", "D0 (%)": "17.83", "D1 (%)": "88.20", "D2 (%)": "37.45", "D3 (%)": "95.03", "Any-alert HR@1 (%)": "95.03", "D1_num": 88.20, "D0_num": 17.83},
    {"Loss / Baseline": "L2 (onset CE, 2-seed)", "D0 (%)": "90.25", "D1 (%)": "92.42", "D2 (%)": "90.75", "D3 (%)": "90.25", "Any-alert HR@1 (%)": "95.53", "D1_num": 92.42, "D0_num": 90.25},
    {"Loss / Baseline": "L3 (definitive, Seed 42)", "D0 (%)": "88.82", "D1 (%)": "93.91", "D2 (%)": "81.24", "D3 (%)": "92.30", "Any-alert HR@1 (%)": "94.29", "D1_num": 93.91, "D0_num": 88.82},
    {"Loss / Baseline": "L3 (definitive, 5-seed mean ± SD)", "D0 (%)": "90.91 ± 1.69", "D1 (%)": "94.76 ± 1.64", "D2 (%)": "86.46 ± 4.54", "D3 (%)": "94.36 ± 2.20", "Any-alert HR@1 (%)": "95.58 ± 1.66", "D1_num": 94.76, "D0_num": 90.91},
    {"Loss / Baseline": "Line-level Word TF-IDF", "D0 (%)": "85.22", "D1 (%)": "94.78", "D2 (%)": "63.23", "D3 (%)": "80.75", "Any-alert HR@1 (%)": "95.65", "D1_num": 94.78, "D0_num": 85.22},
]

REPORTED_TABLE_VI = [
    {"Operating Point": "Base (C=1.0): Max-F1 (0.4618)", "Pass-Through (%)": 7.01, "T1 Recall (%)": 80.50, "T1 FA/day": 0.11, "T2-Ver. FA/day": 0.00, "T2-Ver. F1": "0.8627 ± 0.041", "E2E D1 HR@1": "77.59 ± 1.39%", "E2E_D1_num": 77.59},
    {"Operating Point": "Base (C=1.0): 95%-Val-Rec (0.0759)", "Pass-Through (%)": 41.21, "T1 Recall (%)": 98.14, "T1 FA/day": 49.80, "T2-Ver. FA/day": 0.19, "T2-Ver. F1": "0.9053 ± 0.040", "E2E D1 HR@1": "93.49 ± 1.57%", "E2E_D1_num": 93.49},
    {"Operating Point": "Base (C=1.0): 98%-Val-Rec (0.0699)", "Pass-Through (%)": 41.61, "T1 Recall (%)": 98.39, "T1 FA/day": 50.38, "T2-Ver. FA/day": 0.20, "T2-Ver. F1": "0.9056 ± 0.040", "E2E D1 HR@1": "93.62 ± 1.58%", "E2E_D1_num": 93.62},
    {"Operating Point": "Tuned (C=5.0): 90%-Rec (0.1937)", "Pass-Through (%)": 8.19, "T1 Recall (%)": 89.94, "T1 FA/day": 0.67, "T2-Ver. FA/day": 0.01, "T2-Ver. F1": "0.9069 ± 0.044", "E2E D1 HR@1": "86.11 ± 1.87%", "E2E_D1_num": 86.11},
    {"Operating Point": "Tuned (C=5.0): 98%-Rec (0.0181)", "Pass-Through (%)": 48.12, "T1 Recall (%)": 99.13, "T1 FA/day": 60.17, "T2-Ver. FA/day": 0.31, "T2-Ver. F1": "0.9037 ± 0.039", "E2E D1 HR@1": "94.26 ± 1.59%", "E2E_D1_num": 94.26},
    {"Operating Point": "No Screener (100% Tier-2)", "Pass-Through (%)": 100.0, "T1 Recall (%)": 100.0, "T1 FA/day": 138.95, "T2-Ver. FA/day": 0.33, "T2-Ver. F1": "0.9039 ± 0.040", "E2E D1 HR@1": "94.76 ± 1.64%", "E2E_D1_num": 94.76},
]
