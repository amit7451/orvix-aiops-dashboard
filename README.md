# ORVIX — Two-Tier Log Anomaly Detection & Failure-Onset Localization

**ORVIX** is a two-tier AIOps monitoring and log failure-onset localization application built from the research paper *"ORVIX: A Two-Tier Framework for Log Anomaly Detection and Root Cause Localization"* on IBM BlueGene/L (BGL) system logs.

This repository is packaged as a **lean, portable deployment bundle (~21 MB)** containing pre-trained Tier-1 & Tier-2 checkpoints, calibrated validation thresholds, reported research benchmarks, automated tests, Docker configuration, and curated BGL live-demo log files so you can run it immediately on **Windows, macOS, Linux, Docker, or Cloud platforms**.

---

## Architecture

ORVIX processes BGL logs in **100-line non-overlapping chronological windows** while strictly excluding ground-truth labels (`Field [0]`) and severity/metadata headers (`Fields [2]-[8]`):

1. **Tier-1 Screener (CPU Only)**:
   - Word-level TF-IDF (`ngram_range=(1, 2)`, vocabulary size `10,000`, `sublinear_tf=True`) + L2 Logistic Regression (`C=1.0`, `lbfgs`).
   - Screens incoming windows using only regex-masked payloads (`<HEX>`, `<NUM>`, `<PATH>`, `<NODE>`, `<IP>`, `<CORE>`).
   - Forwards windows exceeding a validation-calibrated gate (default `98%-Val-Recall`: `τ₁ = 0.0699`).

2. **Tier-2 Diagnoser — Model C (L3 Dual-Head Transformer)**:
   - Encodes each masked log line with frozen `sentence-transformers/all-MiniLM-L6-v2` (384-D, unnormalized mean pooling, `max_length=128`).
   - Concatenates log-transformed inter-arrival time $\delta_i = \log(1 + \max(0, \Delta t_i))$ (385-D → 384-D projection).
   - Runs a 3-layer Pre-LayerNorm Transformer Encoder (`6` heads, FFN `1024`, GELU, dropout `0.1`) with dual window-detection and line-onset heads trained under $\mathcal{L}_3 = \mathcal{L}_{\text{det}} + 1.0\,\mathcal{L}_{\text{line\_bce}} + 2.0\,\mathcal{L}_{\text{onset\_ce}}$.
   - Pinpoints the **predicted earliest alert line (`k*`)** via onset decoders (`D1` default, `D0`, `D2`, `D3`) as an operational proxy for failure onset (not verified causal root-cause analysis).

---

## Repository Structure

```text
orvix-aiops-dashboard/
├── app.py                              # Streamlit AIOps dashboard (`streamlit run app.py`)
├── train_models.py                     # Reproducible training & validation calibration script
├── evaluate_models.py                  # Test-split verification & report viewer
├── requirements.txt                    # Cross-platform Python dependencies
├── Dockerfile                          # CPU-optimized container image
├── .dockerignore
├── .gitignore
├── .env.example                        # Optional runtime environment overrides
├── .streamlit/config.toml              # Upload size & browser settings
├── orvix/                              # Core inference, preprocessing, models & benchmarks
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py                # Self-contained BGL parser, masking, delta_t, windowing
│   ├── models.py                       # ModelCL3TwoHead & D0-D3 decoders
│   ├── inference.py                    # Two-tier pipeline & cached MiniLM encoder
│   └── benchmarks.py                   # Reported benchmark tables & curve loaders
├── checkpoints/                        # Ready-to-run model checkpoints (~17.9 MB total)
│   ├── tier1_tfidf_lr.joblib           # Tier-1 Word TF-IDF + LogisticRegression
│   ├── tier2_model_c_l3_seed42.pt      # Tier-2 Model C (L3, 4.43M params, Seed 42)
│   ├── calibration_config.json         # Validation-calibrated thresholds
│   └── verified_evaluation_report.json # Verified BGL test-split evaluation metrics
├── data/
│   ├── sample_dataset/
│   │   ├── bgl_demo_short.log          # Short 500-line BGL live demo (5 windows: Normal + Cascades)
│   │   ├── bgl_test_sample.log         # 1,200-line post-gap BGL test sample (12 windows)
│   │   └── BGL_top_2k.log              # 2,000-line normal BGL stream baseline (20 windows)
│   ├── manifest.parquet                # Window timeline & category metadata (2.0 MB)
│   ├── categories.csv                  # BGL alert categories
│   ├── meta.json                       # Corpus split summary
│   ├── *_test_scores.npz               # Saved benchmark PR/ROC test curves
│   └── revision_experiments/definitive_summary.json
├── docs/
│   └── ORVIX_ICMCSI_PAPER.pdf          # Camera-ready research paper PDF (765 KB)
└── tests/
    ├── test_orvix_pipeline.py          # Parser, masking, decoder, & pipeline tests
    └── test_streamlit_app.py           # Streamlit UI smoke tests across all 4 pages
```

---

## Live Demo Dataset (`bgl_demo_short.log`)

For fast live demonstrations, use **`data/sample_dataset/bgl_demo_short.log`** (500 consecutive post-gap BGL test lines = **5 complete 100-line windows**, ~82 KB):

| Window # | BGL Test Index | Ground-Truth State | Alert Category | First Alert Position (`k*`) |
| :---: | :---: | :--- | :--- | :---: |
| `0` | `42730` | Normal | — | — |
| `1` | `42731` | Anomalous (14 alerts) | `APPSEV` | Line `37` |
| `2` | `42732` | Anomalous (1 alert) | `KERNDTLB` | Line `8` |
| `3` | `42733` | Anomalous (2 alerts) | `KERNMC;KERNRTSP` | Line `19` |
| `4` | `42734` | Anomalous (3 alerts) | `APPSEV;KERNRTSP` *(Paper Case Study)* | Line `56` |

You can either select **Quick Live Demo (`bgl_demo_short.log`)** directly inside the **Live Detection** tab or click **Download `bgl_demo_short.log`** in the UI and upload it via the file uploader.

---

## Step-by-Step Setup & Execution (Any OS)

### Prerequisites
- **Python 3.10 – 3.12** (`python --version`)
- **RAM**: At least 2 GB free (CPU execution supported out-of-the-box; GPU optional)
- **Internet on first run**: Required once to download `sentence-transformers/all-MiniLM-L6-v2` (~90 MB from Hugging Face) unless already cached locally.

### Option A — Windows (PowerShell)

```powershell
git clone https://github.com/amit7451/orvix-aiops-dashboard.git
cd orvix-aiops-dashboard

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# Optional: verify tests
pytest -v

# Launch dashboard
streamlit run app.py
```

### Option B — macOS / Linux (Bash / Zsh)

```bash
git clone https://github.com/amit7451/orvix-aiops-dashboard.git
cd orvix-aiops-dashboard

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Optional: verify tests
pytest -v

# Launch dashboard
streamlit run app.py
```

*(Tip for CPU-only Linux machines: install CPU PyTorch first via `pip install torch --index-url https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt` to avoid downloading large CUDA libraries.)*

Open **`http://localhost:8501`** in your browser.

---

### Option C — Docker (Any OS with Docker)

```bash
git clone https://github.com/amit7451/orvix-aiops-dashboard.git
cd orvix-aiops-dashboard

docker build -t orvix-app .
docker run -d -p 8501:8501 --name orvix orvix-app
```

Visit **`http://localhost:8501`**. The `Dockerfile` installs CPU-only PyTorch and pre-caches `all-MiniLM-L6-v2` at build time for instant offline startup.

---

### Option D — Cloud Deployment

- **Streamlit Community Cloud**: Connect `amit7451/orvix-aiops-dashboard`, set main file path to `app.py`, and deploy directly.
- **Google Cloud Run / Render / Railway / Hugging Face Spaces (Docker)**: Point the service to the `Dockerfile`, allocate **`2 GB RAM`** (`2 vCPU`), expose port **`8501`**, and set `ORVIX_DEVICE=cpu`.

---

## Optional: Retraining & Verification

Pre-trained checkpoints are already shipped in `checkpoints/`, so training is **not required** to run the dashboard.

If you download the full IBM BGL dataset artifacts (`manifest.parquet`, `events.npz`, `minilm_embeddings_cache.pt`) into `data/`:

```bash
# Retrain Tier 1 & recalibrate thresholds (~10s CPU)
python train_models.py

# Force full retraining of Tier 2 Model C (L3) from scratch
python train_models.py --train-tier2 --seed 42 --epochs 10

# Evaluate checkpoints on the chronological test split (9,338 windows)
python evaluate_models.py
```

---

## Reported Research Benchmarks (`ORVIX_ICMCSI_PAPER.pdf`)

Chronological post-gap IBM BGL test split (`9,338` windows, `805` anomalous, `61.41` days):

| Metric | Reported Result |
| :--- | :--- |
| **Tier-1 AUPRC** | `0.9133` |
| **Tier-1 AUROC** | `0.9621` |
| **Tier-1 False Alarms/Day** | `0.11` |
| **Model C AUPRC** | `0.9335 ± 0.0191` *(Definitive 5-seed dual-head: `0.9305 ± 0.0170`; Seed 42: `0.9474`)* |
| **Model C D1 First-Alert HR@1** | `94.76% ± 1.64%` |
| **End-to-End D1 HR@1 (98%-Val-Recall Gate)** | `93.62% ± 1.58%` *(T2-verified FA/day: `0.20`)* |
