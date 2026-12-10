"""
Reproducible Training & Calibration Script for ORVIX Two-Tier Pipeline.

Trains Tier 1 (Word TF-IDF + Logistic Regression, CPU) on the chronological
train split (34,184 windows), calibrates thresholds on the validation split
(3,432 windows), and exports/trains Tier 2 (ModelCL3TwoHead with L3 joint
supervision: L3 = L_det + 1.0 * L_line_bce + 2.0 * L_onset_ce).

Usage:
    python train_models.py                  # Train Tier 1 + calibrate + verify/export Tier 2
    python train_models.py --train-tier2    # Force full retraining of Tier 2 Model C (L3)
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from orvix.config import (
    CALIBRATION_CONFIG_PATH,
    CHECKPOINTS_DIR,
    DATA_DIR,
    D_MODEL,
    DIM_FEEDFORWARD,
    DROPOUT,
    EMBED_DIM,
    LAMBDA_LINE_BCE,
    LAMBDA_ONSET_CE,
    LEGACY_FALLBACK_TIER2_PATH,
    NHEAD,
    NUM_LAYERS,
    TIER1_C,
    TIER1_CHECKPOINT_PATH,
    TIER1_MAX_FEATURES,
    TIER1_NGRAM_RANGE,
    TIER2_CHECKPOINT_PATH,
    WINDOW_SIZE,
)
from orvix.models import ModelCL3TwoHead, decode_d0_honest, decode_d1_onset, decode_d3_penalized


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_val_threshold_f1(y_val: np.ndarray, val_scores: np.ndarray) -> float:
    prec, rec, thresholds = precision_recall_curve(y_val, val_scores)
    f1 = 2.0 * (prec * rec) / (prec + rec + 1e-12)
    best_idx = int(np.nanargmax(f1))
    return float(thresholds[min(best_idx, len(thresholds) - 1)])


def select_val_threshold_recall(y_val: np.ndarray, val_scores: np.ndarray, target_recall: float) -> float:
    pos_scores = np.sort(val_scores[y_val == 1])
    n_pos = len(pos_scores)
    max_fn = int(np.floor((1.0 - target_recall) * n_pos))
    return float(pos_scores[max_fn])


def load_benchmark_splits() -> Dict[str, Any]:
    """Loads chronological train/val/test partitions from `data/` without lookahead leakage."""
    manifest_path = DATA_DIR / "manifest.parquet"
    events_path = DATA_DIR / "events.npz"
    cache_path = DATA_DIR / "minilm_embeddings_cache.pt"
    for req_path in (manifest_path, events_path, cache_path):
        if not req_path.exists():
            raise FileNotFoundError(
                f"Required training dataset artifact not found: {req_path}. "
                "The slim deployment repository ships pre-trained checkpoints in `checkpoints/` so you can "
                "run `streamlit run app.py` directly. To retrain from scratch, download the IBM BGL "
                "dataset (events.npz & minilm_embeddings_cache.pt or raw BGL.log) into `data/`."
            )

    manifest = pd.read_parquet(manifest_path)
    events = np.load(events_path)
    minilm_cache = torch.load(cache_path, map_location="cpu")

    splits: Dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        sp_df = manifest[manifest["split"] == split_name]
        sp_idx = sp_df["win_idx"].values
        splits[split_name] = {
            "win_idx": sp_idx,
            "msg_id": events["msg_id"][sp_idx],
            "delta_t": events["delta_t"][sp_idx],
            "event_label": events["event_label"][sp_idx],
            "y": sp_df["label"].values.astype(np.int64),
            "first_pos": sp_df["first_alert_pos"].values.astype(np.int64),
        }

    return {
        "splits": splits,
        "id_to_msg": minilm_cache["id_to_msg"],
        "embeddings": minilm_cache["embeddings"],
    }


def train_tier1(splits: Dict[str, Any], id_to_msg: list, out_path: Path) -> Dict[str, float]:
    """Trains Tier-1 Word TF-IDF (10k, (1,2)) + LogisticRegression (C=1.0) on train split."""
    print("\n[Tier 1] Constructing window documents from masked log payloads...")
    tr_docs = [" ".join(id_to_msg[m] for m in row) for row in splits["train"]["msg_id"]]
    va_docs = [" ".join(id_to_msg[m] for m in row) for row in splits["val"]["msg_id"]]

    t0 = time.perf_counter()
    vectorizer = TfidfVectorizer(
        max_features=TIER1_MAX_FEATURES,
        ngram_range=TIER1_NGRAM_RANGE,
        sublinear_tf=True,
    )
    X_tr = vectorizer.fit_transform(tr_docs)
    clf = LogisticRegression(
        C=TIER1_C,
        random_state=42,
        max_iter=1000,
        solver="lbfgs",
    )
    clf.fit(X_tr, splits["train"]["y"])
    train_sec = time.perf_counter() - t0

    X_va = vectorizer.transform(va_docs)
    val_scores = clf.predict_proba(X_va)[:, 1]
    y_val = splits["val"]["y"]

    tau_max_f1 = select_val_threshold_f1(y_val, val_scores)
    tau_95 = select_val_threshold_recall(y_val, val_scores, 0.95)
    tau_98 = select_val_threshold_recall(y_val, val_scores, 0.98)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classifier": clf,
            "config": {
                "max_features": TIER1_MAX_FEATURES,
                "ngram_range": TIER1_NGRAM_RANGE,
                "sublinear_tf": True,
                "C": TIER1_C,
                "solver": "lbfgs",
                "train_windows": len(tr_docs),
            },
        },
        out_path,
        compress=3,
    )
    print(
        f"[Tier 1] Trained in {train_sec:.2f}s | Val AUPRC={average_precision_score(y_val, val_scores):.4f} | "
        f"tau_F1={tau_max_f1:.4f}, tau_95={tau_95:.4f}, tau_98={tau_98:.4f}"
    )
    print(f"[Tier 1] Saved checkpoint -> {out_path}")
    return {
        "tier1_max_f1": float(tau_max_f1),
        "tier1_95_val_recall": float(tau_95),
        "tier1_98_val_recall": float(tau_98),
    }


def eval_tier2_split(
    model: ModelCL3TwoHead,
    split_data: Dict[str, Any],
    embeddings: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    embs_dev = embeddings.to(device)
    mids_t = torch.from_numpy(split_data["msg_id"]).long().to(device)
    dts_t = torch.from_numpy(split_data["delta_t"]).float().to(device)

    det_probs, loc_logits, loc_probs = [], [], []
    with torch.no_grad():
        for i in range(0, len(mids_t), batch_size):
            b_emb = embs_dev[mids_t[i : i + batch_size]]
            b_dt = dts_t[i : i + batch_size]
            dl, ll = model(b_emb, b_dt)
            det_probs.append(torch.sigmoid(dl.float()).cpu().numpy())
            loc_logits.append(ll.float().cpu().numpy())
            loc_probs.append(torch.sigmoid(ll.float()).cpu().numpy())
    return np.concatenate(det_probs), np.concatenate(loc_logits), np.concatenate(loc_probs)


def train_tier2_model_c(
    splits: Dict[str, Any],
    embeddings: torch.Tensor,
    out_path: Path,
    seed: int = 42,
    epochs: int = 10,
    patience: int = 3,
    batch_size: int = 64,
    lr: float = 1e-4,
) -> ModelCL3TwoHead:
    """Trains ModelCL3TwoHead end-to-end with L3 = L_det + 1.0 * L_line_bce + 2.0 * L_onset_ce."""
    set_seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n[Tier 2] Training ModelCL3TwoHead (L3 Joint Loss) on device={device} (seed={seed})...")

    tr_d, va_d = splits["train"], splits["val"]
    embs_dev = embeddings.to(device)
    tr_mids = torch.from_numpy(tr_d["msg_id"]).long().to(device)
    tr_dts = torch.from_numpy(tr_d["delta_t"]).float().to(device)
    tr_yw = torch.from_numpy(tr_d["y"]).long().to(device)
    tr_yev = torch.from_numpy(tr_d["event_label"]).float().to(device)
    n_train = len(tr_d["y"])

    model = ModelCL3TwoHead(
        embed_dim=EMBED_DIM,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        window_size=WINDOW_SIZE,
        dropout=DROPOUT,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    val_anom_mask = va_d["y"] == 1
    val_first_pos = va_d["first_pos"][val_anom_mask]

    best_score = -1.0
    best_state = None
    no_improve = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train - batch_size + 1, batch_size):
            idx = perm[i : i + batch_size]
            b_emb = embs_dev[tr_mids[idx]]
            b_dt = tr_dts[idx]
            b_yw = tr_yw[idx]
            b_yev = tr_yev[idx]

            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", enabled=(device.type == "cuda")):
                det_logit, loc_logits = model(b_emb, b_dt)
                l_det = F.binary_cross_entropy_with_logits(det_logit, b_yw.float())
                pos_idx = (b_yw == 1).nonzero(as_tuple=True)[0]
                if len(pos_idx) > 0:
                    pos_loc = loc_logits[pos_idx]
                    pos_ev = b_yev[pos_idx]
                    pos_first = torch.argmax(pos_ev, dim=-1)
                    l_line = F.binary_cross_entropy_with_logits(pos_loc, pos_ev)
                    l_onset = F.cross_entropy(pos_loc, pos_first)
                    loss = l_det + LAMBDA_LINE_BCE * l_line + LAMBDA_ONSET_CE * l_onset
                else:
                    loss = l_det

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

        v_det, v_loc_l, _ = eval_tier2_split(model, va_d, embeddings, device)
        v_auprc = float(average_precision_score(va_d["y"], v_det))
        v_d0 = float(np.mean(decode_d0_honest(v_loc_l[val_anom_mask], seed=seed) == val_first_pos))
        comp = 0.5 * v_auprc + 0.5 * v_d0
        print(f"   Epoch {ep:02d}/{epochs:02d} ({time.perf_counter() - ep_t0:.1f}s) | val_AUPRC={v_auprc:.4f} | val_D0_HR@1={v_d0:.4f} | score={comp:.4f}")

        if comp > best_score:
            best_score = comp
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"   Early stopping at epoch {ep}.")
                break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_path)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"[Tier 2] Saved Model C checkpoint -> {out_path}")
    return model


def calibrate_tier2(
    model: ModelCL3TwoHead,
    val_data: Dict[str, Any],
    embeddings: torch.Tensor,
    seed: int = 42,
) -> Dict[str, float]:
    """Calibrates Tier-2 detection threshold tau_det and onset thresholds D1 / D3 on val split."""
    device = next(model.parameters()).device
    v_det, v_loc_l, v_loc_p = eval_tier2_split(model, val_data, embeddings, device)
    tau_det = select_val_threshold_f1(val_data["y"], v_det)

    val_anom_mask = val_data["y"] == 1
    val_first_pos = val_data["first_pos"][val_anom_mask]
    va_loc_p_anom = v_loc_p[val_anom_mask]
    va_loc_l_anom = v_loc_l[val_anom_mask]

    cand_ths = np.unique(
        np.concatenate(
            [
                np.percentile(va_loc_p_anom, [10, 25, 50, 75, 90, 95, 99]),
                np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99]),
            ]
        )
    )
    best_d1_th = 0.3
    best_val_hr1 = -1.0
    for th in cand_ths:
        preds = decode_d1_onset(va_loc_p_anom, float(th), va_loc_l_anom, seed=seed)
        hr = float(np.mean(preds == val_first_pos))
        if hr > best_val_hr1:
            best_val_hr1 = hr
            best_d1_th = float(th)

    best_lam = 0.05
    best_val_d3 = -1.0
    for lam in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
        preds_d3 = decode_d3_penalized(va_loc_p_anom, lam, seed=seed)
        hr3 = float(np.mean(preds_d3 == val_first_pos))
        if hr3 > best_val_d3:
            best_val_d3 = hr3
            best_lam = float(lam)

    print(
        f"[Tier 2] Calibrated on val: tau_det={tau_det:.6f} | d1_tau={best_d1_th:.4f} (val_HR@1={best_val_hr1*100:.2f}%) | d3_lambda={best_lam}"
    )
    return {
        "tier2_det_tau": float(tau_det),
        "tier2_d1_tau": float(best_d1_th),
        "tier2_d3_lambda": float(best_lam),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and calibrate ORVIX Tier-1 and Tier-2 checkpoints.")
    parser.add_argument(
        "--train-tier2",
        action="store_true",
        help="Force full retraining of Tier-2 Model C even if an existing research checkpoint is available.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Model C training/calibration.")
    parser.add_argument("--epochs", type=int, default=10, help="Max epochs if training Tier-2 Model C.")
    args = parser.parse_args()

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        bundle = load_benchmark_splits()
    except FileNotFoundError as exc:
        print(f"\n[Info] {exc}")
        if TIER1_CHECKPOINT_PATH.exists() and TIER2_CHECKPOINT_PATH.exists():
            print("[Info] Pre-trained checkpoints are already present in `checkpoints/`. Ready to run `streamlit run app.py`.")
        return
    splits = bundle["splits"]
    id_to_msg = bundle["id_to_msg"]
    embeddings = bundle["embeddings"]

    t1_cal = train_tier1(splits, id_to_msg, TIER1_CHECKPOINT_PATH)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.train_tier2 or (not TIER2_CHECKPOINT_PATH.exists() and not LEGACY_FALLBACK_TIER2_PATH.exists()):
        model = train_tier2_model_c(
            splits=splits,
            embeddings=embeddings,
            out_path=TIER2_CHECKPOINT_PATH,
            seed=args.seed,
            epochs=args.epochs,
        )
        tier2_source = "trained_fresh"
    else:
        src_ckpt = TIER2_CHECKPOINT_PATH if TIER2_CHECKPOINT_PATH.exists() else LEGACY_FALLBACK_TIER2_PATH
        if src_ckpt != TIER2_CHECKPOINT_PATH:
            shutil.copy2(src_ckpt, TIER2_CHECKPOINT_PATH)
        model = ModelCL3TwoHead().to(device)
        model.load_state_dict(torch.load(TIER2_CHECKPOINT_PATH, map_location=device), strict=True)
        tier2_source = f"reused_verified_checkpoint ({src_ckpt.name})"
        print(f"\n[Tier 2] Reused verified Model C (L3) checkpoint -> {TIER2_CHECKPOINT_PATH}")

    t2_cal = calibrate_tier2(model, splits["val"], embeddings, seed=args.seed)

    calibration_payload = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "tier2_source": tier2_source,
        "splits": {
            "train_windows": int(len(splits["train"]["y"])),
            "val_windows": int(len(splits["val"]["y"])),
            "test_windows": int(len(splits["test"]["y"])),
        },
        "thresholds": {**t1_cal, **t2_cal},
    }
    with open(CALIBRATION_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(calibration_payload, f, indent=2)
    print(f"\n[Done] Saved calibration config -> {CALIBRATION_CONFIG_PATH}")


if __name__ == "__main__":
    main()
