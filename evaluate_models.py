"""
Reproducible Evaluation Script for ORVIX Tier-1, Tier-2 (Model C L3), and End-to-End Two-Tier Cascade.

Evaluates strictly on the chronological test split (9,338 windows, 805 anomalous windows, 61.41 days)
using saved checkpoints from `checkpoints/` and prints verified metrics alongside saved output JSON.
"""

import json
import time
from typing import Any, Dict

import joblib
import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from orvix.config import (
    CALIBRATION_CONFIG_PATH,
    CHECKPOINTS_DIR,
    LEGACY_FALLBACK_TIER2_PATH,
    TEST_SPAN_DAYS,
    TIER1_CHECKPOINT_PATH,
    TIER2_CHECKPOINT_PATH,
)
from orvix.models import (
    ModelCL3TwoHead,
    decode_d0_honest,
    decode_d1_onset,
    decode_d2_jump,
    decode_d3_penalized,
)
from train_models import eval_tier2_split, load_benchmark_splits


def main() -> None:
    if not TIER1_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Tier-1 checkpoint missing at {TIER1_CHECKPOINT_PATH}. Run `python train_models.py` first."
        )

    tier2_ckpt = TIER2_CHECKPOINT_PATH if TIER2_CHECKPOINT_PATH.exists() else LEGACY_FALLBACK_TIER2_PATH
    if not tier2_ckpt.exists():
        raise FileNotFoundError(
            f"Tier-2 checkpoint missing at {tier2_ckpt}. Run `python train_models.py --train-tier2`."
        )

    if not CALIBRATION_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Calibration config missing at {CALIBRATION_CONFIG_PATH}. Run `python train_models.py` first."
        )

    with open(CALIBRATION_CONFIG_PATH, "r", encoding="utf-8") as f:
        cal = json.load(f)
    thresholds = cal["thresholds"]

    try:
        bundle = load_benchmark_splits()
    except FileNotFoundError as exc:
        print(f"\n[Info] {exc}")
        report_path = CHECKPOINTS_DIR / "verified_evaluation_report.json"
        if report_path.exists():
            print(f"[Info] Displaying previously verified report from {report_path}:")
            with open(report_path, "r", encoding="utf-8") as f:
                print(f.read())
        return
    splits = bundle["splits"]
    id_to_msg = bundle["id_to_msg"]
    embeddings = bundle["embeddings"]

    te = splits["test"]
    y_test = te["y"]
    train_msg_set = set(splits["train"]["msg_id"].ravel())
    is_unseen = np.array([any(m not in train_msg_set for m in row) for row in te["msg_id"]])

    # 1. Tier-1 CPU evaluation
    t1_bundle = joblib.load(TIER1_CHECKPOINT_PATH)
    vec = t1_bundle["vectorizer"]
    clf = t1_bundle["classifier"]
    te_docs = [" ".join(id_to_msg[m] for m in row) for row in te["msg_id"]]

    t0 = time.perf_counter()
    X_te = vec.transform(te_docs)
    t1_scores = clf.predict_proba(X_te)[:, 1]
    t1_ms_per_win = (time.perf_counter() - t0) * 1000.0 / len(te_docs)

    tau_f1 = thresholds["tier1_max_f1"]
    t1_pred = (t1_scores >= tau_f1).astype(int)
    _, fp_t1, _, _ = confusion_matrix(y_test, t1_pred, labels=[0, 1]).ravel()

    t1_metrics = {
        "auprc": round(float(average_precision_score(y_test, t1_scores)), 4),
        "auroc": round(float(roc_auc_score(y_test, t1_scores)), 4),
        "f1_at_max_f1": round(float(f1_score(y_test, t1_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_test, t1_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, t1_pred, zero_division=0)), 4),
        "fa_per_day": round(float(fp_t1 / TEST_SPAN_DAYS), 2),
        "unseen_auprc": round(float(average_precision_score(y_test[is_unseen], t1_scores[is_unseen])), 4),
        "cpu_ms_per_win": round(t1_ms_per_win, 4),
    }

    # 2. Tier-2 Model C evaluation
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = ModelCL3TwoHead().to(device)
    model.load_state_dict(torch.load(tier2_ckpt, map_location=device), strict=True)

    t_det, t_loc_l, t_loc_p = eval_tier2_split(model, te, embeddings, device)
    tau2 = thresholds["tier2_det_tau"]
    t2_pred = (t_det >= tau2).astype(int)
    _, fp_t2, _, _ = confusion_matrix(y_test, t2_pred, labels=[0, 1]).ravel()

    anom_mask = y_test == 1
    first_pos = te["first_pos"][anom_mask]
    ev_anom = te["event_label"][anom_mask]
    loc_l_anom = t_loc_l[anom_mask]
    loc_p_anom = t_loc_p[anom_mask]

    d0_preds = decode_d0_honest(loc_l_anom, seed=42)
    d1_preds = decode_d1_onset(loc_p_anom, thresholds["tier2_d1_tau"], loc_l_anom, seed=42)
    d2_preds = decode_d2_jump(loc_p_anom)
    d3_preds = decode_d3_penalized(loc_p_anom, thresholds.get("tier2_d3_lambda", 0.05), seed=42)

    t2_metrics = {
        "checkpoint": tier2_ckpt.name,
        "auprc": round(float(average_precision_score(y_test, t_det)), 4),
        "auroc": round(float(roc_auc_score(y_test, t_det)), 4),
        "f1": round(float(f1_score(y_test, t2_pred, zero_division=0)), 4),
        "fa_per_day": round(float(fp_t2 / TEST_SPAN_DAYS), 2),
        "unseen_auprc": round(float(average_precision_score(y_test[is_unseen], t_det[is_unseen])), 4),
        "d0_first_alert_hr1_pct": round(float(np.mean(d0_preds == first_pos) * 100.0), 2),
        "d1_first_alert_hr1_pct": round(float(np.mean(d1_preds == first_pos) * 100.0), 2),
        "d2_first_alert_hr1_pct": round(float(np.mean(d2_preds == first_pos) * 100.0), 2),
        "d3_first_alert_hr1_pct": round(float(np.mean(d3_preds == first_pos) * 100.0), 2),
        "d1_any_alert_hr1_pct": round(float(np.mean([ev_anom[i, d1_preds[i]] == 1 for i in range(len(d1_preds))]) * 100.0), 2),
    }

    # 3. End-to-End Two-Tier Cascade across operating points
    cascade_results: Dict[str, Any] = {}
    for op_key, label in [
        ("tier1_max_f1", "Max-F1"),
        ("tier1_95_val_recall", "95%-Val-Recall"),
        ("tier1_98_val_recall", "98%-Val-Recall"),
    ]:
        tau1 = thresholds[op_key]
        flagged = t1_scores >= tau1
        t2_verified = flagged & (t_det >= tau2)
        _, fp_e2e, _, _ = confusion_matrix(y_test, t2_verified.astype(int), labels=[0, 1]).ravel()
        flagged_anom = flagged[anom_mask]

        cascade_results[label] = {
            "tau1": tau1,
            "pass_through_pct": round(float(np.mean(flagged) * 100.0), 2),
            "tier1_recall_pct": round(float(recall_score(y_test, flagged.astype(int), zero_division=0) * 100.0), 2),
            "t2_verified_f1": round(float(f1_score(y_test, t2_verified.astype(int), zero_division=0)), 4),
            "t2_verified_fa_per_day": round(float(fp_e2e / TEST_SPAN_DAYS), 2),
            "e2e_d1_first_alert_hr1_pct": round(float(np.mean((d1_preds == first_pos) & flagged_anom) * 100.0), 2),
            "e2e_d0_first_alert_hr1_pct": round(float(np.mean((d0_preds == first_pos) & flagged_anom) * 100.0), 2),
        }

    report = {
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_windows": int(len(y_test)),
        "test_anomalous_windows": int(np.sum(anom_mask)),
        "test_span_days": TEST_SPAN_DAYS,
        "tier1_test_metrics": t1_metrics,
        "tier2_seed42_test_metrics": t2_metrics,
        "two_tier_cascade": cascade_results,
    }

    report_path = CHECKPOINTS_DIR / "verified_evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=" * 78)
    print("  ORVIX VERIFIED CHECKPOINT EVALUATION (CHRONOLOGICAL TEST SPLIT)")
    print("=" * 78)
    print("Tier-1 (Word TF-IDF + LR):", json.dumps(t1_metrics, indent=2))
    print("Tier-2 (Model C L3, Seed 42):", json.dumps(t2_metrics, indent=2))
    print("End-to-End Two-Tier Cascade:", json.dumps(cascade_results, indent=2))
    print(f"\nSaved verified evaluation report -> {report_path}")


if __name__ == "__main__":
    main()
