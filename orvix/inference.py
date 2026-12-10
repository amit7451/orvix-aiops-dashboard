"""
Two-Tier ORVIX Inference Pipeline:
  Tier 1 (CPU): Word-level TF-IDF (n-grams 1-2, V=10,000) + Logistic Regression (C=1.0)
  Tier 2: Frozen all-MiniLM-L6-v2 (unnormalized mean pooling, max_length=128)
          + log1p(delta_t) -> ModelCL3TwoHead -> window detection + onset localization.
"""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .config import (
    CALIBRATION_CONFIG_PATH,
    DEFAULT_THRESHOLDS,
    EMBEDDING_MODEL_ID,
    LEGACY_FALLBACK_TIER2_PATH,
    MAX_SEQ_LENGTH,
    TIER1_CHECKPOINT_PATH,
    TIER2_CHECKPOINT_PATH,
)
from .models import ModelCL3TwoHead, decode_onset_positions
from .preprocessing import LogWindow


@dataclass
class ORVIXCheckpointStatus:
    """Tracks readiness of locally stored checkpoints and encoder."""

    tier1_ready: bool
    tier2_ready: bool
    encoder_ready: bool
    calibration_loaded: bool
    tier1_path: str
    tier2_path: str
    device: str
    errors: List[str] = field(default_factory=list)

    @property
    def all_ready(self) -> bool:
        return self.tier1_ready and self.tier2_ready and self.encoder_ready

    @property
    def partial_tier1_only(self) -> bool:
        return self.tier1_ready and not (self.tier2_ready and self.encoder_ready)


@dataclass
class WindowInferenceResult:
    """Per-window prediction output from the two-tier ORVIX pipeline."""

    window_index: int
    line_start: int
    line_end: int
    epoch_start: int
    epoch_end: int
    tier1_prob: float
    tier1_flagged: bool
    tier2_ran: bool
    tier2_det_prob: Optional[float]
    tier2_verified_anomaly: Optional[bool]
    status_label: str
    predicted_onset_pos: Optional[int]
    predicted_onset_line_number: Optional[int]
    predicted_onset_message: Optional[str]
    line_probs: Optional[np.ndarray]
    line_logits: Optional[np.ndarray]
    decoder_used: Optional[str]


@dataclass
class PipelineInferenceResult:
    """Complete pipeline output for an analyzed log stream."""

    windows: List[LogWindow]
    results: List[WindowInferenceResult]
    tier1_threshold: float
    tier2_det_threshold: float
    d1_onset_threshold: float
    decoder_name: str
    tier1_ms: float
    tier2_ms: float
    total_ms: float
    total_windows: int
    tier1_flagged_count: int
    tier2_analyzed_count: int
    tier2_verified_anomalies: int
    normal_count: int
    tier2_executed: bool
    warnings: List[str] = field(default_factory=list)


def load_calibration_config(path: Path = CALIBRATION_CONFIG_PATH) -> Tuple[Dict[str, float], bool]:
    """Loads saved validation-calibrated thresholds if present."""
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        thresholds = dict(DEFAULT_THRESHOLDS)
        thresholds.update(payload.get("thresholds", {}))
        return thresholds, True
    return dict(DEFAULT_THRESHOLDS), False


def resolve_device(requested_device: Optional[str] = None) -> torch.device:
    """Selects compute device cleanly, favoring CPU by default in cloud-constrained deployments."""
    env_dev = requested_device or os.environ.get("ORVIX_DEVICE", "auto")
    if env_dev == "cpu":
        return torch.device("cpu")
    if env_dev == "cuda" and torch.cuda.is_available():
        return torch.device("cuda:0")
    if env_dev == "auto" and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


class FrozenMiniLMEncoder:
    """
    Frozen all-MiniLM-L6-v2 sentence encoder matching Section III-F of the ORVIX paper:
    unnormalized mean pooling over attention-masked token states with max_length=128.
    """

    def __init__(self, model_id: str = EMBEDDING_MODEL_ID, device: Optional[torch.device] = None):
        self.model_id = model_id
        self.device = device or torch.device("cpu")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            self.model = AutoModel.from_pretrained(model_id, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModel.from_pretrained(model_id)
        self.model = self.model.to(self.device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def encode_windows(self, windows: List[LogWindow], batch_size: int = 128) -> torch.Tensor:
        """
        Encodes all masked log lines across `windows` into shape (N, W, 384),
        deduplicating identical masked messages for fast CPU inference.
        """
        unique_msgs: Dict[str, int] = {}
        msg_indices: List[List[int]] = []
        for win in windows:
            row_idx: List[int] = []
            for msg in win.masked_messages:
                if msg not in unique_msgs:
                    unique_msgs[msg] = len(unique_msgs)
                row_idx.append(unique_msgs[msg])
            msg_indices.append(row_idx)

        ordered_texts = [None] * len(unique_msgs)
        for text, idx in unique_msgs.items():
            ordered_texts[idx] = text

        emb_chunks: List[torch.Tensor] = []
        with torch.no_grad():
            for i in range(0, len(ordered_texts), batch_size):
                batch_texts = ordered_texts[i : i + batch_size]
                enc = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=MAX_SEQ_LENGTH,
                    return_tensors="pt",
                ).to(self.device)
                out = self.model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                emb_chunks.append(pooled.float().cpu())

        vocab_embs = torch.cat(emb_chunks, dim=0)
        idx_tensor = torch.tensor(msg_indices, dtype=torch.long)
        return vocab_embs[idx_tensor]


class ORVIXPipeline:
    """Two-tier ORVIX screening and failure-onset localization engine."""

    def __init__(
        self,
        tier1_path: Path = TIER1_CHECKPOINT_PATH,
        tier2_path: Optional[Path] = None,
        calibration_path: Path = CALIBRATION_CONFIG_PATH,
        device: Optional[str] = None,
        load_tier2_encoder: bool = True,
    ):
        self.torch_device = resolve_device(device)
        self.tier1_path = Path(tier1_path)
        if tier2_path is not None:
            self.tier2_path = Path(tier2_path)
        elif TIER2_CHECKPOINT_PATH.exists():
            self.tier2_path = TIER2_CHECKPOINT_PATH
        else:
            self.tier2_path = LEGACY_FALLBACK_TIER2_PATH

        self.calibration, cal_loaded = load_calibration_config(calibration_path)
        errors: List[str] = []

        self.tier1_vectorizer = None
        self.tier1_classifier = None
        tier1_ready = False
        if self.tier1_path.exists():
            try:
                bundle = joblib.load(self.tier1_path)
                self.tier1_vectorizer = bundle["vectorizer"]
                self.tier1_classifier = bundle["classifier"]
                tier1_ready = True
            except Exception as exc:
                errors.append(f"Failed to load Tier-1 checkpoint ({self.tier1_path}): {exc}")
        else:
            errors.append(
                f"Tier-1 checkpoint missing at {self.tier1_path}. Run `python train_models.py` to generate it."
            )

        self.tier2_model: Optional[ModelCL3TwoHead] = None
        tier2_ready = False
        if self.tier2_path.exists():
            try:
                model = ModelCL3TwoHead()
                state_dict = torch.load(self.tier2_path, map_location=self.torch_device, weights_only=True)
                model.load_state_dict(state_dict, strict=True)
                model.to(self.torch_device).eval()
                self.tier2_model = model
                tier2_ready = True
            except Exception as exc:
                errors.append(f"Failed to load Tier-2 Model C checkpoint ({self.tier2_path}): {exc}")
        else:
            errors.append(
                f"Tier-2 Model C checkpoint missing at {self.tier2_path}. Run `python train_models.py --train-tier2`."
            )

        self.encoder: Optional[FrozenMiniLMEncoder] = None
        encoder_ready = False
        if load_tier2_encoder and tier2_ready:
            try:
                self.encoder = FrozenMiniLMEncoder(device=self.torch_device)
                encoder_ready = True
            except Exception as exc:
                errors.append(f"Failed to load frozen MiniLM encoder ({EMBEDDING_MODEL_ID}): {exc}")

        self.status = ORVIXCheckpointStatus(
            tier1_ready=tier1_ready,
            tier2_ready=tier2_ready,
            encoder_ready=encoder_ready,
            calibration_loaded=cal_loaded,
            tier1_path=str(self.tier1_path),
            tier2_path=str(self.tier2_path),
            device=str(self.torch_device),
            errors=errors,
        )

    def run_pipeline(
        self,
        windows: List[LogWindow],
        tier1_threshold: Optional[float] = None,
        tier2_det_threshold: Optional[float] = None,
        d1_onset_threshold: Optional[float] = None,
        decoder_name: str = "D1",
        promote_all_to_tier2: bool = False,
    ) -> PipelineInferenceResult:
        """Executes genuine Tier-1 screening and Tier-2 Model C localization on 100-line windows."""
        if not self.status.tier1_ready:
            raise RuntimeError(
                "Tier-1 model checkpoint is not available. Train models using `python train_models.py`."
            )

        t1_tau = float(
            tier1_threshold
            if tier1_threshold is not None
            else self.calibration["tier1_98_val_recall"]
        )
        t2_tau = float(
            tier2_det_threshold
            if tier2_det_threshold is not None
            else self.calibration["tier2_det_tau"]
        )
        d1_tau = float(
            d1_onset_threshold
            if d1_onset_threshold is not None
            else self.calibration["tier2_d1_tau"]
        )
        d3_gamma = float(self.calibration.get("tier2_d3_lambda", 0.05))

        if not windows:
            return PipelineInferenceResult(
                windows=[],
                results=[],
                tier1_threshold=t1_tau,
                tier2_det_threshold=t2_tau,
                d1_onset_threshold=d1_tau,
                decoder_name=decoder_name,
                tier1_ms=0.0,
                tier2_ms=0.0,
                total_ms=0.0,
                total_windows=0,
                tier1_flagged_count=0,
                tier2_analyzed_count=0,
                tier2_verified_anomalies=0,
                normal_count=0,
                tier2_executed=False,
                warnings=["No complete 100-line windows available for inference."],
            )

        t_total0 = time.perf_counter()

        # Tier-1 CPU Screening
        t1_start = time.perf_counter()
        docs = [w.document_text for w in windows]
        X_t1 = self.tier1_vectorizer.transform(docs)
        t1_probs = self.tier1_classifier.predict_proba(X_t1)[:, 1]
        t1_ms = (time.perf_counter() - t1_start) * 1000.0

        flagged_mask = t1_probs >= t1_tau
        target_indices = (
            list(range(len(windows)))
            if promote_all_to_tier2
            else [i for i, flag in enumerate(flagged_mask) if bool(flag)]
        )

        # Tier-2 Semantic Failure-Onset Localization
        tier2_outputs: Dict[int, Dict[str, Any]] = {}
        t2_ms = 0.0
        warnings: List[str] = []
        tier2_executed = False

        if target_indices:
            if self.status.tier2_ready and self.status.encoder_ready and self.tier2_model and self.encoder:
                t2_start = time.perf_counter()
                target_windows = [windows[i] for i in target_indices]
                emb_tensor = self.encoder.encode_windows(target_windows).to(self.torch_device)
                dt_tensor = torch.from_numpy(
                    np.stack([w.delta_t for w in target_windows], axis=0)
                ).float().to(self.torch_device)

                det_probs_list, loc_logits_list, loc_probs_list = [], [], []
                with torch.no_grad():
                    for b0 in range(0, len(target_windows), 32):
                        dl, ll = self.tier2_model(
                            emb_tensor[b0 : b0 + 32], dt_tensor[b0 : b0 + 32]
                        )
                        det_probs_list.append(torch.sigmoid(dl.float()).cpu().numpy())
                        loc_logits_list.append(ll.float().cpu().numpy())
                        loc_probs_list.append(torch.sigmoid(ll.float()).cpu().numpy())

                t2_det_probs = np.concatenate(det_probs_list, axis=0)
                t2_loc_logits = np.concatenate(loc_logits_list, axis=0)
                t2_loc_probs = np.concatenate(loc_probs_list, axis=0)
                onset_preds = decode_onset_positions(
                    decoder_name=decoder_name,
                    loc_probs=t2_loc_probs,
                    loc_logits=t2_loc_logits,
                    d1_threshold=d1_tau,
                    d3_gamma=d3_gamma,
                    seed=42,
                )
                t2_ms = (time.perf_counter() - t2_start) * 1000.0
                tier2_executed = True

                for local_idx, win_pos in enumerate(target_indices):
                    tier2_outputs[win_pos] = {
                        "det_prob": float(t2_det_probs[local_idx]),
                        "loc_logits": t2_loc_logits[local_idx],
                        "loc_probs": t2_loc_probs[local_idx],
                        "onset_pos": int(onset_preds[local_idx]),
                    }
            else:
                warnings.append(
                    "Tier-1 flagged suspicious window(s), but Tier-2 Model C checkpoint or MiniLM encoder "
                    "is unavailable. Showing Tier-1 screening results only."
                )

        total_ms = (time.perf_counter() - t_total0) * 1000.0

        results: List[WindowInferenceResult] = []
        verified_anomalies = 0
        for idx, win in enumerate(windows):
            t1_p = float(t1_probs[idx])
            t1_flag = bool(flagged_mask[idx])
            if idx in tier2_outputs:
                t2_out = tier2_outputs[idx]
                det_p = t2_out["det_prob"]
                t2_verified = det_p >= t2_tau
                if t1_flag and t2_verified:
                    status_label = "Anomalous (Tier-2 Verified)"
                    verified_anomalies += 1
                elif t1_flag and not t2_verified:
                    status_label = "Tier-1 Flagged / Tier-2 Cleared"
                elif (not t1_flag) and t2_verified:
                    status_label = "Tier-2 Verified (Below T1 Gate)"
                    verified_anomalies += 1
                else:
                    status_label = "Normal (Diagnostic T2 Checked)"

                onset_pos = t2_out["onset_pos"]
                onset_line_rec = win.lines[onset_pos]
                results.append(
                    WindowInferenceResult(
                        window_index=win.window_index,
                        line_start=win.line_start,
                        line_end=win.line_end,
                        epoch_start=win.epoch_start,
                        epoch_end=win.epoch_end,
                        tier1_prob=t1_p,
                        tier1_flagged=t1_flag,
                        tier2_ran=True,
                        tier2_det_prob=det_p,
                        tier2_verified_anomaly=t2_verified,
                        status_label=status_label,
                        predicted_onset_pos=onset_pos,
                        predicted_onset_line_number=onset_line_rec.line_number,
                        predicted_onset_message=onset_line_rec.raw_message or onset_line_rec.masked_message,
                        line_probs=t2_out["loc_probs"],
                        line_logits=t2_out["loc_logits"],
                        decoder_used=decoder_name,
                    )
                )
            else:
                status_label = (
                    "Suspicious (Tier-1 Flagged; Tier-2 Pending)"
                    if t1_flag
                    else "Normal (Cleared by Tier-1)"
                )
                results.append(
                    WindowInferenceResult(
                        window_index=win.window_index,
                        line_start=win.line_start,
                        line_end=win.line_end,
                        epoch_start=win.epoch_start,
                        epoch_end=win.epoch_end,
                        tier1_prob=t1_p,
                        tier1_flagged=t1_flag,
                        tier2_ran=False,
                        tier2_det_prob=None,
                        tier2_verified_anomaly=None,
                        status_label=status_label,
                        predicted_onset_pos=None,
                        predicted_onset_line_number=None,
                        predicted_onset_message=None,
                        line_probs=None,
                        line_logits=None,
                        decoder_used=None,
                    )
                )

        # If Tier-2 did not run, count Tier-1 flagged windows separately; normal count reflects non-flagged windows
        if tier2_executed:
            normal_count = len(windows) - verified_anomalies
        else:
            normal_count = len(windows) - int(np.sum(flagged_mask))

        return PipelineInferenceResult(
            windows=windows,
            results=results,
            tier1_threshold=t1_tau,
            tier2_det_threshold=t2_tau,
            d1_onset_threshold=d1_tau,
            decoder_name=decoder_name,
            tier1_ms=t1_ms,
            tier2_ms=t2_ms,
            total_ms=total_ms,
            total_windows=len(windows),
            tier1_flagged_count=int(np.sum(flagged_mask)),
            tier2_analyzed_count=len(tier2_outputs),
            tier2_verified_anomalies=verified_anomalies,
            normal_count=normal_count,
            tier2_executed=tier2_executed,
            warnings=warnings,
        )
