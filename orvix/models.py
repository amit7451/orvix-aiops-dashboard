"""
Model C (L3 Dual-Head Semantic Multi-Task Transformer) and Onset Decoders (D0-D3).

Matches the exact definitive Section III-F specification in ORVIX_ICMCSI_PAPER.pdf
and `code/05_reviewer_revisions/06_definitive_modelc_reconcile.py` (4,428,803 params).
"""

from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    D_MODEL,
    DIM_FEEDFORWARD,
    DROPOUT,
    EMBED_DIM,
    NHEAD,
    NUM_LAYERS,
    WINDOW_SIZE,
)


class ModelCL3TwoHead(nn.Module):
    """
    Definitive Section III-F Dual-Head Model C Architecture (4.43M parameters).

    Takes 384-d frozen MiniLM line embeddings + 1-d log-transformed inter-arrival time
    delta_i = log(1 + max(0, dt_i)), projects 385 -> 384, applies 3-layer Pre-LN
    Transformer Encoder (6 heads, FFN=1024, GELU, dropout=0.1), and predicts:
      1. Window-level anomaly logit via softmax attention pooling + MLP (384 -> 128 -> 1)
      2. Line-level onset/alert logits via shared element-wise MLP (384 -> 128 -> 1)
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        d_model: int = D_MODEL,
        nhead: int = NHEAD,
        num_layers: int = NUM_LAYERS,
        dim_feedforward: int = DIM_FEEDFORWARD,
        window_size: int = WINDOW_SIZE,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.in_proj = nn.Linear(embed_dim + 1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, window_size, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.pool_attn = nn.Linear(d_model, 1)
        self.det_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self.loc_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, emb: torch.Tensor, delta_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            emb: (B, W, 384) float tensor of unnormalized mean-pooled MiniLM line embeddings.
            delta_t: (B, W) float tensor of inter-arrival intervals in seconds.
        Returns:
            det_logit: (B,) window anomaly logits.
            loc_logits: (B, W) line-level onset/alert logits.
        """
        log_dt = torch.log1p(torch.clamp(delta_t, min=0.0)).unsqueeze(-1)
        x = torch.cat([emb, log_dt], dim=-1)
        h = self.in_proj(x) + self.pos_emb
        h = self.transformer(h)
        h = self.norm(h)
        attn_weights = F.softmax(self.pool_attn(h), dim=1)
        h_win = (h * attn_weights).sum(dim=1)
        det_logit = self.det_head(h_win).squeeze(-1)
        loc_logits = self.loc_head(h).squeeze(-1)
        return det_logit, loc_logits


def decode_d0_honest(loc_logits: np.ndarray, seed: int = 42) -> np.ndarray:
    """D0 (argmax): selects line with highest logit, breaking ties via random permutation."""
    rng = np.random.RandomState(seed)
    w_size = loc_logits.shape[1]
    preds = np.zeros(len(loc_logits), dtype=int)
    for i in range(len(loc_logits)):
        row = loc_logits[i].astype(np.float64)
        perm = rng.permutation(w_size)
        preds[i] = int(perm[np.argsort(-row[perm], kind="stable")[0]])
    return preds


def decode_d1_onset(
    loc_probs: np.ndarray,
    threshold: float,
    loc_logits: Optional[np.ndarray] = None,
    seed: int = 42,
) -> np.ndarray:
    """
    D1 (first threshold): selects earliest line whose alert probability >= threshold;
    falls back to D0 honest argmax if no line crosses threshold.
    """
    rng = np.random.RandomState(seed)
    w_size = loc_probs.shape[1]
    preds = np.zeros(len(loc_probs), dtype=int)
    for i in range(len(loc_probs)):
        hits = np.where(loc_probs[i] >= threshold)[0]
        if len(hits) > 0:
            preds[i] = int(hits[0])
        else:
            row = (loc_logits[i] if loc_logits is not None else loc_probs[i]).astype(np.float64)
            perm = rng.permutation(w_size)
            preds[i] = int(perm[np.argsort(-row[perm], kind="stable")[0]])
    return preds


def decode_d2_jump(loc_probs: np.ndarray) -> np.ndarray:
    """D2 (jump): line with maximum score jump from previous line (or index 0 if higher)."""
    n_win, _ = loc_probs.shape
    preds = np.zeros(n_win, dtype=int)
    for i in range(n_win):
        row = loc_probs[i].astype(np.float64)
        diffs = np.diff(row)
        best_jump_pos = int(np.argmax(diffs)) + 1
        preds[i] = 0 if row[0] >= row[best_jump_pos] else best_jump_pos
    return preds


def decode_d3_penalized(
    loc_scores: np.ndarray,
    penalty_gamma: float = 0.05,
    seed: int = 42,
) -> np.ndarray:
    """D3 (position penalty): argmax of (score - gamma * (i / W))."""
    w_size = loc_scores.shape[1]
    positions = np.arange(w_size, dtype=np.float64) / float(w_size)
    penalized = loc_scores.astype(np.float64) - penalty_gamma * positions[np.newaxis, :]
    return decode_d0_honest(penalized, seed=seed)


def decode_onset_positions(
    decoder_name: str,
    loc_probs: np.ndarray,
    loc_logits: np.ndarray,
    d1_threshold: float = 0.30,
    d3_gamma: float = 0.05,
    seed: int = 42,
) -> np.ndarray:
    """Uniform dispatcher for ORVIX onset decoders D0, D1, D2, and D3."""
    code = decoder_name.upper().strip()
    if code.startswith("D1"):
        return decode_d1_onset(loc_probs, threshold=d1_threshold, loc_logits=loc_logits, seed=seed)
    if code.startswith("D0"):
        return decode_d0_honest(loc_logits, seed=seed)
    if code.startswith("D2"):
        return decode_d2_jump(loc_probs)
    if code.startswith("D3"):
        return decode_d3_penalized(loc_probs, penalty_gamma=d3_gamma, seed=seed)
    raise ValueError(f"Unsupported onset decoder: {decoder_name}")
