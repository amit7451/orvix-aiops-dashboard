"""Comprehensive integration and unit tests for the ORVIX two-tier pipeline."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orvix.config import (
    DEFAULT_SAMPLE_LOG,
    DEMO_SHORT_LOG,
    NORMAL_SAMPLE_LOG,
    TIER1_CHECKPOINT_PATH,
    TIER2_CHECKPOINT_PATH,
)
from orvix.inference import ORVIXPipeline
from orvix.models import ModelCL3TwoHead, decode_d0_honest, decode_d1_onset, decode_d2_jump, decode_d3_penalized
from orvix.preprocessing import parse_bgl_stream


def _make_bgl_line(label: str, epoch: int, message: str, level: str = "INFO") -> str:
    return (
        f"{label} {epoch} 2005.06.03 R02-M1-N0-C:J12-U11 "
        f"2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL {level} {message}"
    )


def test_parse_empty_and_whitespace_input():
    res_empty = parse_bgl_stream("")
    assert res_empty.valid_lines == 0
    assert res_empty.total_windows == 0
    assert len(res_empty.warnings) >= 1

    res_ws = parse_bgl_stream("   \n\n   \t\n")
    assert res_ws.valid_lines == 0
    assert res_ws.total_windows == 0


def test_parse_malformed_and_missing_timestamps():
    lines = ["bad line without enough fields", "another short line"]
    res_bad = parse_bgl_stream("\n".join(lines))
    assert res_bad.valid_lines == 0
    assert res_bad.malformed_lines == 2
    assert res_bad.total_windows == 0

    # 100 valid lines with 1 malformed line, 1 Field[4]-recovered epoch, and 1 missing timestamp
    mixed = []
    for i in range(100):
        ep = "BAD_EPOCH" if i in (10, 20) else str(1117838570 + i * 2)
        if i == 20:
            t_str = "BAD_TIME"
        elif i == 10:
            t_str = "2005-06-03-15.43.10.000000"  # 1117838570 + 20s in PDT
        else:
            t_str = "2005-06-03-15.42.50.363779"
        mixed.append(
            f"- {ep} 2005.06.03 R02-M1-N0-C:J12-U11 {t_str} "
            f"R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected 0x00ff1234"
        )
    mixed.insert(5, "malformed_entry_skip_me")
    res_mixed = parse_bgl_stream("\n".join(mixed))
    assert res_mixed.valid_lines == 100
    assert res_mixed.malformed_lines == 1
    assert res_mixed.missing_timestamp_lines == 1
    assert res_mixed.total_windows == 1
    w0 = res_mixed.windows[0]
    assert len(w0.masked_messages) == 100
    assert "<HEX>" in w0.masked_messages[0]
    assert w0.delta_t.shape == (100,)
    assert w0.delta_t[0] == 0.0
    assert w0.delta_t[1] == 2.0
    assert w0.delta_t[10] == 2.0  # Field [4] recovered exact epoch 1117838590
    assert w0.delta_t[20] == 0.0


def test_label_and_metadata_exclusion():
    """Ensures Field [0] alert labels and Fields [2]-[8] metadata never leak into model inputs."""
    lines = [
        _make_bgl_line("KERNRTSP", 1132841278 + i, "instruction cache parity error corrected", level="FATAL")
        for i in range(100)
    ]
    res = parse_bgl_stream("\n".join(lines))
    win = res.windows[0]
    assert "KERNRTSP" not in win.document_text
    assert "FATAL" not in win.document_text
    assert "KERNEL" not in win.document_text
    assert "R02-M1-N0-C" not in win.document_text
    assert all(m == "instruction cache parity error corrected" for m in win.masked_messages)


def test_partial_window_handling():
    lines = [_make_bgl_line("-", 1117838570 + i, "instruction cache parity error corrected") for i in range(135)]
    res_default = parse_bgl_stream("\n".join(lines), pad_partial=False)
    assert res_default.total_windows == 1
    assert res_default.trailing_partial_lines == 35

    res_padded = parse_bgl_stream("\n".join(lines), pad_partial=True)
    assert res_padded.total_windows == 2
    assert res_padded.windows[1].is_padded is True
    assert len(res_padded.windows[1].masked_messages) == 100


def test_missing_checkpoint_graceful_status(tmp_path):
    pipeline = ORVIXPipeline(
        tier1_path=tmp_path / "missing_t1.joblib",
        tier2_path=tmp_path / "missing_t2.pt",
        load_tier2_encoder=False,
    )
    assert pipeline.status.tier1_ready is False
    assert pipeline.status.tier2_ready is False
    assert len(pipeline.status.errors) == 2


def test_decoders_behavior():
    probs = np.zeros((2, 100), dtype=np.float32)
    logits = np.full((2, 100), -5.0, dtype=np.float32)
    # Simulate a cascade starting at line 56 and continuing with higher tail score at 80
    probs[0, 56:80] = 0.92
    probs[0, 80] = 0.99
    logits[0, 56:80] = 2.4
    logits[0, 80] = 4.6
    probs[1, 12] = 0.85
    logits[1, 12] = 1.7

    d1 = decode_d1_onset(probs, threshold=0.30, loc_logits=logits, seed=42)
    d0 = decode_d0_honest(logits, seed=42)
    d2 = decode_d2_jump(probs)
    d3 = decode_d3_penalized(probs, penalty_gamma=0.05, seed=42)

    assert d1.tolist() == [56, 12]
    assert d0.tolist() == [80, 12]
    assert d2[0] == 56
    assert d3.shape == (2,)


@pytest.mark.skipif(
    not (TIER1_CHECKPOINT_PATH.exists() and TIER2_CHECKPOINT_PATH.exists() and DEFAULT_SAMPLE_LOG.exists()),
    reason="Trained checkpoints or sample BGL log not present.",
)
def test_end_to_end_two_tier_pipeline_on_bgl_sample():
    pipeline = ORVIXPipeline(device="cpu")
    assert pipeline.status.all_ready

    with open(DEFAULT_SAMPLE_LOG, "rb") as f:
        raw_bytes = f.read()

    parsed = parse_bgl_stream(raw_bytes)
    assert parsed.valid_lines == 1200
    assert parsed.total_windows == 12
    assert parsed.malformed_lines == 0

    res = pipeline.run_pipeline(parsed.windows, tier1_threshold=0.0699, d1_onset_threshold=0.30, decoder_name="D1")
    assert res.total_windows == 12
    assert res.tier1_flagged_count >= 1
    assert res.tier2_executed is True
    assert res.tier2_verified_anomalies >= 1

    # Window index 9 in bgl_test_sample.log corresponds to BGL Window 42734 (true onset pos 56)
    w42734_res = res.results[9]
    assert w42734_res.tier1_flagged is True
    assert w42734_res.tier2_verified_anomaly is True
    assert w42734_res.predicted_onset_pos == 56

    # Verify short 500-line live demo dataset (5 windows: 1 normal + 4 anomalous, window 4 == w42734)
    if DEMO_SHORT_LOG.exists():
        with open(DEMO_SHORT_LOG, "rb") as f:
            demo_bytes = f.read()
        demo_parsed = parse_bgl_stream(demo_bytes)
        assert demo_parsed.valid_lines == 500
        assert demo_parsed.total_windows == 5
        demo_res = pipeline.run_pipeline(demo_parsed.windows, tier1_threshold=0.0699, d1_onset_threshold=0.30)
        assert demo_res.tier2_verified_anomalies >= 1
        assert demo_res.results[4].predicted_onset_pos == 56

    if NORMAL_SAMPLE_LOG.exists():
        with open(NORMAL_SAMPLE_LOG, "rb") as f:
            norm_bytes = f.read()
        norm_parsed = parse_bgl_stream(norm_bytes)
        norm_res = pipeline.run_pipeline(norm_parsed.windows, tier1_threshold=0.4618, d1_onset_threshold=0.30)
        assert norm_res.total_windows == 20
        assert norm_res.tier2_verified_anomalies == 0
