"""
BGL log parsing, leakage-free field exclusion, deterministic regex payload masking,
inter-arrival time computation, and 100-line windowing for ORVIX.

Reuses the research masking implementation in `code/utils/parser.py` so training
and live inference share identical preprocessing.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import re
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from .config import WINDOW_SIZE

# Deterministic masking regexes matching `code/utils/parser.py`
_RE_IN_MSG_NODE = re.compile(r"R\d{2}-M[0-9A-Fa-f]-[\w:\-]+")
_RE_IP = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?::\d+)?\b")
_RE_HEX = re.compile(r"0x[0-9a-fA-F]+")
_RE_HEX_ADDR = re.compile(r"\b[0-9a-fA-F]{8,16}\b")
_RE_CORE = re.compile(r"core\.\d+")
_RE_PATH = re.compile(r"(?:/[a-zA-Z0-9_\-\.]+){2,}")
_RE_LONG_NUM = re.compile(r"\b\d{4,}\b")


def mask_log_message(msg: str, keep_numbers: bool = False) -> str:
    """
    Masks dynamic parameters in a BGL log payload identically to training preprocessing:
    - In-message node IDs -> <NODE>
    - IP addresses -> <IP>
    - Hex numbers & addresses -> <HEX>
    - core.N -> <CORE>
    - File/directory paths -> <PATH>
    - Long numbers (>= 4 digits) -> <NUM>
    """
    msg = _RE_IN_MSG_NODE.sub("<NODE>", msg)
    msg = _RE_IP.sub("<IP>", msg)
    msg = _RE_HEX.sub("<HEX>", msg)
    msg = _RE_CORE.sub("<CORE>", msg)
    msg = _RE_PATH.sub("<PATH>", msg)
    if not keep_numbers:
        msg = _RE_HEX_ADDR.sub("<HEX>", msg)
        msg = _RE_LONG_NUM.sub("<NUM>", msg)
    return msg


@dataclass
class ParsedLogLine:
    """Represents one parsed BGL log entry with strict separation of model inputs and metadata."""

    line_number: int            # 1-based line number in uploaded stream
    epoch: int                  # Field [1] Unix epoch (or fallback if missing)
    timestamp_valid: bool       # Whether Field [1] or Field [4] produced a valid timestamp
    formatted_time: str         # Field [4] formatted timestamp (display only, excluded from models)
    raw_message: str            # Fields [9+] unmasked payload text (display only)
    masked_message: str         # Fields [9+] masked payload (ONLY text input passed to models)
    delta_t: float = 0.0        # Inter-arrival time in seconds (computed in int64/float64)
    raw_line: str = ""          # Original log line text
    # Optional metadata strictly for display / post-hoc audit, NEVER passed as inference input:
    excluded_label: str = "-"
    excluded_level: str = ""
    excluded_component: str = ""
    excluded_node: str = ""


@dataclass
class LogWindow:
    """A 100-line sequence window for Tier-1 and Tier-2 inference."""

    window_index: int
    line_start: int
    line_end: int
    lines: List[ParsedLogLine]
    document_text: str          # Space-joined 100 masked_message payloads for Tier-1 TF-IDF
    masked_messages: List[str]  # 100 masked payload strings for Tier-2 MiniLM
    delta_t: np.ndarray         # Shape (100,) float32 inter-arrival intervals
    epoch_start: int
    epoch_end: int
    is_padded: bool = False
    valid_line_count: int = WINDOW_SIZE


@dataclass
class ParseSummary:
    """Structured parse diagnostics for BGL log ingestion."""

    total_raw_lines: int
    valid_lines: int
    empty_lines: int
    malformed_lines: int
    missing_timestamp_lines: int
    reordered_chronologically: bool
    trailing_partial_lines: int
    total_windows: int
    windows: List[LogWindow] = field(default_factory=list)
    malformed_samples: List[Tuple[int, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _try_parse_epoch(epoch_token: str, time_token: str) -> Tuple[Optional[int], bool]:
    """Parses Unix epoch from Field [1], falling back to Field [4] formatted timestamp if needed."""
    try:
        val = int(float(epoch_token))
        if val >= 0:
            return val, True
    except (ValueError, TypeError):
        pass

    # Fallback: try BGL Field [4] format 'YYYY-MM-DD-hh.mm.ss.uuuuuu' (LLNL BGL timestamps are PDT/UTC-7)
    bgl_tz = timezone(timedelta(hours=-7))
    for fmt in ("%Y-%m-%d-%H.%M.%S.%f", "%Y-%m-%d-%H.%M.%S"):
        try:
            dt = datetime.strptime(time_token, fmt).replace(tzinfo=bgl_tz)
            return int(dt.timestamp()), True
        except (ValueError, TypeError):
            continue

    return None, False


def parse_bgl_stream(
    raw_input: Union[str, bytes, Sequence[str]],
    window_size: int = WINDOW_SIZE,
    pad_partial: bool = False,
) -> ParseSummary:
    """
    Parses BGL-formatted logs into chronological 100-line windows.

    Methodological guarantees (Section III-C):
    - Field [0] (alert label) and Fields [2]-[8] (date, location, time, repeat node,
      type, component, severity) are strictly excluded from model inputs.
    - Only Fields [9+] masked through deterministic regex masking (`mask_log_message`)
      and Field [1] (Unix timestamp for ordering and inter-arrival delta_t) are used.
    - Gracefully handles empty files, malformed lines (< 9 whitespace fields),
      missing timestamps, and trailing lines < window_size.
    """
    if isinstance(raw_input, bytes):
        text = raw_input.decode("utf-8", errors="replace")
        raw_lines = text.splitlines()
    elif isinstance(raw_input, str):
        raw_lines = raw_input.splitlines()
    else:
        raw_lines = list(raw_input)

    total_raw_lines = len(raw_lines)
    empty_lines = 0
    malformed_lines = 0
    missing_ts_lines = 0
    malformed_samples: List[Tuple[int, str]] = []
    parsed_records: List[ParsedLogLine] = []
    last_valid_epoch = 0

    for line_no, line in enumerate(raw_lines, start=1):
        clean_line = line.lstrip("\ufeff").strip()
        if not clean_line:
            empty_lines += 1
            continue

        parts = clean_line.split()
        if len(parts) < 9:
            malformed_lines += 1
            if len(malformed_samples) < 5:
                malformed_samples.append((line_no, clean_line[:140]))
            continue

        raw_label = parts[0]
        epoch_opt, ts_valid = _try_parse_epoch(parts[1], parts[4])
        if epoch_opt is None:
            missing_ts_lines += 1
            epoch = last_valid_epoch
        else:
            epoch = epoch_opt
            last_valid_epoch = epoch

        raw_message = " ".join(parts[9:]) if len(parts) > 9 else ""
        masked_msg = mask_log_message(raw_message, keep_numbers=False)

        parsed_records.append(
            ParsedLogLine(
                line_number=line_no,
                epoch=epoch,
                timestamp_valid=ts_valid,
                formatted_time=parts[4],
                raw_message=raw_message,
                masked_message=masked_msg,
                raw_line=clean_line,
                excluded_label=raw_label,
                excluded_level=parts[8],
                excluded_component=parts[7],
                excluded_node=parts[3],
            )
        )

    warnings: List[str] = []
    if total_raw_lines == 0 or (len(parsed_records) == 0 and malformed_lines == 0):
        warnings.append("Uploaded input is empty or contains only whitespace.")
        return ParseSummary(
            total_raw_lines=total_raw_lines,
            valid_lines=0,
            empty_lines=empty_lines,
            malformed_lines=malformed_lines,
            missing_timestamp_lines=missing_ts_lines,
            reordered_chronologically=False,
            trailing_partial_lines=0,
            total_windows=0,
            windows=[],
            malformed_samples=malformed_samples,
            warnings=warnings,
        )

    if len(parsed_records) == 0:
        warnings.append(
            f"No valid BGL lines (>= 9 space-separated columns) were found; "
            f"{malformed_lines} malformed line(s) were skipped."
        )
        return ParseSummary(
            total_raw_lines=total_raw_lines,
            valid_lines=0,
            empty_lines=empty_lines,
            malformed_lines=malformed_lines,
            missing_timestamp_lines=missing_ts_lines,
            reordered_chronologically=False,
            trailing_partial_lines=0,
            total_windows=0,
            windows=[],
            malformed_samples=malformed_samples,
            warnings=warnings,
        )

    # Check if valid timestamps have major backward jumps (> 5s) indicating out-of-order upload.
    # Small <= 5s jitter in BGL is handled natively via max(0, dt) while preserving stream order.
    reordered = False
    valid_epochs = [r.epoch for r in parsed_records if r.timestamp_valid]
    if len(valid_epochs) >= 2:
        max_backward = min(valid_epochs[i] - valid_epochs[i - 1] for i in range(1, len(valid_epochs)))
        if max_backward < -5:
            parsed_records.sort(key=lambda r: (r.epoch, r.line_number))
            reordered = True
            warnings.append("Log entries were chronologically sorted by Field [1] Unix timestamp.")

    # Compute inter-arrival times in 64-bit integer arithmetic BEFORE slicing into windows
    # to avoid float32 precision loss on ~1.1e9 Unix epochs.
    for i, rec in enumerate(parsed_records):
        if i == 0:
            rec.delta_t = 0.0
        else:
            dt_sec = parsed_records[i].epoch - parsed_records[i - 1].epoch
            rec.delta_t = float(max(0, dt_sec))

    if malformed_lines > 0:
        warnings.append(f"Skipped {malformed_lines} malformed line(s) that did not match the 9+ column BGL format.")
    if missing_ts_lines > 0:
        warnings.append(
            f"{missing_ts_lines} line(s) had missing/unparseable timestamps; "
            "retained stream order with fallback epoch and Δt = 0.0s."
        )

    n_valid = len(parsed_records)
    n_full_windows = n_valid // window_size
    trailing = n_valid % window_size

    windows: List[LogWindow] = []
    for w_idx in range(n_full_windows):
        start = w_idx * window_size
        end = start + window_size
        chunk = parsed_records[start:end]
        masked_msgs = [r.masked_message for r in chunk]
        dt_arr = np.array([r.delta_t for r in chunk], dtype=np.float32)
        windows.append(
            LogWindow(
                window_index=w_idx,
                line_start=chunk[0].line_number,
                line_end=chunk[-1].line_number,
                lines=chunk,
                document_text=" ".join(masked_msgs),
                masked_messages=masked_msgs,
                delta_t=dt_arr,
                epoch_start=chunk[0].epoch,
                epoch_end=chunk[-1].epoch,
                is_padded=False,
                valid_line_count=window_size,
            )
        )

    if trailing > 0:
        if pad_partial:
            chunk = parsed_records[n_full_windows * window_size :]
            pad_len = window_size - len(chunk)
            pad_rec = ParsedLogLine(
                line_number=-1,
                epoch=chunk[-1].epoch,
                timestamp_valid=False,
                formatted_time="-",
                raw_message="",
                masked_message="",
                delta_t=0.0,
                raw_line="[PADDING]",
                excluded_label="-",
            )
            padded_chunk = chunk + [pad_rec] * pad_len
            masked_msgs = [r.masked_message for r in padded_chunk]
            dt_arr = np.array([r.delta_t for r in padded_chunk], dtype=np.float32)
            windows.append(
                LogWindow(
                    window_index=n_full_windows,
                    line_start=chunk[0].line_number,
                    line_end=chunk[-1].line_number,
                    lines=padded_chunk,
                    document_text=" ".join(masked_msgs),
                    masked_messages=masked_msgs,
                    delta_t=dt_arr,
                    epoch_start=chunk[0].epoch,
                    epoch_end=chunk[-1].epoch,
                    is_padded=True,
                    valid_line_count=len(chunk),
                )
            )
            warnings.append(
                f"Trailing partial window ({trailing} lines) was zero-padded to {window_size} lines."
            )
        else:
            warnings.append(
                f"{trailing} trailing line(s) (< {window_size}-line window size) were omitted per the ORVIX W={window_size} protocol."
            )

    if len(windows) == 0:
        warnings.append(
            f"Only {n_valid} valid line(s) found; at least {window_size} lines are required to form one complete window."
        )

    return ParseSummary(
        total_raw_lines=total_raw_lines,
        valid_lines=n_valid,
        empty_lines=empty_lines,
        malformed_lines=malformed_lines,
        missing_timestamp_lines=missing_ts_lines,
        reordered_chronologically=reordered,
        trailing_partial_lines=trailing,
        total_windows=len(windows),
        windows=windows,
        malformed_samples=malformed_samples,
        warnings=warnings,
    )
