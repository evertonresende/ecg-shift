"""Packed ECG waveform shard writer and reader for NVMe and Drive persistence.

Note: Packed `.npz` shards default to IEEE-754 ``float16`` physical mV caches
(lossy ~1e-3 mV quantization for compact ML training/evaluation staging),
distinct from the bit-exact lossless int16 ``wfdb`` v7 FLAC 516 archival format
validated in Track B.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ecg_shift.constants import DEFAULT_SAMPLING_RATE_HZ, INDEPENDENT_8_LEADS
from ecg_shift.data.wfdb_io import (
    EXPECTED_PHYSICAL_UNIT,
    check_signal_quality,
    read_ecg_record,
    to_independent_8_leads,
)

ShardDtype = Literal["float16", "float32"]
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ShardMetadata:
    """Integrity and shape metadata for one packed .npz ECG shard."""

    path: str
    n_records: int
    n_leads: int
    n_samples: int
    fs: int
    lead_names: tuple[str, ...]
    units: str
    dtype: str
    size_bytes: int
    sha256: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_packed_shard(
    output_path: str | Path,
    signals_nct: np.ndarray,
    record_ids: Sequence[str],
    *,
    fs: int = DEFAULT_SAMPLING_RATE_HZ,
    lead_names: Sequence[str] = INDEPENDENT_8_LEADS,
    dtype: ShardDtype = "float16",
    compressed: bool = True,
) -> ShardMetadata:
    """Atomically write a packed (N, C, T) physical mV ECG shard to .npz."""
    if signals_nct.ndim != 3:
        raise ValueError(
            f"Expected 3D (N, C, T) signals array, got shape {signals_nct.shape}"
        )
    n_records, n_leads, n_samples = signals_nct.shape
    if n_records == 0:
        raise ValueError("Cannot write an empty shard (N == 0)")
    if len(record_ids) != n_records:
        raise ValueError(
            f"len(record_ids) ({len(record_ids)}) does not match N ({n_records})"
        )
    if len(set(record_ids)) != n_records:
        raise ValueError("Duplicate record_ids within a single shard are not allowed")
    if len(lead_names) != n_leads:
        raise ValueError(
            f"len(lead_names) ({len(lead_names)}) does not match C ({n_leads})"
        )
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")
    if dtype not in ("float16", "float32"):
        raise ValueError(f"dtype must be 'float16' or 'float32', got {dtype!r}")
    if not np.isfinite(signals_nct).all():
        raise ValueError("Cannot write shard containing NaN or Inf signal values")

    np_dtype = np.float16 if dtype == "float16" else np.float32
    cast_signals = np.ascontiguousarray(signals_nct, dtype=np_dtype)
    if not np.isfinite(cast_signals).all():
        raise ValueError(f"Casting signals to {dtype} introduced overflow/non-finite")

    dst = Path(output_path)
    if dst.suffix != ".npz":
        dst = dst.with_name(f"{dst.name}.npz")
    dst.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "signals": cast_signals,
        "record_ids": np.asarray(list(record_ids), dtype=str),
        "lead_names": np.asarray(list(lead_names), dtype=str),
        "fs": np.asarray(int(fs), dtype=np.int32),
        "units": np.asarray(EXPECTED_PHYSICAL_UNIT, dtype=str),
    }
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst.parent,
            prefix=f".{dst.stem}.",
            suffix=".tmp.npz",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            if compressed:
                np.savez_compressed(handle, **payload)
            else:
                np.savez(handle, **payload)
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()

    return ShardMetadata(
        path=str(dst),
        n_records=n_records,
        n_leads=n_leads,
        n_samples=n_samples,
        fs=int(fs),
        lead_names=tuple(lead_names),
        units=EXPECTED_PHYSICAL_UNIT,
        dtype=dtype,
        size_bytes=dst.stat().st_size,
        sha256=_sha256_file(dst),
    )


def read_packed_shard(
    shard_path: str | Path,
    *,
    as_float32: bool = True,
    expected_sha256: str | None = None,
    expected_leads: Sequence[str] | None = INDEPENDENT_8_LEADS,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, object]]:
    """Read and validate a packed .npz ECG shard."""
    path = Path(shard_path)
    if not path.is_file():
        raise FileNotFoundError(f"Shard file not found: {path}")

    if expected_sha256 is not None:
        exp = expected_sha256.strip().lower()
        if _SHA256_HEX_RE.match(exp) is None:
            raise ValueError(f"Invalid SHA-256 digest format: {expected_sha256!r}")
        actual = _sha256_file(path)
        if not hmac.compare_digest(actual, exp):
            raise ValueError(
                f"Shard SHA-256 mismatch for {path}: expected {exp}, got {actual}"
            )

    with np.load(path, allow_pickle=False) as archive:
        required_keys = {"signals", "record_ids", "lead_names", "fs", "units"}
        missing = required_keys - set(archive.files)
        if missing:
            raise ValueError(f"Shard {path} missing required keys: {sorted(missing)}")

        signals = archive["signals"]
        record_ids = tuple(str(x) for x in archive["record_ids"].tolist())
        lead_names = tuple(str(x) for x in archive["lead_names"].tolist())
        fs = int(archive["fs"].item())
        units = str(archive["units"].item())

    if units != EXPECTED_PHYSICAL_UNIT:
        raise ValueError(f"Expected shard units 'mV', got {units!r}")
    if fs <= 0:
        raise ValueError(f"Expected positive shard fs, got {fs}")
    if expected_leads is not None and lead_names != tuple(expected_leads):
        raise ValueError(
            f"Shard lead order mismatch: got {lead_names}, expected "
            f"{tuple(expected_leads)}"
        )
    if (
        signals.ndim != 3
        or signals.shape[0] == 0
        or signals.shape[0] != len(record_ids)
        or signals.shape[1] != len(lead_names)
    ):
        raise ValueError(
            f"Inconsistent shard signal shape {signals.shape} for "
            f"{len(record_ids)} record_ids and {len(lead_names)} leads"
        )
    if len(set(record_ids)) != len(record_ids):
        raise ValueError(f"Shard {path} contains duplicate record_ids")
    if not np.isfinite(signals).all():
        raise ValueError(f"Shard {path} contains non-finite values")

    out_signals = (
        np.ascontiguousarray(signals, dtype=np.float32)
        if as_float32
        else np.ascontiguousarray(signals)
    )
    meta: dict[str, object] = {
        "fs": fs,
        "lead_names": lead_names,
        "units": units,
        "source_dtype": str(signals.dtype),
    }
    return out_signals, record_ids, meta


def pack_wfdb_records_to_shards(
    records: Sequence[tuple[str, str | Path]],
    output_dir: str | Path,
    *,
    prefix: str,
    shard_size: int = 2048,
    target_fs: int = DEFAULT_SAMPLING_RATE_HZ,
    expected_samples: int = 2500,
    dtype: ShardDtype = "float16",
    compressed: bool = True,
) -> tuple[list[ShardMetadata], list[dict[str, object]]]:
    """Read WFDB records, apply 8-lead mV QA + 250 Hz resample, and pack shards.

    Records failing QA (missing lead, non-mV unit, NaN/Inf, flat/zero required
    lead, float16 overflow, or wrong sample length) are recorded in the returned
    index rows with ``signal_valid=False`` and excluded from the packed shards.
    """
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}")
    if dtype not in ("float16", "float32"):
        raise ValueError(f"dtype must be 'float16' or 'float32', got {dtype!r}")

    seen_ids: set[str] = set()
    for rec_id, _ in records:
        if rec_id in seen_ids:
            raise ValueError(f"Duplicate record_id in input records: {rec_id!r}")
        seen_ids.add(rec_id)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    shard_metas: list[ShardMetadata] = []
    index_rows: list[dict[str, object]] = []
    buf_signals: list[np.ndarray] = []
    buf_ids: list[str] = []
    shard_idx = 0

    def flush_buffer() -> None:
        nonlocal shard_idx
        if not buf_signals:
            return
        shard_name = f"{prefix}_shard_{shard_idx:04d}.npz"
        stacked = np.stack(buf_signals, axis=0)
        meta = write_packed_shard(
            out_root / shard_name,
            stacked,
            buf_ids,
            fs=target_fs,
            lead_names=INDEPENDENT_8_LEADS,
            dtype=dtype,
            compressed=compressed,
        )
        shard_metas.append(meta)
        for row_idx, rec_id in enumerate(buf_ids):
            index_rows.append(
                {
                    "record_id": rec_id,
                    "signal_valid": True,
                    "qa_reason": "ok",
                    "shard_file": shard_name,
                    "shard_row": row_idx,
                    "shard_sha256": meta.sha256,
                }
            )
        buf_signals.clear()
        buf_ids.clear()
        shard_idx += 1

    for rec_id, wf_path in records:
        valid_signal: np.ndarray | None = None
        qa_failure: str | None = None
        try:
            rec_raw = read_ecg_record(wf_path, target_leads=INDEPENDENT_8_LEADS)
            qa = check_signal_quality(rec_raw.signal, rec_raw.lead_names)
            if not qa.is_valid:
                reasons: list[str] = []
                if qa.non_finite_leads:
                    reasons.append(f"non_finite:{','.join(qa.non_finite_leads)}")
                if qa.flat_or_zero_leads:
                    reasons.append(f"flat_or_zero:{','.join(qa.flat_or_zero_leads)}")
                qa_failure = ";".join(reasons) or "qa_failed"
            else:
                rec_8 = to_independent_8_leads(rec_raw, target_fs=target_fs)
                if rec_8.signal.shape != (len(INDEPENDENT_8_LEADS), expected_samples):
                    qa_failure = f"bad_shape:{rec_8.signal.shape}"
                elif not np.isfinite(rec_8.signal).all():
                    qa_failure = "post_resample_non_finite"
                elif dtype == "float16" and (
                    float(np.max(np.abs(rec_8.signal)))
                    > float(np.finfo(np.float16).max)
                ):
                    qa_failure = "float16_overflow"
                else:
                    valid_signal = rec_8.signal
        except (ValueError, OSError, TypeError, RuntimeError) as exc:
            qa_failure = f"read_error:{type(exc).__name__}:{exc}"

        if qa_failure is not None or valid_signal is None:
            index_rows.append(
                {
                    "record_id": rec_id,
                    "signal_valid": False,
                    "qa_reason": qa_failure or "qa_failed",
                    "shard_file": None,
                    "shard_row": -1,
                }
            )
            continue

        buf_signals.append(valid_signal)
        buf_ids.append(rec_id)
        # Flush outside per-record try/except so genuine I/O failures fail fast.
        if len(buf_signals) >= shard_size:
            flush_buffer()

    flush_buffer()
    return shard_metas, index_rows


__all__ = [
    "ShardDtype",
    "ShardMetadata",
    "pack_wfdb_records_to_shards",
    "read_packed_shard",
    "write_packed_shard",
]
