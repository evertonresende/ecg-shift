"""Canonical WFDB v7 ECG signal I/O, lead reordering, resampling, and FLAC 516."""

from __future__ import annotations

import gzip
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly

from ecg_shift.constants import (
    CANONICAL_12_LEADS,
    DEFAULT_SAMPLING_RATE_HZ,
    INDEPENDENT_8_LEADS,
)

CANONICAL_LEAD_LOOKUP: dict[str, str] = {
    lead.casefold(): lead for lead in CANONICAL_12_LEADS
}

# Explicit alias table for common 12-lead WFDB / PhysioNet channel spellings.
LEAD_NAME_ALIASES: dict[str, str] = {
    **CANONICAL_LEAD_LOOKUP,
    "lead i": "I",
    "lead ii": "II",
    "lead iii": "III",
    "lead avr": "aVR",
    "lead avl": "aVL",
    "lead avf": "aVF",
    "lead v1": "V1",
    "lead v2": "V2",
    "lead v3": "V3",
    "lead v4": "V4",
    "lead v5": "V5",
    "lead v6": "V6",
}

EXPECTED_PHYSICAL_UNIT: str = "mV"


@dataclass(frozen=True)
class ECGSignalRecord:
    """Standardized multi-lead ECG signal in physical mV units, shape (C, T)."""

    signal: np.ndarray
    fs: float
    lead_names: tuple[str, ...]
    units: tuple[str, ...]
    adc_gain: tuple[float, ...]
    baseline: tuple[int, ...]
    comments: tuple[str, ...]
    source_lead_order: tuple[str, ...]
    record_name: str


@dataclass(frozen=True)
class SignalQualityReport:
    """Basic per-record signal integrity audit for NaN, Inf, and flat/zero leads."""

    is_valid: bool
    non_finite_leads: tuple[str, ...]
    flat_or_zero_leads: tuple[str, ...]
    nan_count: int
    inf_count: int
    masked_count: int


@dataclass(frozen=True)
class FlacMetadataFidelity:
    """Header metadata roundtrip verification between source and FLAC records."""

    fs_exact: bool
    channel_names_exact: bool
    units_exact: bool
    adc_gain_exact: bool
    baseline_exact: bool
    comments_exact: bool

    @property
    def all_exact(self) -> bool:
        return (
            self.fs_exact
            and self.channel_names_exact
            and self.units_exact
            and self.adc_gain_exact
            and self.baseline_exact
            and self.comments_exact
        )


@dataclass(frozen=True)
class StorageFormatBenchmarkRow:
    """Single-record comparison entry across WFDB and generic lossless codecs."""

    source_path: str
    codec: str
    n_frames: int
    n_channels: int
    source_bytes: int
    encoded_bytes: int
    compression_ratio: float
    bits_per_sample: float
    bit_exact: bool
    mask_exact: bool
    metadata_exact: bool | None
    write_seconds: float
    warm_read_seconds: float
    cold_read_seconds: float


@dataclass(frozen=True)
class FlacRoundtripResult:
    """Validation and throughput summary for a wfdb v7 FLAC format 516 roundtrip."""

    source_path: str
    output_stem: str
    n_frames: int
    n_channels: int
    fs: float
    channel_names: tuple[str, ...]
    units: tuple[str, ...]
    storage_formats: tuple[str, ...]
    data_files: tuple[str, ...]
    bit_exact: bool
    mask_exact: bool
    write_seconds: float
    read_seconds: float
    source_bytes: int
    flac_bytes: int
    compression_ratio: float
    metadata_exact: bool = True


def normalize_lead_name(name: str | None) -> str:
    """Normalize a WFDB channel name to canonical 12-lead spelling when known."""
    if name is None:
        return ""
    cleaned = " ".join(name.strip().replace("_", " ").replace("-", " ").split())
    key = cleaned.casefold()
    if key in LEAD_NAME_ALIASES:
        return LEAD_NAME_ALIASES[key]
    return name.strip()


def validate_millivolt_units(
    units: Sequence[str | None],
    lead_names: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Assert that every selected channel has physical unit 'mV'."""
    if lead_names is not None and len(units) != len(lead_names):
        raise ValueError(
            f"Length mismatch between units ({len(units)}) and "
            f"lead_names ({len(lead_names)})"
        )
    normalized = tuple("" if u is None else u.strip() for u in units)
    bad: list[str] = []
    for idx, unit in enumerate(normalized):
        if unit != EXPECTED_PHYSICAL_UNIT:
            label = lead_names[idx] if lead_names is not None else f"channel[{idx}]"
            bad.append(f"{label}={unit!r}")
    if bad:
        raise ValueError(
            f"Expected physical unit {EXPECTED_PHYSICAL_UNIT!r} for all selected "
            f"leads, got invalid units: {', '.join(bad)}"
        )
    assert all(u == EXPECTED_PHYSICAL_UNIT for u in normalized)
    return normalized


def resolve_lead_indices(
    sig_names: Sequence[str | None],
    target_leads: Sequence[str] = CANONICAL_12_LEADS,
) -> tuple[int, ...]:
    """Map target lead names to source channel indices using normalized sig_name."""
    canonical_targets = tuple(normalize_lead_name(lead) for lead in target_leads)
    if len(set(canonical_targets)) != len(canonical_targets):
        raise ValueError(f"Duplicate leads in target_leads: {target_leads!r}")

    target_set = set(canonical_targets)
    index_by_lead: dict[str, int] = {}
    duplicates: list[str] = []

    for idx, raw_name in enumerate(sig_names):
        norm = normalize_lead_name(raw_name)
        if norm in target_set:
            if norm in index_by_lead:
                duplicates.append(norm)
            else:
                index_by_lead[norm] = idx

    if duplicates:
        dup_str = ", ".join(sorted(set(duplicates)))
        raise ValueError(
            f"Duplicate canonical lead names found in sig_names: {dup_str}"
        )

    missing = [lead for lead in canonical_targets if lead not in index_by_lead]
    if missing:
        raise ValueError(
            f"Missing required ECG lead(s): {missing}. "
            f"Available sig_names: {list(sig_names)}"
        )

    return tuple(index_by_lead[lead] for lead in canonical_targets)


def reorder_leads(
    signal: np.ndarray,
    sig_names: Sequence[str | None],
    target_leads: Sequence[str] = CANONICAL_12_LEADS,
    *,
    channel_axis: int = -1,
    units: Sequence[str | None] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Select and reorder leads strictly by channel name (never by blind index)."""
    if signal.ndim != 2:
        raise ValueError(f"Expected 2D signal array, got shape {signal.shape}")

    axis = channel_axis % 2
    if signal.shape[axis] != len(sig_names):
        raise ValueError(
            f"Signal axis {axis} length ({signal.shape[axis]}) does not match "
            f"len(sig_names) ({len(sig_names)})"
        )
    if units is not None and len(units) != len(sig_names):
        raise ValueError(
            f"len(units) ({len(units)}) does not match len(sig_names) "
            f"({len(sig_names)})"
        )

    indices = resolve_lead_indices(sig_names, target_leads)
    canonical_names = tuple(normalize_lead_name(lead) for lead in target_leads)

    if units is not None:
        selected_units = [units[i] for i in indices]
        validate_millivolt_units(selected_units, canonical_names)

    if np.ma.isMaskedArray(signal):
        reordered = np.ma.take(signal, indices, axis=axis)
        return reordered.copy(), canonical_names

    reordered = np.take(signal, indices, axis=axis)
    return np.ascontiguousarray(reordered), canonical_names


def check_signal_quality(
    signal_ct: np.ndarray,
    lead_names: Sequence[str],
    *,
    flatline_std_eps: float = 1e-6,
) -> SignalQualityReport:
    """Flag NaN, Inf, masked samples, and all-zero or flatline ECG leads."""
    if signal_ct.ndim != 2:
        raise ValueError(
            f"Expected 2D channels-first array (C, T), got shape {signal_ct.shape}"
        )
    if signal_ct.shape[0] == 0:
        raise ValueError("Cannot run signal quality check with zero channels (C == 0)")
    if signal_ct.shape[0] != len(lead_names):
        raise ValueError(
            f"Channel count ({signal_ct.shape[0]}) does not match "
            f"len(lead_names) ({len(lead_names)})"
        )
    if signal_ct.shape[1] < 2:
        raise ValueError(
            "Signal quality check requires at least 2 samples per lead, "
            f"got T={signal_ct.shape[1]}"
        )
    if not math.isfinite(flatline_std_eps) or flatline_std_eps < 0.0:
        raise ValueError(
            f"flatline_std_eps must be finite and >= 0, got {flatline_std_eps}"
        )

    if np.ma.isMaskedArray(signal_ct):
        mask = np.broadcast_to(np.ma.getmaskarray(signal_ct), signal_ct.shape).astype(
            bool, copy=False
        )
        data = np.asarray(signal_ct.data, dtype=np.float64)
    else:
        mask = np.zeros(signal_ct.shape, dtype=bool)
        data = np.asarray(signal_ct, dtype=np.float64)

    unmasked = ~mask
    masked_count = int(mask.sum())
    nan_mask = unmasked & np.isnan(data)
    inf_mask = unmasked & np.isinf(data)
    nan_count = int(nan_mask.sum())
    inf_count = int(inf_mask.sum())

    non_finite_leads: list[str] = []
    flat_or_zero_leads: list[str] = []
    for idx, lead in enumerate(lead_names):
        row_mask = mask[idx]
        row_data = data[idx]
        row_valid = (~row_mask) & np.isfinite(row_data)
        if not row_valid.all():
            non_finite_leads.append(lead)

        finite_vals = row_data[row_valid]
        if finite_vals.size < 2:
            flat_or_zero_leads.append(lead)
            continue

        if float(finite_vals.min()) == float(finite_vals.max()):
            flat_or_zero_leads.append(lead)
            continue

        centered = finite_vals - finite_vals[0]
        std_val = float(np.std(centered))
        if not math.isfinite(std_val) or std_val <= flatline_std_eps:
            flat_or_zero_leads.append(lead)

    is_valid = (
        masked_count == 0
        and nan_count == 0
        and inf_count == 0
        and not flat_or_zero_leads
    )
    return SignalQualityReport(
        is_valid=is_valid,
        non_finite_leads=tuple(non_finite_leads),
        flat_or_zero_leads=tuple(flat_or_zero_leads),
        nan_count=nan_count,
        inf_count=inf_count,
        masked_count=masked_count,
    )


def resample_ecg(
    signal_ct: np.ndarray,
    orig_fs: float,
    target_fs: float = DEFAULT_SAMPLING_RATE_HZ,
) -> np.ndarray:
    """Resample a channels-first (C, T) ECG array using polyphase filtering."""
    if signal_ct.ndim != 2:
        raise ValueError(
            f"Expected 2D channels-first array (C, T), got shape {signal_ct.shape}"
        )
    if signal_ct.shape[1] == 0:
        raise ValueError("Cannot resample an empty time-series signal (T == 0)")
    if (
        not math.isfinite(orig_fs)
        or not math.isfinite(target_fs)
        or orig_fs <= 0
        or target_fs <= 0
    ):
        raise ValueError(
            f"Sampling rates must be finite and positive, got orig_fs={orig_fs}, "
            f"target_fs={target_fs}"
        )
    if np.ma.isMaskedArray(signal_ct):
        if np.ma.getmaskarray(signal_ct).any():
            raise ValueError(
                "Cannot resample a MaskedArray with masked missing samples; "
                "handle missing samples before resampling"
            )
        signal_ct = np.asarray(signal_ct.data)
    if not np.isfinite(signal_ct).all():
        raise ValueError(
            "Cannot resample signal containing NaN or Inf values; "
            "handle missing samples before resampling"
        )

    if float(orig_fs) == float(target_fs):
        return np.ascontiguousarray(signal_ct, dtype=np.float32)

    ratio = Fraction(float(target_fs) / float(orig_fs)).limit_denominator(1000)
    resampled = resample_poly(
        signal_ct.astype(np.float64, copy=False),
        up=ratio.numerator,
        down=ratio.denominator,
        axis=-1,
        padtype="line",
    )
    return np.ascontiguousarray(resampled, dtype=np.float32)


def read_ecg_record(
    path: str | Path,
    *,
    target_leads: Sequence[str] = CANONICAL_12_LEADS,
    target_fs: float | None = None,
    require_mv: bool = True,
) -> ECGSignalRecord:
    """Read a WFDB record via wfdb v7, reorder by sig_name, and assert mV units."""
    record = wfdb.read_record(path, layout="uniform", kind="physical")
    channels = record.metadata.channels
    if not channels:
        raise ValueError(f"WFDB record has no channel metadata: {path}")

    raw_values = np.asarray(record.signals.values, dtype=np.float64)
    source_names = tuple(
        "" if ch.logical.name is None else ch.logical.name for ch in channels
    )
    source_units = tuple(ch.logical.units for ch in channels)

    indices = resolve_lead_indices(source_names, target_leads)
    canonical_names = tuple(normalize_lead_name(lead) for lead in target_leads)
    raw_selected_units = [source_units[i] for i in indices]

    if require_mv:
        selected_units = validate_millivolt_units(raw_selected_units, canonical_names)
    else:
        selected_units = tuple(
            "" if u is None else u.strip() for u in raw_selected_units
        )

    selected_gains: list[float] = []
    selected_baselines: list[int] = []
    for idx, lead in zip(indices, canonical_names, strict=True):
        gain = channels[idx].logical.adc_gain
        base = channels[idx].logical.baseline
        if gain is None:
            raise ValueError(f"Missing adc_gain metadata for selected lead {lead!r}")
        selected_gains.append(float(gain))
        selected_baselines.append(0 if base is None else int(base))

    # Convert WFDB (T, C) layout to channels-first (C, T), keeping float64 for resample.
    signal_ct_f64 = np.ascontiguousarray(raw_values[:, list(indices)].T)

    fs = float(record.metadata.fs)
    if target_fs is not None and float(target_fs) != fs:
        signal_ct = resample_ecg(signal_ct_f64, orig_fs=fs, target_fs=float(target_fs))
        fs = float(target_fs)
    else:
        signal_ct = np.ascontiguousarray(signal_ct_f64, dtype=np.float32)

    return ECGSignalRecord(
        signal=signal_ct,
        fs=fs,
        lead_names=canonical_names,
        units=selected_units,
        adc_gain=tuple(selected_gains),
        baseline=tuple(selected_baselines),
        comments=tuple(record.metadata.comments or ()),
        source_lead_order=source_names,
        record_name=str(record.metadata.record_name or ""),
    )


def to_independent_8_leads(
    record: ECGSignalRecord,
    *,
    target_fs: float | None = None,
) -> ECGSignalRecord:
    """Select the 8 independent leads (I, II, V1-V6) by name from an ECG record."""
    indices = resolve_lead_indices(record.lead_names, INDEPENDENT_8_LEADS)
    selected_units = validate_millivolt_units(
        [record.units[i] for i in indices], INDEPENDENT_8_LEADS
    )
    signal_8 = np.ascontiguousarray(record.signal[list(indices), :])
    fs = record.fs
    if target_fs is not None and float(target_fs) != fs:
        signal_8 = resample_ecg(signal_8, orig_fs=fs, target_fs=float(target_fs))
        fs = float(target_fs)
    else:
        signal_8 = np.ascontiguousarray(signal_8, dtype=np.float32)

    return ECGSignalRecord(
        signal=signal_8,
        fs=fs,
        lead_names=INDEPENDENT_8_LEADS,
        units=selected_units,
        adc_gain=tuple(record.adc_gain[i] for i in indices),
        baseline=tuple(record.baseline[i] for i in indices),
        comments=record.comments,
        source_lead_order=record.source_lead_order,
        record_name=record.record_name,
    )


def write_flac_516_signals(
    output_stem: str | Path,
    values: np.ndarray,
    *,
    fs: float,
    channel_names: Sequence[str],
    units: Sequence[str],
    adc_gain: Sequence[float] | None = None,
    baseline: Sequence[int] | None = None,
    kind: str = "digital",
    missing: str | None = "none",
    comments: Sequence[str] | None = None,
) -> Path:
    """Write a 2D (T, C) ECG array in wfdb v7 FLAC format 516."""
    if values.ndim != 2:
        raise ValueError(f"Expected 2D (T, C) array, got shape {values.shape}")
    if values.shape[1] != len(channel_names):
        raise ValueError(
            f"values channel count ({values.shape[1]}) does not match "
            f"len(channel_names) ({len(channel_names)})"
        )
    validated_units = validate_millivolt_units(units, channel_names)

    stem_path = Path(output_stem)
    if stem_path.suffix == ".hea":
        stem_path = stem_path.with_suffix("")
    stem_path.parent.mkdir(parents=True, exist_ok=True)

    kwargs: dict[str, object] = {
        "fs": fs,
        "kind": kind,
        "formats": "516",
        "channel_names": list(channel_names),
        "units": list(validated_units),
    }
    if adc_gain is not None:
        kwargs["adc_gain"] = [float(g) for g in adc_gain]
    if baseline is not None:
        kwargs["baseline"] = [int(b) for b in baseline]
    if comments is not None:
        kwargs["comments"] = list(comments)
    if kind == "digital" and not np.ma.isMaskedArray(values) and missing is not None:
        kwargs["missing"] = missing

    wfdb.write_signals(stem_path, values, **kwargs)
    return stem_path.with_suffix(".hea")


def _record_disk_bytes(stem: Path, data_files: Sequence[str]) -> int:
    parent = stem.parent
    hea_path = stem.with_suffix(".hea")
    total = hea_path.stat().st_size if hea_path.is_file() else 0
    for fname in sorted(set(data_files)):
        fpath = parent / fname
        if fpath.is_file():
            total += fpath.stat().st_size
    return total


def verify_wfdb_metadata_fidelity(
    original: wfdb.io.record.Record,
    reloaded: wfdb.io.record.Record,
) -> FlacMetadataFidelity:
    """Verify core WFDB header metadata fields across a storage roundtrip.

    Compares sampling frequency (fs), channel names, physical units, ADC gains,
    baselines, and header comments between the original and reloaded records.
    """
    orig_ch = original.metadata.channels or ()
    rt_ch = reloaded.metadata.channels or ()
    if len(orig_ch) != len(rt_ch):
        return FlacMetadataFidelity(
            fs_exact=False,
            channel_names_exact=False,
            units_exact=False,
            adc_gain_exact=False,
            baseline_exact=False,
            comments_exact=False,
        )

    fs_exact = math.isclose(
        float(original.metadata.fs), float(reloaded.metadata.fs), rel_tol=1e-9
    )
    orig_names = tuple(
        "" if c.logical.name is None else c.logical.name for c in orig_ch
    )
    rt_names = tuple("" if c.logical.name is None else c.logical.name for c in rt_ch)
    orig_units = tuple(
        "" if c.logical.units is None else c.logical.units.strip() for c in orig_ch
    )
    rt_units = tuple(
        "" if c.logical.units is None else c.logical.units.strip() for c in rt_ch
    )
    orig_gains = [float(c.logical.adc_gain or 0.0) for c in orig_ch]
    rt_gains = [float(c.logical.adc_gain or 0.0) for c in rt_ch]
    adc_gain_exact = all(
        math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
        for a, b in zip(orig_gains, rt_gains, strict=True)
    )
    orig_base = tuple(int(c.logical.baseline or 0) for c in orig_ch)
    rt_base = tuple(int(c.logical.baseline or 0) for c in rt_ch)
    orig_comments = tuple(original.metadata.comments or ())
    rt_comments = tuple(reloaded.metadata.comments or ())
    return FlacMetadataFidelity(
        fs_exact=fs_exact,
        channel_names_exact=(orig_names == rt_names),
        units_exact=(orig_units == rt_units),
        adc_gain_exact=adc_gain_exact,
        baseline_exact=(orig_base == rt_base),
        comments_exact=(orig_comments == rt_comments),
    )


def drop_file_page_cache(paths: Sequence[Path]) -> bool:
    """Advise the OS kernel to evict listed files from page cache for cold reads."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return False
    ok = True
    for fp in paths:
        if not fp.is_file():
            continue
        try:
            fd = os.open(fp, os.O_RDONLY)
            try:
                os.fsync(fd)
            except OSError:
                pass
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            ok = False
    return ok


def roundtrip_flac_516(
    source_path: str | Path,
    output_stem: str | Path,
    *,
    assert_bit_exact: bool = True,
    assert_metadata_exact: bool = False,
    require_mv_units: bool = True,
    target_format: str = "516",
) -> FlacRoundtripResult:
    """Re-encode an existing WFDB record to FLAC 516 and verify bit-exact equality."""
    src_stem = Path(source_path)
    if src_stem.suffix == ".hea":
        src_stem = src_stem.with_suffix("")
    dst_stem = Path(output_stem)
    if dst_stem.suffix == ".hea":
        dst_stem = dst_stem.with_suffix("")
    if src_stem.resolve() == dst_stem.resolve():
        raise ValueError(
            f"output_stem must differ from source_path to avoid in-place overwrite: "
            f"{dst_stem}"
        )
    dst_stem.parent.mkdir(parents=True, exist_ok=True)

    original = wfdb.read_record(src_stem, layout="uniform", kind="digital")
    orig_channels = original.metadata.channels
    if not orig_channels:
        raise ValueError(f"WFDB record has no channel metadata: {src_stem}")
    orig_names = tuple(
        "" if ch.logical.name is None else ch.logical.name for ch in orig_channels
    )
    if require_mv_units:
        orig_units = validate_millivolt_units(
            [ch.logical.units for ch in orig_channels], orig_names
        )
    else:
        orig_units = tuple(
            "" if ch.logical.units is None else ch.logical.units.strip()
            for ch in orig_channels
        )
    orig_files = tuple(
        sorted({ch.storage.file_name for ch in orig_channels if ch.storage.file_name})
    )
    source_bytes = _record_disk_bytes(src_stem, orig_files)

    t0 = time.perf_counter()
    wfdb.write_record(dst_stem, original, formats=target_format)
    write_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    reloaded = wfdb.read_record(dst_stem, layout="uniform", kind="digital")
    read_seconds = time.perf_counter() - t1

    rt_channels = reloaded.metadata.channels or ()
    rt_formats = tuple(str(ch.storage.format) for ch in rt_channels)
    rt_files = tuple(
        sorted({ch.storage.file_name for ch in rt_channels if ch.storage.file_name})
    )
    flac_bytes = _record_disk_bytes(dst_stem, rt_files)

    orig_vals = original.signals.values
    rt_vals = reloaded.signals.values
    orig_mask = np.ma.getmaskarray(orig_vals)
    rt_mask = np.ma.getmaskarray(rt_vals)

    mask_exact = bool(np.array_equal(orig_mask, rt_mask))
    if mask_exact:
        orig_data = np.asarray(
            orig_vals.data if np.ma.isMaskedArray(orig_vals) else orig_vals
        )
        rt_data = np.asarray(rt_vals.data if np.ma.isMaskedArray(rt_vals) else rt_vals)
        bit_exact = bool(
            orig_data.shape == rt_data.shape
            and np.array_equal(orig_data[~orig_mask], rt_data[~rt_mask])
        )
    else:
        bit_exact = False

    meta_fidelity = verify_wfdb_metadata_fidelity(original, reloaded)
    if assert_bit_exact and not (bit_exact and mask_exact):
        raise ValueError(
            f"FLAC {target_format} roundtrip mismatch for {src_stem}: "
            f"bit_exact={bit_exact}, mask_exact={mask_exact}"
        )
    if assert_metadata_exact and not meta_fidelity.all_exact:
        raise ValueError(
            f"FLAC {target_format} metadata mismatch for {src_stem}: {meta_fidelity}"
        )
    if any(fmt != str(target_format) for fmt in rt_formats):
        raise ValueError(
            f"Expected all channels in format {target_format!r}, got {rt_formats}"
        )

    compression_ratio = (
        float(source_bytes) / float(flac_bytes) if flac_bytes > 0 else 0.0
    )

    return FlacRoundtripResult(
        source_path=str(src_stem),
        output_stem=str(dst_stem),
        n_frames=int(reloaded.signals.values.shape[0]),
        n_channels=int(reloaded.signals.values.shape[1]),
        fs=float(reloaded.metadata.fs),
        channel_names=tuple(
            "" if ch.logical.name is None else ch.logical.name for ch in rt_channels
        ),
        units=orig_units,
        storage_formats=rt_formats,
        data_files=rt_files,
        bit_exact=bit_exact,
        mask_exact=mask_exact,
        write_seconds=write_seconds,
        read_seconds=read_seconds,
        source_bytes=source_bytes,
        flac_bytes=flac_bytes,
        compression_ratio=compression_ratio,
        metadata_exact=meta_fidelity.all_exact,
    )


def benchmark_record_storage_formats(
    source_path: str | Path,
    work_dir: str | Path,
    *,
    gzip_level: int = 6,
    zstd_level: int = 3,
    include_flac_levels: Sequence[float] = (),
) -> list[StorageFormatBenchmarkRow]:
    """Compare WFDB format 516 vs format 16, format 212, gzip, zstd, and FLAC levels."""
    src_stem = Path(source_path)
    if src_stem.suffix == ".hea":
        src_stem = src_stem.with_suffix("")
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    original = wfdb.read_record(src_stem, layout="uniform", kind="digital")
    orig_channels = original.metadata.channels or ()
    if not orig_channels:
        raise ValueError(f"WFDB record has no channel metadata: {src_stem}")
    orig_files = tuple(
        sorted({ch.storage.file_name for ch in orig_channels if ch.storage.file_name})
    )
    source_bytes = _record_disk_bytes(src_stem, orig_files)
    n_frames = int(original.signals.values.shape[0])
    n_channels = int(original.signals.values.shape[1])
    total_samples = max(1, n_frames * n_channels)

    orig_vals = original.signals.values
    orig_mask = np.ma.getmaskarray(orig_vals)
    orig_data = np.asarray(
        orig_vals.data if np.ma.isMaskedArray(orig_vals) else orig_vals
    )

    def _check_exact(rt_rec: wfdb.io.record.Record) -> tuple[bool, bool, bool]:
        rv = rt_rec.signals.values
        rm = np.ma.getmaskarray(rv)
        m_ok = bool(np.array_equal(orig_mask, rm))
        if m_ok:
            rd = np.asarray(rv.data if np.ma.isMaskedArray(rv) else rv)
            b_ok = bool(
                orig_data.shape == rd.shape
                and np.array_equal(orig_data[~orig_mask], rd[~orig_mask])
            )
        else:
            b_ok = False
        meta_ok = verify_wfdb_metadata_fidelity(original, rt_rec).all_exact
        return b_ok, m_ok, meta_ok

    def _make_row(
        codec: str,
        enc_bytes: int,
        b_ok: bool,
        m_ok: bool,
        meta_ok: bool | None,
        w_sec: float,
        warm_r_sec: float,
        cold_r_sec: float,
    ) -> StorageFormatBenchmarkRow:
        ratio = float(source_bytes) / float(enc_bytes) if enc_bytes > 0 else 0.0
        bps = 8.0 * float(enc_bytes) / float(total_samples)
        return StorageFormatBenchmarkRow(
            source_path=str(src_stem),
            codec=codec,
            n_frames=n_frames,
            n_channels=n_channels,
            source_bytes=source_bytes,
            encoded_bytes=enc_bytes,
            compression_ratio=ratio,
            bits_per_sample=bps,
            bit_exact=b_ok,
            mask_exact=m_ok,
            metadata_exact=meta_ok,
            write_seconds=w_sec,
            warm_read_seconds=warm_r_sec,
            cold_read_seconds=cold_r_sec,
        )

    rows: list[StorageFormatBenchmarkRow] = []

    for fmt_name, wfdb_fmt in [
        ("wfdb_16", "16"),
        ("wfdb_212", "212"),
        ("wfdb_flac_516", "516"),
    ]:
        dst = out_dir / f"{src_stem.name}_{fmt_name}"
        t0 = time.perf_counter()
        try:
            wfdb.write_record(dst, original, formats=wfdb_fmt)
            w_sec = time.perf_counter() - t0
        except (ValueError, OverflowError):
            rows.append(
                _make_row(
                    fmt_name,
                    0,
                    False,
                    False,
                    False,
                    float("nan"),
                    float("nan"),
                    float("nan"),
                )
            )
            continue

        t_warm = time.perf_counter()
        rt_warm = wfdb.read_record(dst, layout="uniform", kind="digital")
        warm_sec = time.perf_counter() - t_warm
        b_ok, m_ok, meta_ok = _check_exact(rt_warm)
        rt_files = tuple(
            sorted(
                {
                    ch.storage.file_name
                    for ch in (rt_warm.metadata.channels or ())
                    if ch.storage.file_name
                }
            )
        )
        disk_paths = [dst.with_suffix(".hea")] + [dst.parent / f for f in rt_files]
        enc_bytes = _record_disk_bytes(dst, rt_files)

        drop_file_page_cache(disk_paths)
        t_cold = time.perf_counter()
        _ = wfdb.read_record(dst, layout="uniform", kind="digital")
        cold_sec = time.perf_counter() - t_cold
        rows.append(
            _make_row(
                fmt_name, enc_bytes, b_ok, m_ok, meta_ok, w_sec, warm_sec, cold_sec
            )
        )

    raw_stem = out_dir / f"{src_stem.name}_wfdb_16"
    raw_hea = raw_stem.with_suffix(".hea")
    raw_dat = raw_stem.with_suffix(".dat")
    if not (raw_hea.is_file() and raw_dat.is_file()):
        raise RuntimeError(
            f"WFDB format 16 baseline output missing for {src_stem.name}; "
            "cannot run gzip/zstd/FLAC-level comparisons"
        )
    hea_bytes = raw_hea.read_bytes()
    dat_bytes = raw_dat.read_bytes()
    bundle_payload = len(hea_bytes).to_bytes(4, "little") + hea_bytes + dat_bytes

    gz_path = out_dir / f"{src_stem.name}_fmt16.gz"
    t0 = time.perf_counter()
    gz_path.write_bytes(gzip.compress(bundle_payload, compresslevel=gzip_level))
    w_gz = time.perf_counter() - t0
    t_warm = time.perf_counter()
    dec_gz = gzip.decompress(gz_path.read_bytes())
    warm_gz = time.perf_counter() - t_warm
    drop_file_page_cache([gz_path])
    t_cold = time.perf_counter()
    _ = gzip.decompress(gz_path.read_bytes())
    cold_gz = time.perf_counter() - t_cold
    gz_ok = dec_gz == bundle_payload
    rows.append(
        _make_row(
            f"wfdb_16_gzip_l{gzip_level}",
            gz_path.stat().st_size,
            gz_ok,
            gz_ok,
            gz_ok,
            w_gz,
            warm_gz,
            cold_gz,
        )
    )

    try:
        import zstandard as zstd

        zst_path = out_dir / f"{src_stem.name}_fmt16.zst"
        cctx = zstd.ZstdCompressor(level=zstd_level)
        dctx = zstd.ZstdDecompressor()
        t0 = time.perf_counter()
        zst_path.write_bytes(cctx.compress(bundle_payload))
        w_zst = time.perf_counter() - t0
        t_warm = time.perf_counter()
        dec_zst = dctx.decompress(zst_path.read_bytes())
        warm_zst = time.perf_counter() - t_warm
        drop_file_page_cache([zst_path])
        t_cold = time.perf_counter()
        _ = dctx.decompress(zst_path.read_bytes())
        cold_zst = time.perf_counter() - t_cold
        zst_ok = dec_zst == bundle_payload
        rows.append(
            _make_row(
                f"wfdb_16_zstd_l{zstd_level}",
                zst_path.stat().st_size,
                zst_ok,
                zst_ok,
                zst_ok,
                w_zst,
                warm_zst,
                cold_zst,
            )
        )
    except ImportError:
        pass

    if include_flac_levels:
        import soundfile as sf

        orig_i64 = np.asarray(orig_data, dtype=np.int64)
        valid_vals = orig_i64[~orig_mask]
        fits_i16 = bool(
            valid_vals.size == 0
            or (int(valid_vals.min()) >= -32768 and int(valid_vals.max()) <= 32767)
        )
        sig_i16 = np.clip(orig_i64, -32768, 32767).astype(np.int16)
        if np.any(orig_mask):
            sig_i16 = sig_i16.copy()
            sig_i16[orig_mask] = np.int16(-32768)
        fs_int = max(1, round(float(original.metadata.fs)))
        for lvl in include_flac_levels:
            p0 = out_dir / f"{src_stem.name}_flaclvl_{lvl:.2f}_0.flac"
            p1 = out_dir / f"{src_stem.name}_flaclvl_{lvl:.2f}_1.flac"
            t0 = time.perf_counter()
            sf.write(
                p0,
                sig_i16[:, :8],
                fs_int,
                format="FLAC",
                subtype="PCM_16",
                compression_level=float(lvl),
            )
            chunks = [p0]
            if n_channels > 8:
                sf.write(
                    p1,
                    sig_i16[:, 8:],
                    fs_int,
                    format="FLAC",
                    subtype="PCM_16",
                    compression_level=float(lvl),
                )
                chunks.append(p1)
            w_sf = time.perf_counter() - t0

            def _read_sf(paths: list[Path] = chunks) -> np.ndarray:
                parts = [sf.read(p, dtype="int16", always_2d=True)[0] for p in paths]
                return np.concatenate(parts, axis=1)

            t_warm = time.perf_counter()
            rt_arr = _read_sf()
            warm_sf = time.perf_counter() - t_warm
            drop_file_page_cache(chunks)
            t_cold = time.perf_counter()
            _ = _read_sf()
            cold_sf = time.perf_counter() - t_cold
            rt_i64 = rt_arr.astype(np.int64)
            sf_mask_ok = bool(np.array_equal(rt_i64 == -32768, orig_mask))
            sf_bit_ok = fits_i16 and bool(
                np.array_equal(rt_i64[~orig_mask], orig_i64[~orig_mask])
            )
            enc_sz = len(hea_bytes) + sum(p.stat().st_size for p in chunks)
            rows.append(
                _make_row(
                    f"flac_level_{lvl:.2f}",
                    enc_sz,
                    sf_bit_ok,
                    sf_mask_ok,
                    None,
                    w_sf,
                    warm_sf,
                    cold_sf,
                )
            )

    return rows


__all__ = [
    "CANONICAL_LEAD_LOOKUP",
    "EXPECTED_PHYSICAL_UNIT",
    "LEAD_NAME_ALIASES",
    "ECGSignalRecord",
    "FlacMetadataFidelity",
    "FlacRoundtripResult",
    "SignalQualityReport",
    "StorageFormatBenchmarkRow",
    "benchmark_record_storage_formats",
    "check_signal_quality",
    "drop_file_page_cache",
    "normalize_lead_name",
    "read_ecg_record",
    "reorder_leads",
    "resample_ecg",
    "resolve_lead_indices",
    "roundtrip_flac_516",
    "to_independent_8_leads",
    "validate_millivolt_units",
    "verify_wfdb_metadata_fidelity",
    "write_flac_516_signals",
]
