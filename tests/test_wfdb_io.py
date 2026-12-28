"""Unit tests for canonical WFDB v7 I/O, lead reordering, resampling, and FLAC 516."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import wfdb

from ecg_shift.constants import CANONICAL_12_LEADS, INDEPENDENT_8_LEADS
from ecg_shift.data.wfdb_io import (
    check_signal_quality,
    normalize_lead_name,
    read_ecg_record,
    reorder_leads,
    resample_ecg,
    resolve_lead_indices,
    roundtrip_flac_516,
    to_independent_8_leads,
    validate_millivolt_units,
    write_flac_516_signals,
)


def _write_synthetic_record(
    stem: Path,
    *,
    channel_names: list[str],
    units: list[str] | None = None,
    fs: int = 500,
    n_samples: int = 5000,
    fmt: str = "16",
    d_signal: np.ndarray | None = None,
) -> np.ndarray:
    """Create a synthetic WFDB record where each lead has a distinct constant level."""
    n_channels = len(channel_names)
    if units is None:
        units = ["mV"] * n_channels
    if d_signal is None:
        # Distinct integer code per channel so any lead permutation is obvious.
        d_signal = np.zeros((n_samples, n_channels), dtype=np.int16)
        for ch_idx in range(n_channels):
            d_signal[:, ch_idx] = (ch_idx + 1) * 100

    wfdb.write_signals(
        stem,
        d_signal,
        fs=fs,
        kind="digital",
        formats=fmt,
        channel_names=channel_names,
        units=units,
        adc_gain=[1000.0] * n_channels,
        baseline=[0] * n_channels,
        missing="none",
    )
    return d_signal


def test_normalize_lead_name_aliases() -> None:
    """Normalize uppercase, mixed-case, and prefixed lead names."""
    assert normalize_lead_name("AVR") == "aVR"
    assert normalize_lead_name("AVL") == "aVL"
    assert normalize_lead_name("AVF") == "aVF"
    assert normalize_lead_name("  avf ") == "aVF"
    assert normalize_lead_name("Lead_II") == "II"
    assert normalize_lead_name("lead-v6") == "V6"
    assert normalize_lead_name("v1") == "V1"
    assert normalize_lead_name(None) == ""
    # Unknown auxiliary channels stay untouched (stripped) rather than guessing.
    assert normalize_lead_name(" RESP ") == "RESP"


def test_reorder_swapped_avl_avf_and_uppercase_aliases(tmp_path: Path) -> None:
    """Reorder MIMIC-style swapped aVF/aVL and PTB-XL uppercase AVR/AVL/AVF aliases."""
    # Source order swaps aVL and aVF, reverses precordials, and uses uppercase aliases.
    scrambled_names = [
        "II",
        "I",
        "III",
        "AVR",
        "AVF",
        "AVL",
        "v6",
        "V5",
        "v4",
        "V3",
        "V2",
        "v1",
    ]
    stem = tmp_path / "scrambled_record"
    d_signal = _write_synthetic_record(
        stem, channel_names=scrambled_names, fs=500, n_samples=500
    )

    rec = read_ecg_record(stem, target_leads=CANONICAL_12_LEADS)
    assert rec.lead_names == CANONICAL_12_LEADS
    assert rec.units == ("mV",) * 12
    assert rec.source_lead_order == tuple(scrambled_names)
    assert rec.signal.shape == (12, 500)
    assert rec.signal.dtype == np.float32

    # Check every canonical lead carries the exact physical mV value of its source col.
    expected_mV = {
        normalize_lead_name(name): d_signal[0, idx] / 1000.0
        for idx, name in enumerate(scrambled_names)
    }
    for out_idx, lead in enumerate(CANONICAL_12_LEADS):
        np.testing.assert_allclose(rec.signal[out_idx], expected_mV[lead], atol=1e-6)

    # Explicitly confirm aVL != aVF and both landed in their canonical slots.
    avl_idx = CANONICAL_12_LEADS.index("aVL")
    avf_idx = CANONICAL_12_LEADS.index("aVF")
    assert rec.signal[avl_idx, 0] == pytest.approx(0.6)
    assert rec.signal[avf_idx, 0] == pytest.approx(0.5)


def test_missing_lead_raises_value_error(tmp_path: Path) -> None:
    """Reject records missing any requested canonical lead."""
    incomplete_leads = [lead for lead in CANONICAL_12_LEADS if lead != "V6"]
    stem = tmp_path / "missing_v6"
    _write_synthetic_record(stem, channel_names=incomplete_leads, n_samples=200)

    with pytest.raises(ValueError, match="Missing required ECG lead.*V6"):
        read_ecg_record(stem, target_leads=CANONICAL_12_LEADS)

    arr = np.zeros((100, len(incomplete_leads)), dtype=np.float32)
    with pytest.raises(ValueError, match="V6"):
        reorder_leads(arr, incomplete_leads, CANONICAL_12_LEADS)


def test_duplicate_aliased_lead_raises_value_error() -> None:
    """Reject ambiguous duplicate leads after alias normalization."""
    dup_names = [
        "I",
        "II",
        "III",
        "aVR",
        "aVL",
        "AVL",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
    ]
    with pytest.raises(ValueError, match="Duplicate canonical lead names.*aVL"):
        resolve_lead_indices(dup_names, CANONICAL_12_LEADS)


def test_non_mv_units_rejected(tmp_path: Path) -> None:
    """Reject records where any selected channel is not in physical mV units."""
    bad_units = ["mV"] * 11 + ["uV"]
    stem = tmp_path / "bad_units_uv"
    _write_synthetic_record(
        stem,
        channel_names=list(CANONICAL_12_LEADS),
        units=bad_units,
        n_samples=200,
    )

    with pytest.raises(ValueError, match="Expected physical unit 'mV'.*V6='uV'"):
        read_ecg_record(stem, target_leads=CANONICAL_12_LEADS)

    with pytest.raises(ValueError, match="invalid units"):
        validate_millivolt_units(["mV", "V"], ["I", "II"])

    with pytest.raises(ValueError, match="invalid units"):
        validate_millivolt_units(["mV", None], ["I", "II"])

    with pytest.raises(ValueError, match="Expected physical unit 'mV'"):
        write_flac_516_signals(
            tmp_path / "should_not_write",
            np.zeros((100, 2), dtype=np.int16),
            fs=250,
            channel_names=["I", "II"],
            units=["mV", "uV"],
            adc_gain=[1000.0, 1000.0],
            baseline=[0, 0],
        )
    assert not (tmp_path / "should_not_write.hea").exists()


def test_extract_independent_8_leads_by_name_with_extra_channel(
    tmp_path: Path,
) -> None:
    """Extract exact 8 independent leads in canonical order ignoring extra channels."""
    # Include an auxiliary channel and reverse order to ensure name-based selection.
    source_names = [
        "RESP",
        "V6",
        "V5",
        "V4",
        "V3",
        "V2",
        "V1",
        "aVF",
        "aVL",
        "aVR",
        "III",
        "II",
        "I",
    ]
    source_units = ["L/min"] + ["mV"] * 12
    stem = tmp_path / "with_aux_channel"
    d_signal = _write_synthetic_record(
        stem,
        channel_names=source_names,
        units=source_units,
        fs=500,
        n_samples=5000,
    )

    # Reading canonical 12 ignores RESP's non-mV unit since RESP is not selected.
    rec_12 = read_ecg_record(stem, target_leads=CANONICAL_12_LEADS)
    rec_8 = to_independent_8_leads(rec_12, target_fs=250)

    assert rec_8.lead_names == INDEPENDENT_8_LEADS
    assert rec_8.fs == 250.0
    assert rec_8.signal.shape == (8, 2500)
    assert rec_8.units == ("mV",) * 8

    expected_mV = {
        name: d_signal[0, idx] / 1000.0 for idx, name in enumerate(source_names)
    }
    for out_idx, lead in enumerate(INDEPENDENT_8_LEADS):
        # padtype="line" preserves constant DC across full [0:2500] including edges.
        np.testing.assert_allclose(rec_8.signal[out_idx], expected_mV[lead], atol=1e-5)


def test_resample_500hz_to_250hz_preserves_band_and_attenuates_aliasing() -> None:
    """Verify resample_poly downsamples 500 Hz -> 250 Hz cleanly and rejects NaN."""
    orig_fs = 500.0
    duration_s = 10.0
    t_500 = np.arange(int(orig_fs * duration_s)) / orig_fs
    t_250 = np.arange(int(250.0 * duration_s)) / 250.0

    # Lead 0: clean 5 Hz ECG-band sine wave; Lead 1: 180 Hz out-of-band component.
    clean_5hz = np.sin(2.0 * np.pi * 5.0 * t_500)
    high_180hz = np.sin(2.0 * np.pi * 180.0 * t_500)
    sig_500 = np.stack([clean_5hz, high_180hz], axis=0).astype(np.float32)

    sig_250 = resample_ecg(sig_500, orig_fs=500.0, target_fs=250.0)
    assert sig_250.shape == (2, 2500)
    assert sig_250.dtype == np.float32

    expected_5hz = np.sin(2.0 * np.pi * 5.0 * t_250)
    interior = slice(100, -100)
    corr = float(np.corrcoef(sig_250[0, interior], expected_5hz[interior])[0, 1])
    assert corr > 0.9999
    assert float(np.max(np.abs(sig_250[0, interior] - expected_5hz[interior]))) < 1e-3

    # 180 Hz is above the 125 Hz Nyquist of 250 Hz and must be strongly attenuated.
    rms_180_in = float(np.sqrt(np.mean(sig_500[1, interior] ** 2)))
    rms_180_out = float(np.sqrt(np.mean(sig_250[1, interior] ** 2)))
    assert rms_180_out < 0.01 * rms_180_in

    # 400 Hz -> 250 Hz (CODE-15% ratio 5/8) yields exact 2500 samples for 10s.
    sig_400 = np.zeros((8, 4000), dtype=np.float32)
    assert resample_ecg(sig_400, orig_fs=400.0, target_fs=250.0).shape == (8, 2500)

    # NaN / Inf / masked / empty / invalid fs must fail explicitly.
    bad_nan = sig_500.copy()
    bad_nan[0, 10] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        resample_ecg(bad_nan, orig_fs=500.0, target_fs=250.0)

    masked_sig = np.ma.array(sig_500.copy(), mask=np.zeros_like(sig_500, dtype=bool))
    masked_sig.mask[0, 5] = True
    with pytest.raises(ValueError, match="MaskedArray"):
        resample_ecg(masked_sig, orig_fs=500.0, target_fs=250.0)

    with pytest.raises(ValueError, match="empty"):
        resample_ecg(np.zeros((8, 0), dtype=np.float32), orig_fs=500.0, target_fs=250.0)

    for bad_fs in (0.0, -250.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and positive"):
            resample_ecg(sig_500, orig_fs=bad_fs, target_fs=250.0)


def test_reorder_leads_preserves_masked_array() -> None:
    """Ensure MaskedArray missing positions survive lead reordering."""
    data = np.arange(24, dtype=np.int16).reshape(2, 12)
    mask = np.zeros_like(data, dtype=bool)
    mask[1, 4] = True  # source col 4 is aVF
    masked = np.ma.array(data, mask=mask)
    mimic_order = [
        "I",
        "II",
        "III",
        "aVR",
        "aVF",
        "aVL",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
    ]
    reordered, names = reorder_leads(masked, mimic_order, CANONICAL_12_LEADS)
    assert names == CANONICAL_12_LEADS
    assert np.ma.isMaskedArray(reordered)
    avf_canonical = CANONICAL_12_LEADS.index("aVF")
    avl_canonical = CANONICAL_12_LEADS.index("aVL")
    assert bool(reordered.mask[1, avf_canonical]) is True
    assert bool(reordered.mask[1, avl_canonical]) is False


def test_flac_516_roundtrip_bit_exact_and_missing_mask(tmp_path: Path) -> None:
    """Verify bit-exact FLAC 516 roundtrip for 12-lead ECG and masked missing data."""
    rng = np.random.default_rng(7)
    n_samples = 5000
    n_leads = len(CANONICAL_12_LEADS)

    # Simulate realistic smooth ECG-like digital waveforms plus boundary values.
    t = np.linspace(0.0, 10.0, n_samples, endpoint=False)
    base_wave = (800.0 * np.sin(2.0 * np.pi * 1.2 * t)).astype(np.int16)
    noise = rng.integers(-25, 26, size=(n_samples, n_leads), dtype=np.int16)
    d_signal = (base_wave[:, None] + noise).astype(np.int16)
    d_signal[0, :] = -32767
    d_signal[1, :] = 32767

    src_stem = tmp_path / "src_fmt16"
    _write_synthetic_record(
        src_stem,
        channel_names=list(CANONICAL_12_LEADS),
        fs=500,
        n_samples=n_samples,
        fmt="16",
        d_signal=d_signal,
    )

    dst_stem = tmp_path / "dst_flac516"
    result = roundtrip_flac_516(src_stem, dst_stem)

    assert result.bit_exact is True
    assert result.mask_exact is True
    assert result.n_frames == n_samples
    assert result.n_channels == 12
    assert result.fs == 500.0
    assert result.storage_formats == ("516",) * 12
    assert result.data_files == ("dst_flac516_0.dat", "dst_flac516_1.dat")
    assert result.source_bytes > 0
    assert result.flac_bytes > 0
    assert result.compression_ratio > 1.0

    # Also test masked missing digital samples (-32768 sentinel in WFDB).
    masked_vals = np.ma.array(d_signal.copy(), mask=np.zeros_like(d_signal, dtype=bool))
    masked_vals.mask[100:110, 3] = True
    src_masked = tmp_path / "src_masked"
    wfdb.write_signals(
        src_masked,
        masked_vals,
        fs=500,
        kind="digital",
        formats="16",
        channel_names=list(CANONICAL_12_LEADS),
        units=["mV"] * n_leads,
        adc_gain=[1000.0] * n_leads,
        baseline=[0] * n_leads,
    )

    res_masked = roundtrip_flac_516(src_masked, tmp_path / "dst_masked_516")
    assert res_masked.bit_exact is True
    assert res_masked.mask_exact is True

    # Reject in-place roundtrip that would overwrite the source header.
    with pytest.raises(ValueError, match="in-place overwrite"):
        roundtrip_flac_516(src_stem, src_stem)


def test_check_signal_quality_flags_zero_leads_nan_and_masked() -> None:
    """Detect clean signals, JS11400-style zeroed precordials, NaN, and masks."""
    rng = np.random.default_rng(123)
    clean = rng.normal(0.0, 0.2, size=(12, 2500)).astype(np.float32)

    ok_report = check_signal_quality(clean, CANONICAL_12_LEADS)
    assert ok_report.is_valid is True
    assert ok_report.non_finite_leads == ()
    assert ok_report.flat_or_zero_leads == ()
    assert ok_report.nan_count == 0
    assert ok_report.inf_count == 0
    assert ok_report.masked_count == 0

    # Simulate JS11400 (Ningbo) with V1 through V6 identically zero.
    zero_precordials = clean.copy()
    zero_precordials[6:, :] = 0.0
    zero_report = check_signal_quality(zero_precordials, CANONICAL_12_LEADS)
    assert zero_report.is_valid is False
    assert zero_report.flat_or_zero_leads == ("V1", "V2", "V3", "V4", "V5", "V6")
    assert zero_report.non_finite_leads == ()

    # Simulate MIMIC-IV-ECG NaN sample and Inf sample.
    bad_nf = clean.copy()
    bad_nf[1, 10] = np.nan
    bad_nf[2, 20] = np.inf
    nf_report = check_signal_quality(bad_nf, CANONICAL_12_LEADS)
    assert nf_report.is_valid is False
    assert nf_report.non_finite_leads == ("II", "III")
    assert nf_report.nan_count == 1
    assert nf_report.inf_count == 1

    # Masked array with finite missing samples: masked_count and nan_count stay disjoint.
    mask = np.zeros_like(clean, dtype=bool)
    mask[0, 0:5] = True
    masked_report = check_signal_quality(
        np.ma.array(clean, mask=mask), CANONICAL_12_LEADS
    )
    assert masked_report.is_valid is False
    assert masked_report.masked_count == 5
    assert masked_report.nan_count == 0
    assert masked_report.inf_count == 0
    assert masked_report.non_finite_leads == ("I",)
    assert masked_report.flat_or_zero_leads == ()

    # Lead with 1 NaN and remaining samples all zero must flag BOTH non-finite and flat.
    nan_plus_zero = clean.copy()
    nan_plus_zero[3, :] = 0.0
    nan_plus_zero[3, 0] = np.nan
    both_report = check_signal_quality(nan_plus_zero, CANONICAL_12_LEADS)
    assert both_report.is_valid is False
    assert both_report.non_finite_leads == ("aVR",)
    assert both_report.flat_or_zero_leads == ("aVR",)

    # Exact constant 0.3 with flatline_std_eps=0.0 must still be flagged (rounding safe).
    const_03 = clean.astype(np.float64)
    const_03[4, :] = 0.3
    const_report = check_signal_quality(
        const_03, CANONICAL_12_LEADS, flatline_std_eps=0.0
    )
    assert const_report.is_valid is False
    assert const_report.flat_or_zero_leads == ("aVL",)

    with pytest.raises(ValueError, match="zero channels"):
        check_signal_quality(np.zeros((0, 10), dtype=np.float32), ())
    with pytest.raises(ValueError, match="at least 2 samples"):
        check_signal_quality(np.zeros((12, 1), dtype=np.float32), CANONICAL_12_LEADS)
    with pytest.raises(ValueError, match="at least 2 samples"):
        check_signal_quality(np.zeros((12, 0), dtype=np.float32), CANONICAL_12_LEADS)
