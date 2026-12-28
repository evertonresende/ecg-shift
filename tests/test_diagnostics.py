"""Unit and negative tests for Welch PSD, xqrs HR audit, FLAC summary, and plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg_shift.constants import CANONICAL_12_LEADS
from ecg_shift.evaluation import (
    compute_welch_psd_spectrum,
    estimate_hr_xqrs,
    evaluate_xqrs_vs_mimic_rr,
    plot_flac_benchmark,
    plot_welch_psd_by_site,
    plot_xqrs_hr_audit,
    summarize_flac_benchmark,
    summarize_hr_by_rhythm_label,
    summarize_psd_by_site,
)


def _synthetic_ecg_train(bpm: float, fs: int = 500, seconds: int = 10) -> np.ndarray:
    """Create a 12-lead synthetic QRS pulse train at the requested heart rate."""
    t = np.arange(fs * seconds) / float(fs)
    period = 60.0 / bpm
    lead = np.zeros_like(t)
    for beat_t in np.arange(0.4, seconds - 0.2, period):
        lead += 1.4 * np.exp(-0.5 * ((t - beat_t) / 0.014) ** 2)
    return np.tile(lead[None, :], (12, 1)).astype(np.float32)


def test_welch_psd_detects_50hz_and_60hz_mains_peaks() -> None:
    """Detect narrowband 50 Hz and 60 Hz powerline peaks cleanly."""
    rng = np.random.default_rng(0)
    fs = 500.0
    t = np.arange(5000) / fs
    base = rng.normal(0.0, 0.05, size=(12, 5000))

    sig_50 = base + 0.3 * np.sin(2.0 * np.pi * 50.0 * t)[None, :]
    sig_60 = base + 0.3 * np.sin(2.0 * np.pi * 60.0 * t)[None, :]

    freqs50, psd50, m50 = compute_welch_psd_spectrum(sig_50, fs)
    _freqs60, _psd60, m60 = compute_welch_psd_spectrum(sig_60, fs)

    assert freqs50.shape == (1001,)
    assert psd50.shape == (1001,)
    assert m50.ratio_50hz > 20.0 and m50.ratio_60hz < 5.0
    assert m60.ratio_60hz > 20.0 and m60.ratio_50hz < 5.0

    # Zero/flatline signal must yield NaN peak/notch ratios (not 0.0 false notch).
    _, _, m_zero = compute_welch_psd_spectrum(np.zeros((12, 5000)), fs)
    assert np.isnan(m_zero.notch_50hz) and np.isnan(m_zero.notch_60hz)

    bad = sig_50.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_welch_psd_spectrum(bad, fs)


def test_estimate_hr_xqrs_accuracy_and_lead_fallback() -> None:
    """Recover bradycardia, normal, and tachycardia rates and fall back from flat II."""
    for target_bpm in (48.0, 72.0, 120.0):
        sig = _synthetic_ecg_train(target_bpm)
        res = estimate_hr_xqrs(sig, CANONICAL_12_LEADS, fs=500.0)
        assert res.status == "ok"
        assert res.lead_used == "II"
        assert res.hr_bpm is not None
        assert abs(res.hr_bpm - target_bpm) < 2.0

    # Flatline lead II must fall back to V5 by channel name.
    sig_fb = _synthetic_ecg_train(75.0)
    sig_fb[CANONICAL_12_LEADS.index("II"), :] = 0.0
    res_fb = estimate_hr_xqrs(sig_fb, CANONICAL_12_LEADS, fs=500.0)
    assert res_fb.status == "ok"
    assert res_fb.lead_used == "V5"
    assert res_fb.hr_bpm is not None and abs(res_fb.hr_bpm - 75.0) < 2.0

    # All-zero ECG returns explicit no_valid_lead status; short signal returns cleanly.
    res_zero = estimate_hr_xqrs(
        np.zeros((12, 5000), dtype=np.float32), CANONICAL_12_LEADS, fs=500.0
    )
    assert res_zero.status == "no_valid_lead"
    assert res_zero.hr_bpm is None

    res_short = estimate_hr_xqrs(
        np.ones((12, 50), dtype=np.float32) * np.arange(50)[None, :],
        CANONICAL_12_LEADS,
        fs=500.0,
    )
    assert res_short.status == "xqrs_error" and res_short.hr_bpm is None


def test_evaluate_xqrs_vs_mimic_rr_and_rhythm_summary() -> None:
    """Strip MIMIC RR sentinels before computing xqrs agreement metrics."""
    df_mimic = pd.DataFrame(
        [
            {"xqrs_rr_ms": 1000.0, "raw_mimic_rr_ms": 1005},
            {"xqrs_rr_ms": 800.0, "raw_mimic_rr_ms": 795},
            {"xqrs_rr_ms": 600.0, "raw_mimic_rr_ms": 600},
            {"xqrs_rr_ms": 850.0, "raw_mimic_rr_ms": 29999},  # sentinel
            {"xqrs_rr_ms": 900.0, "raw_mimic_rr_ms": 65535},  # sentinel
            {"xqrs_rr_ms": 0.0, "raw_mimic_rr_ms": 800},  # invalid zero xqrs_rr
            {"xqrs_rr_ms": -50.0, "raw_mimic_rr_ms": 800},  # invalid negative
        ]
    )
    summary = evaluate_xqrs_vs_mimic_rr(df_mimic)
    assert int(summary.loc[0, "n_paired"]) == 3
    assert int(summary.loc[0, "n_xqrs_valid"]) == 5
    assert int(summary.loc[0, "n_mimic_rr_removed_sentinel_or_na"]) == 2
    assert float(summary.loc[0, "pct_within_5bpm"]) == 100.0
    assert float(summary.loc[0, "pearson_r_hr"]) > 0.999

    rhythm_df = pd.DataFrame(
        [
            {
                "site": "PTB-XL",
                "xqrs_hr_bpm": 52.0,
                "SB": 1,
                "NSR": 0,
                "STach": 0,
                "AF": 0,
            },
            {
                "site": "PTB-XL",
                "xqrs_hr_bpm": 56.0,
                "SB": 1,
                "NSR": 0,
                "STach": 0,
                "AF": 0,
            },
            {
                "site": "PTB-XL",
                "xqrs_hr_bpm": 115.0,
                "SB": 0,
                "NSR": 0,
                "STach": 1,
                "AF": 0,
            },
        ]
    )
    r_sum = summarize_hr_by_rhythm_label(rhythm_df)
    sb_row = r_sum[r_sum["label"] == "SB"].iloc[0]
    assert float(sb_row["pct_lt_60bpm"]) == 100.0


def test_summaries_and_figure_generation(tmp_path: Path) -> None:
    """Verify FLAC/PSD aggregations and render all three Phase 1 PNG figures."""
    flac_df = pd.DataFrame(
        [
            {
                "dataset": "PTB-XL",
                "bit_exact": True,
                "mask_exact": True,
                "source_bytes": 120000,
                "flac_bytes": 40000,
                "compression_ratio": 3.0,
                "write_seconds": 0.01,
                "read_seconds": 0.005,
            },
            {
                "dataset": "MIMIC-IV-ECG",
                "bit_exact": True,
                "mask_exact": True,
                "source_bytes": 120000,
                "flac_bytes": 30000,
                "compression_ratio": 4.0,
                "write_seconds": 0.01,
                "read_seconds": 0.005,
            },
        ]
    )
    flac_sum = summarize_flac_benchmark(flac_df)
    assert list(flac_sum["bit_exact_pct"]) == [100.0, 100.0]

    psd_df = pd.DataFrame(
        [
            {
                "site": "PTB-XL",
                "ratio_50hz": 4.5,
                "ratio_60hz": 1.2,
                "notch_50hz": 0.6,
                "notch_60hz": 0.7,
                "frac_0_0p5": 0.03,
                "frac_0p5_40": 0.96,
                "ratio_70_150_to_ecg": 0.001,
                "ratio_150_250_to_ecg": 0.0001,
            }
        ]
    )
    psd_sum = summarize_psd_by_site(psd_df)
    assert float(psd_sum.loc[0, "pct_50hz_gt3"]) == 100.0

    freqs = np.linspace(0.0, 250.0, 1001)
    p1 = plot_welch_psd_by_site(
        freqs, {"PTB-XL": np.full(1001, 1e-4)}, tmp_path / "psd.png"
    )
    p2 = plot_flac_benchmark(flac_df, flac_sum, tmp_path / "flac.png")
    p3 = plot_xqrs_hr_audit(
        pd.DataFrame({"mimic_hr_bpm": [60.0, 80.0], "xqrs_hr_bpm": [61.0, 79.0]}),
        pd.DataFrame(
            [
                {
                    "site": "PTB-XL",
                    "label": "SB",
                    "median_bpm": 54.0,
                    "p25_bpm": 50.0,
                    "p75_bpm": 58.0,
                }
            ]
        ),
        tmp_path / "xqrs.png",
    )
    for fig_path in (p1, p2, p3):
        assert fig_path.is_file() and fig_path.stat().st_size > 5000
