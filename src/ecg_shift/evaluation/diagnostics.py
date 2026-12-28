"""Phase 1 signal diagnostics: Welch PSD, xqrs heart rate audit, and FLAC 516 summary."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import wfdb.processing as wp
from scipy.signal import welch
from scipy.stats import pearsonr, spearmanr

from ecg_shift.cohort.labels import (
    MAX_PLAUSIBLE_RR_MS,
    MIN_PLAUSIBLE_RR_MS,
    sanitize_mimic_rr_interval,
)
from ecg_shift.data.wfdb_io import normalize_lead_name

DEFAULT_XQRS_LEAD_PRIORITY: tuple[str, ...] = ("II", "V5", "I", "V2", "V6")


@dataclass(frozen=True)
class PsdRecordMetrics:
    """Spectral summary for one multi-lead ECG record."""

    ratio_50hz: float
    ratio_60hz: float
    notch_50hz: float
    notch_60hz: float
    frac_0_0p5: float
    frac_0p5_40: float
    frac_40_70: float
    frac_70_150: float
    frac_150_250: float
    ratio_70_150_to_ecg: float
    ratio_150_250_to_ecg: float


@dataclass(frozen=True)
class XqrsHeartRateResult:
    """Heart rate estimate produced by wfdb.processing.xqrs_detect."""

    lead_used: str | None
    n_peaks: int
    n_valid_rr: int
    median_rr_ms: float | None
    iqr_rr_ms: float | None
    hr_bpm: float | None
    status: str


def compute_welch_psd_spectrum(
    signal_ct: np.ndarray,
    fs: float,
    *,
    window_seconds: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, PsdRecordMetrics]:
    """Compute lead-averaged Welch PSD curve and band/mains metrics for (C, T)."""
    if signal_ct.ndim != 2 or signal_ct.shape[0] == 0 or signal_ct.shape[1] < 16:
        raise ValueError(
            f"Expected 2D (C, T) signal with C>=1 and T>=16, got {signal_ct.shape}"
        )
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"fs must be finite and positive, got {fs}")
    if not np.isfinite(signal_ct).all():
        raise ValueError("Cannot compute Welch PSD on signal containing NaN or Inf")

    nperseg = min(signal_ct.shape[1], max(16, round(fs * window_seconds)))
    freqs, psd = welch(
        signal_ct.astype(np.float64, copy=False),
        fs=fs,
        nperseg=nperseg,
        axis=-1,
    )
    mean_psd = np.mean(psd, axis=0)

    def band_power(f_lo: float, f_hi: float) -> float:
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if int(mask.sum()) < 2:
            return 0.0
        return float(np.trapezoid(mean_psd[mask], freqs[mask]))

    def peak_and_notch(f0: float) -> tuple[float, float]:
        if f0 + 5.0 > fs / 2.0:
            return float("nan"), float("nan")
        sig_mask = (freqs >= f0 - 1.0) & (freqs <= f0 + 1.0)
        flank_mask = ((freqs >= f0 - 5.0) & (freqs <= f0 - 2.0)) | (
            (freqs >= f0 + 2.0) & (freqs <= f0 + 5.0)
        )
        if not np.any(sig_mask) or not np.any(flank_mask):
            return float("nan"), float("nan")
        flank_med = float(np.median(mean_psd[flank_mask]))
        if not math.isfinite(flank_med) or flank_med <= 1e-18:
            return float("nan"), float("nan")
        peak = float(np.max(mean_psd[sig_mask])) / flank_med
        trough = float(np.min(mean_psd[sig_mask])) / flank_med
        return peak, trough

    r50, n50 = peak_and_notch(50.0)
    r60, n60 = peak_and_notch(60.0)

    nyq = fs / 2.0
    p_total = band_power(0.0, nyq)
    p_vlow = band_power(0.0, 0.5)
    p_ecg = band_power(0.5, min(40.0, nyq))
    p_40_70 = band_power(40.0, min(70.0, nyq))
    p_70_150 = band_power(70.0, min(150.0, nyq))
    p_150_250 = band_power(150.0, min(250.0, nyq))

    denom_total = p_total if p_total > 1e-18 else float("nan")
    denom_ecg = p_ecg if p_ecg > 1e-18 else float("nan")

    metrics = PsdRecordMetrics(
        ratio_50hz=r50,
        ratio_60hz=r60,
        notch_50hz=n50,
        notch_60hz=n60,
        frac_0_0p5=p_vlow / denom_total,
        frac_0p5_40=p_ecg / denom_total,
        frac_40_70=p_40_70 / denom_total,
        frac_70_150=p_70_150 / denom_total,
        frac_150_250=p_150_250 / denom_total,
        ratio_70_150_to_ecg=p_70_150 / denom_ecg,
        ratio_150_250_to_ecg=p_150_250 / denom_ecg,
    )
    return freqs, mean_psd, metrics


def estimate_hr_xqrs(
    signal_ct: np.ndarray,
    lead_names: Sequence[str],
    fs: float,
    *,
    preferred_leads: Sequence[str] = DEFAULT_XQRS_LEAD_PRIORITY,
    flatline_std_eps: float = 1e-4,
) -> XqrsHeartRateResult:
    """Estimate heart rate in bpm using wfdb.processing.xqrs_detect by lead name."""
    if signal_ct.ndim != 2 or signal_ct.shape[0] != len(lead_names):
        raise ValueError(
            f"Signal shape {signal_ct.shape} inconsistent with "
            f"{len(lead_names)} lead names"
        )
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"fs must be finite and positive, got {fs}")
    if signal_ct.shape[1] < 2:
        return XqrsHeartRateResult(
            lead_used=None,
            n_peaks=0,
            n_valid_rr=0,
            median_rr_ms=None,
            iqr_rr_ms=None,
            hr_bpm=None,
            status="signal_too_short",
        )

    idx_by_lead = {normalize_lead_name(name): i for i, name in enumerate(lead_names)}
    candidates: list[tuple[str, np.ndarray]] = []
    for candidate in preferred_leads:
        norm = normalize_lead_name(candidate)
        idx = idx_by_lead.get(norm)
        if idx is None:
            continue
        row = np.asarray(signal_ct[idx], dtype=np.float64)
        if not np.isfinite(row).all():
            continue
        if float(row.min()) == float(row.max()):
            continue
        std_val = float(np.std(row - row[0]))
        if not math.isfinite(std_val) or std_val <= flatline_std_eps:
            continue
        candidates.append((norm, row))

    if not candidates:
        return XqrsHeartRateResult(
            lead_used=None,
            n_peaks=0,
            n_valid_rr=0,
            median_rr_ms=None,
            iqr_rr_ms=None,
            hr_bpm=None,
            status="no_valid_lead",
        )

    last_status = "xqrs_error"
    last_lead: str | None = None
    last_peaks = 0
    for chosen_lead, chosen_sig in candidates:
        last_lead = chosen_lead
        try:
            peaks = wp.xqrs_detect(chosen_sig, fs=float(fs), verbose=False)
        except (ValueError, RuntimeError):
            last_status = "xqrs_error"
            continue

        peaks_arr = np.asarray(peaks, dtype=np.int64)
        last_peaks = int(peaks_arr.size)
        if peaks_arr.size < 2:
            last_status = "insufficient_peaks"
            continue

        rr_ms = np.diff(peaks_arr) * (1000.0 / float(fs))
        valid_rr = rr_ms[
            (rr_ms >= MIN_PLAUSIBLE_RR_MS) & (rr_ms <= MAX_PLAUSIBLE_RR_MS)
        ]
        if valid_rr.size == 0:
            last_status = "no_plausible_rr"
            continue

        median_rr = float(np.median(valid_rr))
        iqr_rr = float(np.percentile(valid_rr, 75) - np.percentile(valid_rr, 25))
        return XqrsHeartRateResult(
            lead_used=chosen_lead,
            n_peaks=int(peaks_arr.size),
            n_valid_rr=int(valid_rr.size),
            median_rr_ms=median_rr,
            iqr_rr_ms=iqr_rr,
            hr_bpm=60000.0 / median_rr,
            status="ok",
        )

    return XqrsHeartRateResult(
        lead_used=last_lead,
        n_peaks=last_peaks,
        n_valid_rr=0,
        median_rr_ms=None,
        iqr_rr_ms=None,
        hr_bpm=None,
        status=last_status,
    )


def evaluate_xqrs_vs_mimic_rr(df: pd.DataFrame) -> pd.DataFrame:
    """Validate xqrs median RR/HR against sanitized MIMIC-IV-ECG rr_interval."""
    required = {"xqrs_rr_ms", "raw_mimic_rr_ms"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {sorted(missing)}")

    sanitized_rr = df["raw_mimic_rr_ms"].map(sanitize_mimic_rr_interval)
    xqrs_rr = pd.to_numeric(df["xqrs_rr_ms"], errors="coerce")
    xqrs_valid = xqrs_rr.notna() & np.isfinite(xqrs_rr) & (xqrs_rr > 0.0)

    n_total = len(df)
    n_mimic_valid = int(sanitized_rr.notna().sum())
    n_mimic_removed = n_total - n_mimic_valid
    n_xqrs_valid = int(xqrs_valid.sum())

    both = sanitized_rr.notna() & xqrs_valid
    n_paired = int(both.sum())
    if n_paired < 2:
        raise ValueError(
            f"Need at least 2 valid paired RR observations, got {n_paired}"
        )

    ref_rr = sanitized_rr[both].to_numpy(dtype=np.float64)
    est_rr = xqrs_rr[both].to_numpy(dtype=np.float64)
    ref_hr = 60000.0 / ref_rr
    est_hr = 60000.0 / est_rr

    abs_err_ms = np.abs(est_rr - ref_rr)
    abs_err_bpm = np.abs(est_hr - ref_hr)
    pearson_r = float(pearsonr(ref_hr, est_hr).statistic)
    spearman_rho = float(spearmanr(ref_hr, est_hr).statistic)

    return pd.DataFrame(
        [
            {
                "n_total": n_total,
                "n_mimic_rr_valid": n_mimic_valid,
                "n_mimic_rr_removed_sentinel_or_na": n_mimic_removed,
                "n_xqrs_valid": n_xqrs_valid,
                "n_paired": n_paired,
                "rr_mae_ms": round(float(np.mean(abs_err_ms)), 2),
                "rr_median_ae_ms": round(float(np.median(abs_err_ms)), 2),
                "hr_mae_bpm": round(float(np.mean(abs_err_bpm)), 2),
                "hr_median_ae_bpm": round(float(np.median(abs_err_bpm)), 2),
                "hr_bias_bpm": round(float(np.mean(est_hr - ref_hr)), 2),
                "pct_within_5bpm": round(100.0 * float(np.mean(abs_err_bpm <= 5.0)), 2),
                "pct_within_10bpm": round(
                    100.0 * float(np.mean(abs_err_bpm <= 10.0)), 2
                ),
                "pearson_r_hr": round(pearson_r, 4),
                "spearman_rho_hr": round(spearman_rho, 4),
            }
        ]
    )


def summarize_hr_by_rhythm_label(
    df: pd.DataFrame,
    *,
    rhythm_cols: Sequence[str] = ("SB", "NSR", "STach", "AF"),
) -> pd.DataFrame:
    """Summarize xqrs heart rate distributions per site and rhythm label."""
    required = {"site", "xqrs_hr_bpm"} | set(rhythm_cols)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing columns: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    for site, site_df in df.groupby("site", sort=True):
        hr_all = pd.to_numeric(site_df["xqrs_hr_bpm"], errors="coerce")
        for col in rhythm_cols:
            col_vals = pd.to_numeric(site_df[col], errors="coerce")
            pos_mask = (col_vals == 1) & hr_all.notna() & np.isfinite(hr_all)
            vals = hr_all[pos_mask].to_numpy(dtype=np.float64)
            if vals.size == 0:
                continue
            rows.append(
                {
                    "site": str(site),
                    "label": col,
                    "n_valid_hr": int(vals.size),
                    "p10_bpm": round(float(np.percentile(vals, 10)), 1),
                    "p25_bpm": round(float(np.percentile(vals, 25)), 1),
                    "median_bpm": round(float(np.median(vals)), 1),
                    "p75_bpm": round(float(np.percentile(vals, 75)), 1),
                    "p90_bpm": round(float(np.percentile(vals, 90)), 1),
                    "pct_lt_60bpm": round(100.0 * float(np.mean(vals < 60.0)), 2),
                    "pct_60_to_100bpm": round(
                        100.0 * float(np.mean((vals >= 60.0) & (vals <= 100.0))), 2
                    ),
                    "pct_gt_100bpm": round(100.0 * float(np.mean(vals > 100.0)), 2),
                }
            )
    return pd.DataFrame(rows)


def summarize_flac_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Track B wfdb v7 FLAC 516 roundtrip metrics by dataset."""
    required = {
        "dataset",
        "bit_exact",
        "mask_exact",
        "source_bytes",
        "flac_bytes",
        "compression_ratio",
        "write_seconds",
        "read_seconds",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"FLAC benchmark DataFrame missing: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    for ds_name, grp in df.groupby("dataset", sort=True):
        n = len(grp)
        ok_grp = grp[grp["flac_bytes"] > 0]
        src_bytes = int(ok_grp["source_bytes"].sum())
        flac_bytes = int(ok_grp["flac_bytes"].sum())
        total_write = float(ok_grp["write_seconds"].sum())
        total_read = float(ok_grp["read_seconds"].sum())
        ratios = ok_grp["compression_ratio"].to_numpy(dtype=np.float64)

        rows.append(
            {
                "dataset": str(ds_name),
                "n_records": n,
                "n_bit_exact": int(grp["bit_exact"].astype(bool).sum()),
                "n_mask_exact": int(grp["mask_exact"].astype(bool).sum()),
                "bit_exact_pct": round(
                    100.0 * float(grp["bit_exact"].astype(bool).mean()), 4
                ),
                "source_mb": round(src_bytes / (1024**2), 2),
                "flac_mb": round(flac_bytes / (1024**2), 2),
                "overall_compression_ratio": round(
                    src_bytes / flac_bytes if flac_bytes > 0 else 0.0, 3
                ),
                "median_compression_ratio": (
                    round(float(np.median(ratios)), 3) if ratios.size else 0.0
                ),
                "p25_compression_ratio": (
                    round(float(np.percentile(ratios, 25)), 3) if ratios.size else 0.0
                ),
                "p75_compression_ratio": (
                    round(float(np.percentile(ratios, 75)), 3) if ratios.size else 0.0
                ),
                "median_write_ms": (
                    round(1000.0 * float(ok_grp["write_seconds"].median()), 3)
                    if len(ok_grp)
                    else 0.0
                ),
                "median_read_ms": (
                    round(1000.0 * float(ok_grp["read_seconds"].median()), 3)
                    if len(ok_grp)
                    else 0.0
                ),
                "per_worker_write_records_per_s": round(
                    len(ok_grp) / total_write if total_write > 0 else 0.0, 1
                ),
                "per_worker_read_records_per_s": round(
                    len(ok_grp) / total_read if total_read > 0 else 0.0, 1
                ),
                "per_worker_write_source_mb_per_s": round(
                    (src_bytes / (1024**2)) / total_write if total_write > 0 else 0.0, 2
                ),
                "per_worker_read_source_mb_per_s": round(
                    (src_bytes / (1024**2)) / total_read if total_read > 0 else 0.0, 2
                ),
            }
        )
    return pd.DataFrame(rows)


def _pct_condition(series: pd.Series, predicate: object) -> float:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if valid.empty:
        return float("nan")
    mask = predicate(valid)  # type: ignore[operator]
    return round(100.0 * float(mask.mean()), 2)


def summarize_psd_by_site(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-record Welch PSD metrics by hospital site (ignoring NaNs)."""
    required = {
        "site",
        "ratio_50hz",
        "ratio_60hz",
        "notch_50hz",
        "notch_60hz",
        "frac_0_0p5",
        "frac_0p5_40",
        "ratio_70_150_to_ecg",
        "ratio_150_250_to_ecg",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"PSD DataFrame missing columns: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    for site, grp in df.groupby("site", sort=True):
        rows.append(
            {
                "site": str(site),
                "n_records": len(grp),
                "median_ratio_50hz": round(
                    float(grp["ratio_50hz"].dropna().median()), 3
                ),
                "pct_50hz_gt3": _pct_condition(grp["ratio_50hz"], lambda s: s > 3.0),
                "median_ratio_60hz": round(
                    float(grp["ratio_60hz"].dropna().median()), 3
                ),
                "pct_60hz_gt3": _pct_condition(grp["ratio_60hz"], lambda s: s > 3.0),
                "pct_50hz_notch_lt0p25": _pct_condition(
                    grp["notch_50hz"], lambda s: s < 0.25
                ),
                "pct_60hz_notch_lt0p25": _pct_condition(
                    grp["notch_60hz"], lambda s: s < 0.25
                ),
                "median_frac_0_0p5": round(
                    float(grp["frac_0_0p5"].dropna().median()), 4
                ),
                "median_frac_0p5_40": round(
                    float(grp["frac_0p5_40"].dropna().median()), 4
                ),
                "median_70_150_to_ecg": round(
                    float(grp["ratio_70_150_to_ecg"].dropna().median()), 5
                ),
                "median_150_250_to_ecg": round(
                    float(grp["ratio_150_250_to_ecg"].dropna().median()), 5
                ),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "DEFAULT_XQRS_LEAD_PRIORITY",
    "PsdRecordMetrics",
    "XqrsHeartRateResult",
    "compute_welch_psd_spectrum",
    "estimate_hr_xqrs",
    "evaluate_xqrs_vs_mimic_rr",
    "summarize_flac_benchmark",
    "summarize_hr_by_rhythm_label",
    "summarize_psd_by_site",
]
