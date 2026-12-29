"""Shift decomposition, Holm-Bonferroni FWER adjustment, and reliability bins."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ecg_shift.evaluation.metrics import sigmoid_stable


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply exact step-down Holm-Bonferroni multiple-testing correction.

    Preserves ``NaN`` entries in place and adjusts only finite p-values.
    Raises ``ValueError`` if any finite p-value falls outside ``[0, 1]``.
    """
    raw = [float(p) for p in p_values]
    valid_indices: list[int] = []
    for idx, p in enumerate(raw):
        if math.isnan(p):
            continue
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"p-value at index {idx} must be in [0, 1], got {p}")
        valid_indices.append(idx)

    m = len(valid_indices)
    if m == 0:
        return raw

    order = sorted(valid_indices, key=lambda idx: raw[idx])
    adjusted = list(raw)
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        mult = m - rank
        val = min(1.0, raw[orig_idx] * mult)
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def wilson_binomial_ci(
    n_success: int,
    n_total: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError(f"z must be finite and > 0, got {z}")
    if n_total < 0 or n_success < 0 or n_success > n_total:
        raise ValueError(
            f"Invalid binomial counts: n_success={n_success}, n_total={n_total}"
        )
    if n_total == 0:
        return float("nan"), float("nan")
    p_hat = n_success / n_total
    z2 = z * z
    denom = 1.0 + z2 / n_total
    center = (p_hat + z2 / (2.0 * n_total)) / denom
    half = (
        z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n_total)) / n_total) / denom
    )
    lo = 0.0 if n_success == 0 else max(0.0, center - half)
    hi = 1.0 if n_success == n_total else min(1.0, center + half)
    return lo, hi


def compute_reliability_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int = 10,
    strategy: str = "quantile",
    merge_ties: bool = False,
    tie_tol: float = 1e-3,
) -> pd.DataFrame:
    """Compute calibration reliability bins with exact 95% Wilson CIs."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if y.size != p.size:
        raise ValueError(f"y_true size ({y.size}) != probs size ({p.size})")
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    if strategy not in ("quantile", "uniform"):
        raise ValueError(f"strategy must be 'quantile' or 'uniform', got {strategy!r}")

    valid = np.isfinite(y) & np.isfinite(p)
    yv = y[valid]
    pv = np.clip(p[valid], 0.0, 1.0)
    if yv.size > 0 and not np.all((yv == 0.0) | (yv == 1.0)):
        raise ValueError("y_true must contain binary {0, 1} labels")
    if yv.size == 0:
        return pd.DataFrame(
            columns=["bin", "count", "mean_pred", "obs_rate", "ci_low", "ci_high"]
        )

    raw_bins: list[tuple[int, int, float]] = []
    if strategy == "quantile":
        order = np.argsort(pv, kind="mergesort")
        y_sorted, p_sorted = yv[order], pv[order]
        k = min(n_bins, yv.size)
        for cy, cp in zip(
            np.array_split(y_sorted, k), np.array_split(p_sorted, k), strict=True
        ):
            raw_bins.append((int(cy.size), int(np.sum(cy == 1.0)), float(np.sum(cp))))
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        for b_idx in range(n_bins):
            lo_e, hi_e = edges[b_idx], edges[b_idx + 1]
            in_b = (
                (pv >= lo_e) & (pv <= hi_e)
                if b_idx == n_bins - 1
                else (pv >= lo_e) & (pv < hi_e)
            )
            cnt = int(np.sum(in_b))
            if cnt == 0:
                continue
            raw_bins.append(
                (cnt, int(np.sum(yv[in_b] == 1.0)), float(np.sum(pv[in_b])))
            )

    merged: list[tuple[int, int, float]] = []
    for cnt, n_pos, p_sum in raw_bins:
        if merge_ties and merged:
            prev_cnt, prev_pos, prev_psum = merged[-1]
            prev_mean = prev_psum / prev_cnt
            cur_mean = p_sum / cnt
            if abs(cur_mean - prev_mean) < tie_tol:
                merged[-1] = (prev_cnt + cnt, prev_pos + n_pos, prev_psum + p_sum)
                continue
        merged.append((cnt, n_pos, p_sum))

    rows: list[dict[str, object]] = []
    for b_idx, (cnt, n_pos, p_sum) in enumerate(merged):
        lo, hi = wilson_binomial_ci(n_pos, cnt)
        rows.append(
            {
                "bin": b_idx,
                "count": cnt,
                "mean_pred": p_sum / cnt,
                "obs_rate": n_pos / cnt,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(rows)


def decompose_sb_error_by_hr_zone(
    hr_bpm: np.ndarray,
    y_true_sb: np.ndarray,
    logits_sb: np.ndarray,
    *,
    threshold: float = 0.5,
    deep_cutoff_bpm: float = 50.0,
    guideline_cutoff_bpm: float = 60.0,
) -> pd.DataFrame:
    """Decompose Sinus Bradycardia (SB) errors across physiological xqrs HR zones.

    Quantifies what share of cross-hospital SB false negatives arise inside the
    50 to 60 bpm annotation-policy disagreement zone (where PTB-XL typically
    assigns SR while Chapman-Shaoxing and Ningbo strictly assign SB) versus
    deep bradycardia (< 50 bpm) where hospital definitions agree.
    """
    hr = np.asarray(hr_bpm, dtype=np.float64).reshape(-1)
    y = np.asarray(y_true_sb, dtype=np.float64).reshape(-1)
    z = np.asarray(logits_sb, dtype=np.float64).reshape(-1)
    if not (hr.size == y.size == z.size):
        raise ValueError("hr_bpm, y_true_sb, and logits_sb must have identical length")
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")
    if deep_cutoff_bpm <= 0.0 or deep_cutoff_bpm >= guideline_cutoff_bpm:
        raise ValueError(
            "Require 0 < deep_cutoff_bpm < guideline_cutoff_bpm, got "
            f"{deep_cutoff_bpm} and {guideline_cutoff_bpm}"
        )

    valid = np.isfinite(hr) & (hr > 0.0) & np.isfinite(y) & np.isfinite(z)
    hr = hr[valid]
    y = y[valid]
    if y.size > 0 and not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("y_true_sb must contain binary {0, 1} labels")
    probs = sigmoid_stable(z[valid])
    preds = (probs >= threshold).astype(np.float64)

    total_fn = int(np.sum((y == 1.0) & (preds == 0.0)))
    total_fp = int(np.sum((y == 0.0) & (preds == 1.0)))

    d_lbl = f"{deep_cutoff_bpm:g}"
    g_lbl = f"{guideline_cutoff_bpm:g}"
    zones = [
        (f"deep_brady_lt_{d_lbl}", hr < deep_cutoff_bpm),
        (
            f"policy_zone_{d_lbl}_to_{g_lbl}",
            (hr >= deep_cutoff_bpm) & (hr < guideline_cutoff_bpm),
        ),
        (f"norm_or_tachy_ge_{g_lbl}", hr >= guideline_cutoff_bpm),
    ]

    rows: list[dict[str, object]] = []
    for zone_name, mask in zones:
        n_zone = int(np.sum(mask))
        if n_zone == 0:
            rows.append(
                {
                    "hr_zone": zone_name,
                    "n_records": 0,
                    "n_true_sb": 0,
                    "n_pred_sb": 0,
                    "fn_count": 0,
                    "fp_count": 0,
                    "share_of_all_fn_pct": 0.0 if total_fn > 0 else np.nan,
                    "share_of_all_fp_pct": 0.0 if total_fp > 0 else np.nan,
                    "sensitivity": np.nan,
                    "specificity": np.nan,
                    "mean_pred_prob": np.nan,
                    "zone_auroc": np.nan,
                }
            )
            continue

        yz = y[mask]
        pz = probs[mask]
        pred_z = preds[mask]
        n_pos = int(np.sum(yz == 1.0))
        n_neg = n_zone - n_pos
        tp = int(np.sum((yz == 1.0) & (pred_z == 1.0)))
        fn = int(np.sum((yz == 1.0) & (pred_z == 0.0)))
        fp = int(np.sum((yz == 0.0) & (pred_z == 1.0)))
        tn = int(np.sum((yz == 0.0) & (pred_z == 0.0)))
        zone_auroc = (
            float(roc_auc_score(yz, pz)) if (n_pos > 0 and n_neg > 0) else float("nan")
        )
        rows.append(
            {
                "hr_zone": zone_name,
                "n_records": n_zone,
                "n_true_sb": n_pos,
                "n_pred_sb": int(np.sum(pred_z == 1.0)),
                "fn_count": fn,
                "fp_count": fp,
                "share_of_all_fn_pct": (
                    round(100.0 * fn / total_fn, 2) if total_fn > 0 else np.nan
                ),
                "share_of_all_fp_pct": (
                    round(100.0 * fp / total_fp, 2) if total_fp > 0 else np.nan
                ),
                "sensitivity": round(tp / n_pos, 4) if n_pos > 0 else np.nan,
                "specificity": round(tn / n_neg, 4) if n_neg > 0 else np.nan,
                "mean_pred_prob": round(float(np.mean(pz)), 4),
                "zone_auroc": (
                    round(zone_auroc, 4) if math.isfinite(zone_auroc) else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "compute_reliability_bins",
    "decompose_sb_error_by_hr_zone",
    "holm_bonferroni_adjust",
    "wilson_binomial_ci",
]
