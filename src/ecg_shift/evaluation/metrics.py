"""Multi-label discrimination, Van Calster calibration, site probe, and bootstrap."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ecg_shift.constants import PRIMARY_CLASSES

_LOGIT_CLIP: float = 20.0


@dataclass(frozen=True)
class VanCalsterCalibration:
    """Van Calster logistic recalibration parameters for one binary endpoint."""

    citl_intercept: float
    slope: float
    joint_intercept: float
    converged: bool


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired bootstrap comparison (model_b minus model_a) on shared test records."""

    metric: str
    value_a: float
    value_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_boot_valid: int


@dataclass(frozen=True)
class NonInferiorityBootstrapResult:
    """Margin-based paired bootstrap non-inferiority result (H0: delta <= -margin)."""

    metric: str
    value_a: float
    value_b: float
    delta: float
    margin: float
    ci_low_two_sided_95: float
    ci_high_two_sided_95: float
    ci_low_one_sided_95: float
    p_value_margin: float
    p_value_zero_two_sided: float
    passed_one_sided_95: bool
    passed_two_sided_95: bool
    n_boot_valid: int


@dataclass(frozen=True)
class SiteProbeResult:
    """Out-of-fold linear site-identification probe over frozen embeddings."""

    representation: str
    n_samples: int
    n_sites: int
    accuracy: float
    macro_f1: float
    macro_ovr_auroc: float
    per_site_auroc: dict[str, float]
    site_names: tuple[str, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]


def sigmoid_stable(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid returning float64 probabilities."""
    arr = np.asarray(logits, dtype=np.float64)
    return np.asarray(expit(arr), dtype=np.float64)


def logit_stable(probs: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Numerically stable inverse sigmoid with probability clipping."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def compute_ece_and_ace(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int = 15,
) -> tuple[float, float]:
    """Compute uniform-bin ECE and equal-mass quantile-bin ACE."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if y.size != p.size:
        raise ValueError(f"y_true size ({y.size}) != probs size ({p.size})")
    if y.size == 0:
        return float("nan"), float("nan")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("compute_ece_and_ace received NaN or Inf values")
    if np.any(p < -1e-6) or np.any(p > 1.0 + 1e-6):
        raise ValueError(
            f"compute_ece_and_ace requires probabilities in [0, 1], "
            f"got range [{float(np.min(p)):.4g}, {float(np.max(p)):.4g}]"
        )
    p = np.clip(p, 0.0, 1.0)
    n = y.size

    # Uniform ECE over [0, 1]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (p >= lo) & (p <= hi) if b == n_bins - 1 else (p >= lo) & (p < hi)
        count = int(np.sum(in_bin))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(y[in_bin]) - np.mean(p[in_bin])))

    # Adaptive ACE via equal-mass sorted index splits
    order = np.argsort(p, kind="mergesort")
    y_sorted = y[order]
    p_sorted = p[order]
    k_bins = min(n_bins, n)
    ace = 0.0
    for chunk_y, chunk_p in zip(
        np.array_split(y_sorted, k_bins),
        np.array_split(p_sorted, k_bins),
        strict=True,
    ):
        if chunk_y.size > 0:
            ace += (chunk_y.size / n) * abs(float(np.mean(chunk_y) - np.mean(chunk_p)))
    return float(ece), float(ace)


def _binary_nll_and_grad(
    y: np.ndarray,
    z: np.ndarray,
    alpha: float,
    beta: float,
    l2_slope: float = 0.0,
) -> tuple[float, np.ndarray]:
    eta = alpha + beta * z
    nll = -float(np.mean(y * log_expit(eta) + (1.0 - y) * log_expit(-eta)))
    diff = expit(eta) - y
    g_alpha = float(np.mean(diff))
    g_beta = float(np.mean(diff * z))
    if l2_slope > 0.0:
        nll += 0.5 * l2_slope * (beta - 1.0) ** 2
        g_beta += l2_slope * (beta - 1.0)
    return nll, np.array([g_alpha, g_beta], dtype=np.float64)


def _fit_citl_intercept_fast(y: np.ndarray, z: np.ndarray) -> tuple[float, bool]:
    """Solve 1D convex CITL (slope=1) on [-20, 20] via safeguarded Newton-Bisection.

    Boundary saturation at +/-20 returns ``converged=False`` so callers can
    distinguish extreme logit separation from interior MLE convergence.
    """
    y_bar = float(np.mean(y))
    lo, hi = -20.0, 20.0
    g_lo = float(np.mean(expit(lo + z))) - y_bar
    if g_lo >= 0.0:
        return lo, False
    g_hi = float(np.mean(expit(hi + z))) - y_bar
    if g_hi <= 0.0:
        return hi, False

    alpha = 0.0
    converged = False
    for _ in range(40):
        p = expit(alpha + z)
        grad = float(np.mean(p)) - y_bar
        if abs(grad) < 1e-11 or (hi - lo) < 1e-10:
            converged = True
            break
        if grad < 0.0:
            lo = alpha
        else:
            hi = alpha
        hess = float(np.mean(p * (1.0 - p)))
        cand = alpha - grad / hess if hess > 1e-12 else 0.5 * (lo + hi)
        if not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
        alpha = cand
    return float(alpha), converged


def compute_van_calster_calibration(
    y_true: np.ndarray,
    logits: np.ndarray,
) -> VanCalsterCalibration:
    """Fit Van Calster CITL intercept (slope=1) and joint calibration intercept/slope."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    z = np.clip(
        np.asarray(logits, dtype=np.float64).reshape(-1), -_LOGIT_CLIP, _LOGIT_CLIP
    )
    if y.size == 0 or np.unique(y).size < 2:
        return VanCalsterCalibration(
            citl_intercept=float("nan"),
            slope=float("nan"),
            joint_intercept=float("nan"),
            converged=False,
        )

    # 1. Calibration-in-the-large intercept (fixing slope = 1.0).
    citl_val, citl_ok = _fit_citl_intercept_fast(y, z)

    # 2. Joint logistic recalibration (intercept + slope).
    if float(np.std(z)) < 1e-12:
        return VanCalsterCalibration(
            citl_intercept=citl_val,
            slope=float("nan"),
            joint_intercept=citl_val,
            converged=False,
        )

    def joint_obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        return _binary_nll_and_grad(y, z, float(params[0]), float(params[1]))

    res_joint = minimize(
        joint_obj,
        x0=np.array([citl_val, 1.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-20.0, 20.0), (-20.0, 20.0)],
    )
    return VanCalsterCalibration(
        citl_intercept=citl_val,
        slope=float(res_joint.x[1]),
        joint_intercept=float(res_joint.x[0]),
        converged=bool(citl_ok and res_joint.success),
    )


def _validate_eval_arrays(
    y_true: np.ndarray,
    logits: np.ndarray,
    class_names: Sequence[str],
    mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)
    if y.ndim != 2 or z.ndim != 2 or y.shape != z.shape:
        raise ValueError(
            f"y_true {y.shape} and logits {z.shape} must be matching 2D (N, C) arrays"
        )
    if y.shape[1] != len(class_names):
        raise ValueError(
            f"Column count {y.shape[1]} does not match class_names ({len(class_names)})"
        )
    if not np.isfinite(z).all():
        raise ValueError("logits contain NaN or Inf values")

    if mask is None:
        valid_mask = np.isfinite(y)
    else:
        m_arr = np.asarray(mask, dtype=bool)
        if m_arr.shape != y.shape:
            raise ValueError(
                f"mask shape {m_arr.shape} must match y_true shape {y.shape}"
            )
        valid_mask = m_arr & np.isfinite(y)
    valid_vals = y[valid_mask]
    if valid_vals.size > 0 and not np.all((valid_vals == 0.0) | (valid_vals == 1.0)):
        raise ValueError("Valid y_true entries must be binary {0, 1}")
    return y, z, valid_mask


def compute_multilabel_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    *,
    class_names: Sequence[str] = PRIMARY_CLASSES,
    mask: np.ndarray | None = None,
    n_bins: int = 15,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute per-class and macro discrimination and calibration metrics."""
    y, z, valid_mask = _validate_eval_arrays(y_true, logits, class_names, mask)
    probs = sigmoid_stable(z)

    rows: list[dict[str, object]] = []
    for c_idx, cls in enumerate(class_names):
        vm = valid_mask[:, c_idx]
        n_valid = int(np.sum(vm))
        if n_valid == 0:
            rows.append(
                {
                    "class": cls,
                    "n_valid": 0,
                    "n_pos": 0,
                    "prevalence": np.nan,
                    "auroc": np.nan,
                    "auprc": np.nan,
                    "brier": np.nan,
                    "ece": np.nan,
                    "ace": np.nan,
                    "cal_intercept_citl": np.nan,
                    "cal_slope": np.nan,
                    "cal_intercept_joint": np.nan,
                    "cal_converged": False,
                }
            )
            continue

        yc = y[vm, c_idx]
        zc = z[vm, c_idx]
        pc = probs[vm, c_idx]
        n_pos = int(np.sum(yc == 1.0))
        has_both = n_pos > 0 and n_pos < n_valid
        auroc = float(roc_auc_score(yc, pc)) if has_both else float("nan")
        auprc = float(average_precision_score(yc, pc)) if has_both else float("nan")
        brier = float(np.mean((pc - yc) ** 2))
        ece, ace = compute_ece_and_ace(yc, pc, n_bins=n_bins)
        vc = compute_van_calster_calibration(yc, zc)
        rows.append(
            {
                "class": cls,
                "n_valid": n_valid,
                "n_pos": n_pos,
                "prevalence": n_pos / n_valid,
                "auroc": auroc,
                "auprc": auprc,
                "brier": brier,
                "ece": ece,
                "ace": ace,
                "cal_intercept_citl": vc.citl_intercept,
                "cal_slope": vc.slope,
                "cal_intercept_joint": vc.joint_intercept,
                "cal_converged": vc.converged,
            }
        )

    per_class_df = pd.DataFrame(rows)
    active = per_class_df["auroc"].notna()

    def _safe_mean(col: str) -> float:
        vals = per_class_df.loc[active, col].dropna()
        return float(vals.mean()) if not vals.empty else float("nan")

    citl_abs = per_class_df.loc[active, "cal_intercept_citl"].dropna().abs()
    slope_dev = (per_class_df.loc[active, "cal_slope"].dropna() - 1.0).abs()
    macro: dict[str, float] = {
        "n_active_classes": float(int(active.sum())),
        "macro_auroc": _safe_mean("auroc"),
        "macro_auprc": _safe_mean("auprc"),
        "macro_brier": _safe_mean("brier"),
        "macro_ece": _safe_mean("ece"),
        "macro_ace": _safe_mean("ace"),
        "macro_cal_intercept_citl": _safe_mean("cal_intercept_citl"),
        "macro_abs_cal_intercept_citl": (
            float(citl_abs.mean()) if not citl_abs.empty else float("nan")
        ),
        "macro_cal_slope": _safe_mean("cal_slope"),
        "macro_abs_cal_slope_err": (
            float(slope_dev.mean()) if not slope_dev.empty else float("nan")
        ),
    }
    return per_class_df, macro


def _active_class_indices(y: np.ndarray, valid_mask: np.ndarray) -> tuple[int, ...]:
    active: list[int] = []
    for c in range(y.shape[1]):
        vm = valid_mask[:, c]
        if not np.any(vm):
            continue
        yc = y[vm, c]
        n_pos = int(np.sum(yc == 1.0))
        if 0 < n_pos < yc.size:
            active.append(c)
    return tuple(active)


def _fast_macro_metric(
    y: np.ndarray,
    z: np.ndarray,
    valid_mask: np.ndarray,
    metric: str,
    required_classes: tuple[int, ...],
) -> float:
    if not required_classes:
        return float("nan")
    probs = sigmoid_stable(z)
    vals: list[float] = []
    for c in required_classes:
        vm = valid_mask[:, c]
        if not np.any(vm):
            return float("nan")
        yc = y[vm, c]
        pc = probs[vm, c]
        zc = z[vm, c]
        n_pos = int(np.sum(yc == 1.0))
        if not (0 < n_pos < yc.size):
            # Reject bootstrap draw if any active class loses all positives/negatives.
            return float("nan")
        if metric == "macro_auroc":
            v = float(roc_auc_score(yc, pc))
        elif metric == "macro_auprc":
            v = float(average_precision_score(yc, pc))
        elif metric == "macro_brier":
            v = float(np.mean((pc - yc) ** 2))
        elif metric == "macro_ece":
            v = compute_ece_and_ace(yc, pc)[0]
        elif metric == "macro_ace":
            v = compute_ece_and_ace(yc, pc)[1]
        elif metric == "macro_abs_cal_intercept_citl":
            zc_clip = np.clip(zc, -_LOGIT_CLIP, _LOGIT_CLIP)
            citl_v, _ = _fit_citl_intercept_fast(yc, zc_clip)
            v = abs(citl_v)
        elif metric == "macro_abs_cal_slope_err":
            v = abs(compute_van_calster_calibration(yc, zc).slope - 1.0)
        else:
            raise ValueError(f"Unsupported bootstrap metric: {metric!r}")
        if np.isfinite(v):
            vals.append(v)
        else:
            return float("nan")
    return float(np.mean(vals)) if len(vals) == len(required_classes) else float("nan")


def paired_bootstrap_delta(
    y_true: np.ndarray,
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    *,
    metric: str = "macro_auroc",
    class_names: Sequence[str] = PRIMARY_CLASSES,
    mask: np.ndarray | None = None,
    groups: Sequence[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> PairedBootstrapResult:
    """Compute paired bootstrap delta (model_b minus model_a) with 95% CI.

    When ``groups`` (e.g., ``patient_id``) is supplied, performs cluster
    resampling at the group level so multiple ECGs from the same patient are
    sampled together. Only replicates preserving the full-sample active class
    set are kept so the estimand denominator never shifts across draws.
    """
    y, za, vm = _validate_eval_arrays(y_true, logits_a, class_names, mask)
    _, zb, _ = _validate_eval_arrays(y_true, logits_b, class_names, mask)
    if n_boot < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot}")

    active_classes = _active_class_indices(y, vm)
    val_a = _fast_macro_metric(y, za, vm, metric, active_classes)
    val_b = _fast_macro_metric(y, zb, vm, metric, active_classes)
    obs_delta = val_b - val_a

    group_buckets: list[np.ndarray] | None = None
    if groups is not None:
        if len(groups) != y.shape[0]:
            raise ValueError(f"len(groups) ({len(groups)}) != n_samples ({y.shape[0]})")
        by_group: dict[str, list[int]] = {}
        for row_idx, g in enumerate(groups):
            by_group.setdefault(str(g), []).append(row_idx)
        group_buckets = [np.asarray(idxs, dtype=np.int64) for idxs in by_group.values()]

    rng = np.random.default_rng(seed)
    n = y.shape[0]
    deltas: list[float] = []
    for _ in range(n_boot):
        if group_buckets is not None:
            g_draw = rng.integers(0, len(group_buckets), size=len(group_buckets))
            idx = np.concatenate([group_buckets[int(g)] for g in g_draw])
        else:
            idx = rng.integers(0, n, size=n)
        ma = _fast_macro_metric(y[idx], za[idx], vm[idx], metric, active_classes)
        mb = _fast_macro_metric(y[idx], zb[idx], vm[idx], metric, active_classes)
        if np.isfinite(ma) and np.isfinite(mb):
            deltas.append(mb - ma)

    if not deltas:
        return PairedBootstrapResult(
            metric=metric,
            value_a=val_a,
            value_b=val_b,
            delta=obs_delta,
            ci_low=float("nan"),
            ci_high=float("nan"),
            p_value=float("nan"),
            n_boot_valid=0,
        )

    arr = np.asarray(deltas, dtype=np.float64)
    ci_low, ci_high = np.percentile(arr, [2.5, 97.5]).tolist()
    if np.all(arr == 0.0):
        p_two_sided = 1.0
    else:
        n_valid = int(arr.size)
        p_le = float(1 + np.sum(arr <= 0.0)) / float(n_valid + 1)
        p_ge = float(1 + np.sum(arr >= 0.0)) / float(n_valid + 1)
        p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))
    return PairedBootstrapResult(
        metric=metric,
        value_a=val_a,
        value_b=val_b,
        delta=obs_delta,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=p_two_sided,
        n_boot_valid=int(arr.size),
    )


def paired_bootstrap_across_replicates(
    full_record_ids: Sequence[str],
    full_y_true: np.ndarray,
    full_mask: np.ndarray | None,
    replicate_evals: Sequence[tuple[Sequence[str], np.ndarray, np.ndarray]],
    *,
    metric: str = "macro_auroc",
    class_names: Sequence[str] = PRIMARY_CLASSES,
    full_groups: Sequence[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> PairedBootstrapResult:
    """Cohort-consistent replicate-averaged paired bootstrap across K draws.

    Resamples full-cohort patient/record clusters ONCE per bootstrap replicate
    ``b``, projects the resulting cluster multiplicities onto every shared
    replicate ``k``'s evaluation holdout (properly preserving correlation
    across overlapping 50/50 holdouts rather than double-counting records), and
    averages ``delta_k^(b)`` across all K replicates.
    """
    if not replicate_evals:
        raise ValueError("replicate_evals must be non-empty")
    if n_boot < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot}")

    n_full = len(full_record_ids)
    full_y = np.asarray(full_y_true, dtype=np.float64)
    if full_y.ndim != 2 or full_y.shape[0] != n_full:
        raise ValueError("full_y_true must match len(full_record_ids)")
    if full_mask is None:
        full_vm = np.isfinite(full_y)
    else:
        full_vm = np.asarray(full_mask, dtype=bool) & np.isfinite(full_y)

    rid_to_full = {str(r): i for i, r in enumerate(full_record_ids)}
    if full_groups is not None:
        if len(full_groups) != n_full:
            raise ValueError("full_groups length must match full_record_ids")
        group_keys = [str(g) for g in full_groups]
    else:
        group_keys = [str(r) for r in full_record_ids]

    unique_groups = list(dict.fromkeys(group_keys))
    grp_to_idx = {g: i for i, g in enumerate(unique_groups)}
    full_grp_idx = np.asarray([grp_to_idx[g] for g in group_keys], dtype=np.int64)
    n_groups = len(unique_groups)

    # Pre-validate and index each replicate k against full-cohort group IDs.
    rep_data: list[
        tuple[
            np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]
        ]
    ] = []
    obs_a_list: list[float] = []
    obs_b_list: list[float] = []
    for eval_rids, la, lb in replicate_evals:
        full_pos = np.asarray([rid_to_full[str(r)] for r in eval_rids], dtype=np.int64)
        yk = full_y[full_pos]
        vmk = full_vm[full_pos]
        yk, zak, vmk = _validate_eval_arrays(yk, la, class_names, vmk)
        _, zbk, _ = _validate_eval_arrays(yk, lb, class_names, vmk)
        act_k = _active_class_indices(yk, vmk)
        obs_a_list.append(_fast_macro_metric(yk, zak, vmk, metric, act_k))
        obs_b_list.append(_fast_macro_metric(yk, zbk, vmk, metric, act_k))
        rep_data.append((yk, zak, zbk, vmk, full_grp_idx[full_pos], act_k))

    val_a = float(np.mean(obs_a_list))
    val_b = float(np.mean(obs_b_list))
    obs_delta = val_b - val_a

    rng = np.random.default_rng(seed)
    boot_deltas: list[float] = []
    for _ in range(n_boot):
        draw_g = rng.integers(0, n_groups, size=n_groups)
        g_counts = np.bincount(draw_g, minlength=n_groups)

        rep_deltas_b: list[float] = []
        valid_b = True
        for yk, zak, zbk, vmk, grp_k, act_k in rep_data:
            mults = g_counts[grp_k]
            if not np.any(mults):
                valid_b = False
                break
            idx_k = np.repeat(np.arange(yk.shape[0], dtype=np.int64), mults)
            ma = _fast_macro_metric(yk[idx_k], zak[idx_k], vmk[idx_k], metric, act_k)
            mb = _fast_macro_metric(yk[idx_k], zbk[idx_k], vmk[idx_k], metric, act_k)
            if not (np.isfinite(ma) and np.isfinite(mb)):
                valid_b = False
                break
            rep_deltas_b.append(mb - ma)

        if valid_b and rep_deltas_b:
            boot_deltas.append(float(np.mean(rep_deltas_b)))

    if not boot_deltas:
        return PairedBootstrapResult(
            metric=metric,
            value_a=val_a,
            value_b=val_b,
            delta=obs_delta,
            ci_low=float("nan"),
            ci_high=float("nan"),
            p_value=float("nan"),
            n_boot_valid=0,
        )

    arr = np.asarray(boot_deltas, dtype=np.float64)
    ci_low, ci_high = np.percentile(arr, [2.5, 97.5]).tolist()
    if np.all(arr == 0.0):
        p_two_sided = 1.0
    else:
        n_valid = int(arr.size)
        p_le = float(1 + np.sum(arr <= 0.0)) / float(n_valid + 1)
        p_ge = float(1 + np.sum(arr >= 0.0)) / float(n_valid + 1)
        p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))
    return PairedBootstrapResult(
        metric=metric,
        value_a=val_a,
        value_b=val_b,
        delta=obs_delta,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=p_two_sided,
        n_boot_valid=int(arr.size),
    )


def paired_bootstrap_non_inferiority(
    full_record_ids: Sequence[str],
    full_y_true: np.ndarray,
    full_mask: np.ndarray | None,
    replicate_evals: Sequence[tuple[Sequence[str], np.ndarray, np.ndarray]],
    *,
    margin: float,
    metric: str = "macro_auroc",
    class_names: Sequence[str] = PRIMARY_CLASSES,
    full_groups: Sequence[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> NonInferiorityBootstrapResult:
    """Test H0: (metric_b - metric_a) <= -margin vs H1: delta > -margin.

    Reports both the exact one-sided 95% lower bound (5th percentile, alpha=0.05)
    and the conservative two-sided 95% lower bound (2.5th percentile, equivalent
    to one-sided alpha=0.025 per ICH E9), together with the margin-shifted
    one-sided bootstrap p-value ``(1 + count(delta_b <= -margin)) / (B + 1)``.
    """
    if not np.isfinite(margin) or margin <= 0.0:
        raise ValueError(f"Non-inferiority margin must be finite and > 0, got {margin}")
    if not replicate_evals:
        raise ValueError("replicate_evals must be non-empty")
    if n_boot < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot}")

    n_full = len(full_record_ids)
    full_y = np.asarray(full_y_true, dtype=np.float64)
    if full_y.ndim != 2 or full_y.shape[0] != n_full:
        raise ValueError("full_y_true must match len(full_record_ids)")
    if full_mask is None:
        full_vm = np.isfinite(full_y)
    else:
        full_vm = np.asarray(full_mask, dtype=bool) & np.isfinite(full_y)

    rid_to_full = {str(r): i for i, r in enumerate(full_record_ids)}
    if full_groups is not None:
        if len(full_groups) != n_full:
            raise ValueError("full_groups length must match full_record_ids")
        group_keys = [str(g) for g in full_groups]
    else:
        group_keys = [str(r) for r in full_record_ids]

    unique_groups = list(dict.fromkeys(group_keys))
    grp_to_idx = {g: i for i, g in enumerate(unique_groups)}
    full_grp_idx = np.asarray([grp_to_idx[g] for g in group_keys], dtype=np.int64)
    n_groups = len(unique_groups)

    rep_data: list[
        tuple[
            np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]
        ]
    ] = []
    obs_a_list: list[float] = []
    obs_b_list: list[float] = []
    for eval_rids, la, lb in replicate_evals:
        full_pos = np.asarray([rid_to_full[str(r)] for r in eval_rids], dtype=np.int64)
        yk = full_y[full_pos]
        vmk = full_vm[full_pos]
        yk, zak, vmk = _validate_eval_arrays(yk, la, class_names, vmk)
        _, zbk, _ = _validate_eval_arrays(yk, lb, class_names, vmk)
        act_k = _active_class_indices(yk, vmk)
        obs_a_list.append(_fast_macro_metric(yk, zak, vmk, metric, act_k))
        obs_b_list.append(_fast_macro_metric(yk, zbk, vmk, metric, act_k))
        rep_data.append((yk, zak, zbk, vmk, full_grp_idx[full_pos], act_k))

    val_a = float(np.mean(obs_a_list))
    val_b = float(np.mean(obs_b_list))
    obs_delta = val_b - val_a

    rng = np.random.default_rng(seed)
    boot_deltas: list[float] = []
    for _ in range(n_boot):
        draw_g = rng.integers(0, n_groups, size=n_groups)
        g_counts = np.bincount(draw_g, minlength=n_groups)
        rep_deltas_b: list[float] = []
        valid_b = True
        for yk, zak, zbk, vmk, grp_k, act_k in rep_data:
            mults = g_counts[grp_k]
            if not np.any(mults):
                valid_b = False
                break
            idx_k = np.repeat(np.arange(yk.shape[0], dtype=np.int64), mults)
            ma = _fast_macro_metric(yk[idx_k], zak[idx_k], vmk[idx_k], metric, act_k)
            mb = _fast_macro_metric(yk[idx_k], zbk[idx_k], vmk[idx_k], metric, act_k)
            if not (np.isfinite(ma) and np.isfinite(mb)):
                valid_b = False
                break
            rep_deltas_b.append(mb - ma)
        if valid_b and rep_deltas_b:
            boot_deltas.append(float(np.mean(rep_deltas_b)))

    if not boot_deltas:
        return NonInferiorityBootstrapResult(
            metric=metric,
            value_a=val_a,
            value_b=val_b,
            delta=obs_delta,
            margin=float(margin),
            ci_low_two_sided_95=float("nan"),
            ci_high_two_sided_95=float("nan"),
            ci_low_one_sided_95=float("nan"),
            p_value_margin=float("nan"),
            p_value_zero_two_sided=float("nan"),
            passed_one_sided_95=False,
            passed_two_sided_95=False,
            n_boot_valid=0,
        )

    arr = np.asarray(boot_deltas, dtype=np.float64)
    ci_2p5, ci_5p0, ci_97p5 = np.percentile(arr, [2.5, 5.0, 97.5]).tolist()
    n_valid = int(arr.size)
    p_margin = float(1 + np.sum(arr <= -margin)) / float(n_valid + 1)
    if np.all(arr == 0.0):
        p_zero = 1.0
    else:
        p_le = float(1 + np.sum(arr <= 0.0)) / float(n_valid + 1)
        p_ge = float(1 + np.sum(arr >= 0.0)) / float(n_valid + 1)
        p_zero = min(1.0, 2.0 * min(p_le, p_ge))
    return NonInferiorityBootstrapResult(
        metric=metric,
        value_a=val_a,
        value_b=val_b,
        delta=obs_delta,
        margin=float(margin),
        ci_low_two_sided_95=float(ci_2p5),
        ci_high_two_sided_95=float(ci_97p5),
        ci_low_one_sided_95=float(ci_5p0),
        p_value_margin=float(p_margin),
        p_value_zero_two_sided=float(p_zero),
        passed_one_sided_95=bool(ci_5p0 > -margin),
        passed_two_sided_95=bool(ci_2p5 > -margin),
        n_boot_valid=n_valid,
    )


def evaluate_site_probe(
    embeddings: np.ndarray,
    site_labels: Sequence[str],
    *,
    representation: str,
    n_splits: int = 5,
    seed: int = 42,
    c_reg: float = 1.0,
) -> SiteProbeResult:
    """Measure hospital identifiability from frozen embeddings via stratified CV."""
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D embeddings, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("embeddings contain NaN or Inf values")

    labels = np.asarray([str(s) for s in site_labels])
    if labels.shape[0] != x.shape[0]:
        raise ValueError(
            f"len(site_labels) ({labels.shape[0]}) != n_samples ({x.shape[0]})"
        )

    site_names = tuple(sorted(set(labels.tolist())))
    if len(site_names) < 2:
        raise ValueError("Site probe requires at least 2 distinct hospitals")
    name_to_idx = {name: i for i, name in enumerate(site_names)}
    y_int = np.asarray([name_to_idx[s] for s in labels], dtype=np.int64)

    min_count = int(min(np.bincount(y_int)))
    if min_count < n_splits:
        raise ValueError(
            f"Smallest site class has {min_count} samples, fewer than n_splits={n_splits}"
        )

    oof_probs = np.zeros((x.shape[0], len(site_names)), dtype=np.float64)
    oof_preds = np.zeros(x.shape[0], dtype=np.int64)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, val_idx in cv.split(x, y_int):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x[train_idx])
        x_va = scaler.transform(x[val_idx])
        clf = LogisticRegression(
            C=c_reg,
            max_iter=1000,
            random_state=seed,
        )
        clf.fit(x_tr, y_int[train_idx])
        oof_probs[val_idx] = clf.predict_proba(x_va)
        oof_preds[val_idx] = clf.predict(x_va)

    per_site_auroc: dict[str, float] = {}
    for idx, site in enumerate(site_names):
        y_bin = (y_int == idx).astype(np.int64)
        per_site_auroc[site] = float(roc_auc_score(y_bin, oof_probs[:, idx]))

    cm = confusion_matrix(y_int, oof_preds, labels=list(range(len(site_names))))
    return SiteProbeResult(
        representation=representation,
        n_samples=int(x.shape[0]),
        n_sites=len(site_names),
        accuracy=float(accuracy_score(y_int, oof_preds)),
        macro_f1=float(f1_score(y_int, oof_preds, average="macro")),
        macro_ovr_auroc=float(np.mean(list(per_site_auroc.values()))),
        per_site_auroc=per_site_auroc,
        site_names=site_names,
        confusion_matrix=tuple(tuple(int(v) for v in row) for row in cm.tolist()),
    )


__all__ = [
    "NonInferiorityBootstrapResult",
    "PairedBootstrapResult",
    "SiteProbeResult",
    "VanCalsterCalibration",
    "compute_ece_and_ace",
    "compute_multilabel_metrics",
    "compute_van_calster_calibration",
    "evaluate_site_probe",
    "logit_stable",
    "paired_bootstrap_across_replicates",
    "paired_bootstrap_delta",
    "paired_bootstrap_non_inferiority",
    "sigmoid_stable",
]
