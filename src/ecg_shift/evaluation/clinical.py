"""Clinical utility, operating-point metrics, Decision Curve Analysis, and fairness.

Provides TRIPOD+AI evaluation primitives beyond discrimination and global
calibration:
1. Per-class operating-point metrics (Sensitivity, Specificity, PPV, NPV, F1,
   alert rate at fixed probability threshold and at target Specificity/Sensitivity).
2. Vickers & Elkin (2006) Decision Curve Analysis (Net Benefit and net
   interventions avoided per 100 patients across clinical threshold probabilities).
3. Demographic subgroup performance and calibration auditing (sex, age strata).
4. Multi-label alert burden and co-occurrence diagnostics.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from ecg_shift.constants import PRIMARY_CLASSES
from ecg_shift.evaluation.metrics import (
    _validate_eval_arrays,
    compute_multilabel_metrics,
    sigmoid_stable,
)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0.0 else float("nan")


def _binary_operating_counts(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    pred = p >= threshold
    tp = float(np.sum((y == 1.0) & pred))
    fp = float(np.sum((y == 0.0) & pred))
    fn = float(np.sum((y == 1.0) & (~pred)))
    tn = float(np.sum((y == 0.0) & (~pred)))
    sens = _safe_div(tp, tp + fn)
    spec = _safe_div(tn, tn + fp)
    ppv = _safe_div(tp, tp + fp)
    npv = _safe_div(tn, tn + fn)
    f1 = _safe_div(2.0 * tp, 2.0 * tp + fp + fn)
    alert_rate = _safe_div(tp + fp, float(y.size))
    return {
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ppv,
        "npv": npv,
        "f1": f1,
        "alert_rate": alert_rate,
    }


def _threshold_for_target_specificity(
    y: np.ndarray,
    p: np.ndarray,
    target_spec: float,
) -> float:
    neg_scores = p[y == 0.0]
    if neg_scores.size == 0:
        return 0.5
    return float(np.quantile(neg_scores, target_spec, method="higher"))


def _threshold_for_target_sensitivity(
    y: np.ndarray,
    p: np.ndarray,
    target_sens: float,
) -> float:
    pos_scores = p[y == 1.0]
    if pos_scores.size == 0:
        return 0.5
    return float(np.quantile(pos_scores, 1.0 - target_sens, method="lower"))


def _oof_iso_threshold_predictions(
    y: np.ndarray,
    p: np.ndarray,
    *,
    target_spec: float,
    target_sens: float,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free out-of-fold binary predictions for iso-Spec/iso-Sens cutoffs.

    Each fold learns the threshold achieving ``target_spec`` / ``target_sens``
    strictly on the remaining ``n_folds - 1`` folds and applies that frozen
    threshold to the held-out fold, avoiding optimistic in-sample selection.
    """
    n = int(y.size)
    n_pos = int(np.sum(y == 1.0))
    n_neg = n - n_pos
    k = min(int(n_folds), n_pos, n_neg)
    if k < 2:
        t_sp = _threshold_for_target_specificity(y, p, target_spec)
        t_se = _threshold_for_target_sensitivity(y, p, target_sens)
        return (p >= t_sp), (p >= t_se)

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    pred_spec = np.zeros(n, dtype=bool)
    pred_sens = np.zeros(n, dtype=bool)
    y_int = (y == 1.0).astype(np.int64)
    for tr_idx, va_idx in skf.split(np.zeros(n, dtype=np.int8), y_int):
        t_sp = _threshold_for_target_specificity(y[tr_idx], p[tr_idx], target_spec)
        t_se = _threshold_for_target_sensitivity(y[tr_idx], p[tr_idx], target_sens)
        pred_spec[va_idx] = p[va_idx] >= t_sp
        pred_sens[va_idx] = p[va_idx] >= t_se
    return pred_spec, pred_sens


def _binary_counts_from_preds(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    tp = float(np.sum((y == 1.0) & pred))
    fp = float(np.sum((y == 0.0) & pred))
    fn = float(np.sum((y == 1.0) & (~pred)))
    tn = float(np.sum((y == 0.0) & (~pred)))
    return {
        "sensitivity": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp),
        "ppv": _safe_div(tp, tp + fp),
        "npv": _safe_div(tn, tn + fn),
        "f1": _safe_div(2.0 * tp, 2.0 * tp + fp + fn),
        "alert_rate": _safe_div(tp + fp, float(y.size)),
    }


def compute_operating_point_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    *,
    class_names: Sequence[str] = PRIMARY_CLASSES,
    mask: np.ndarray | None = None,
    threshold: float = 0.5,
    target_spec: float = 0.95,
    target_sens: float = 0.90,
    oof_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute fixed-threshold, in-sample, and out-of-fold iso-Spec/Sens metrics."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")
    if not 0.0 < target_spec < 1.0 or not 0.0 < target_sens < 1.0:
        raise ValueError("target_spec and target_sens must lie in (0, 1)")

    y, z, vm = _validate_eval_arrays(y_true, logits, class_names, mask)
    probs = sigmoid_stable(z)

    rows: list[dict[str, object]] = []
    for c_idx, cls in enumerate(class_names):
        col_m = vm[:, c_idx]
        n_valid = int(np.sum(col_m))
        if n_valid == 0:
            continue
        yc = y[col_m, c_idx]
        pc = probs[col_m, c_idx]
        n_pos = int(np.sum(yc == 1.0))
        if n_pos == 0 or n_pos == n_valid:
            continue

        at_fixed = _binary_operating_counts(yc, pc, threshold)
        t_spec = _threshold_for_target_specificity(yc, pc, target_spec)
        at_spec = _binary_operating_counts(yc, pc, t_spec)
        t_sens = _threshold_for_target_sensitivity(yc, pc, target_sens)
        at_sens = _binary_operating_counts(yc, pc, t_sens)

        pred_spec_oof, pred_sens_oof = _oof_iso_threshold_predictions(
            yc,
            pc,
            target_spec=target_spec,
            target_sens=target_sens,
            n_folds=oof_folds,
            seed=seed + c_idx,
        )
        at_spec_oof = _binary_counts_from_preds(yc, pred_spec_oof)
        at_sens_oof = _binary_counts_from_preds(yc, pred_sens_oof)

        rows.append(
            {
                "class": cls,
                "n_valid": n_valid,
                "n_pos": n_pos,
                "prevalence": n_pos / n_valid,
                "threshold": threshold,
                "sensitivity_at_p50": at_fixed["sensitivity"],
                "specificity_at_p50": at_fixed["specificity"],
                "ppv_at_p50": at_fixed["ppv"],
                "npv_at_p50": at_fixed["npv"],
                "f1_at_p50": at_fixed["f1"],
                "alert_rate_at_p50": at_fixed["alert_rate"],
                "sens_at_spec95": at_spec["sensitivity"],
                "ppv_at_spec95": at_spec["ppv"],
                "spec_at_sens90": at_sens["specificity"],
                "ppv_at_sens90": at_sens["ppv"],
                "sens_at_spec95_oof": at_spec_oof["sensitivity"],
                "achieved_spec_at_95_oof": at_spec_oof["specificity"],
                "ppv_at_spec95_oof": at_spec_oof["ppv"],
                "spec_at_sens90_oof": at_sens_oof["specificity"],
                "achieved_sens_at_90_oof": at_sens_oof["sensitivity"],
            }
        )
    return pd.DataFrame(rows)


def compute_decision_curve(
    y_true: np.ndarray,
    logits: np.ndarray,
    *,
    class_names: Sequence[str] = PRIMARY_CLASSES,
    mask: np.ndarray | None = None,
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Compute Vickers & Elkin Net Benefit across clinical threshold probabilities.

    For each class and threshold probability ``pt in (0, 1)``:
        ``NB(pt) = TP / N - (FP / N) * (pt / (1 - pt))``
        ``NB_all(pt) = prevalence - (1 - prevalence) * (pt / (1 - pt))``
    """
    y, z, vm = _validate_eval_arrays(y_true, logits, class_names, mask)
    probs = sigmoid_stable(z)
    if thresholds is None:
        pt_arr = np.round(np.linspace(0.05, 0.50, 10), 4)
    else:
        pt_arr = np.asarray(thresholds, dtype=np.float64)
    if pt_arr.size == 0 or np.any((pt_arr <= 0.0) | (pt_arr >= 1.0)):
        raise ValueError("All DCA thresholds must lie strictly in (0, 1)")

    rows: list[dict[str, object]] = []
    for c_idx, cls in enumerate(class_names):
        col_m = vm[:, c_idx]
        n_valid = int(np.sum(col_m))
        if n_valid == 0:
            continue
        yc = y[col_m, c_idx]
        pc = probs[col_m, c_idx]
        n_pos = int(np.sum(yc == 1.0))
        if n_pos == 0 or n_pos == n_valid:
            continue
        prev = n_pos / n_valid
        for pt in pt_arr:
            odds = float(pt / (1.0 - pt))
            pred = pc >= pt
            tp_rate = float(np.sum((yc == 1.0) & pred)) / float(n_valid)
            fp_rate = float(np.sum((yc == 0.0) & pred)) / float(n_valid)
            nb_model = tp_rate - fp_rate * odds
            nb_all = prev - (1.0 - prev) * odds
            nb_none = 0.0
            nb_best_default = max(nb_all, nb_none)
            nia_per_100 = 100.0 * (nb_model - nb_all) / odds
            rows.append(
                {
                    "class": cls,
                    "threshold_pt": float(pt),
                    "prevalence": prev,
                    "net_benefit_model": nb_model,
                    "net_benefit_treat_all": nb_all,
                    "net_benefit_treat_none": nb_none,
                    "net_benefit_gain_over_default": nb_model - nb_best_default,
                    "net_interventions_avoided_per_100": nia_per_100,
                }
            )
    return pd.DataFrame(rows)


def assign_age_bands(age_years: Sequence[float] | np.ndarray) -> list[str]:
    """Map continuous age in years to standard adult clinical bands."""
    out: list[str] = []
    for val in np.asarray(age_years, dtype=np.float64):
        if not np.isfinite(val):
            out.append("Unknown")
        elif val < 50.0:
            out.append("<50")
        elif val < 70.0:
            out.append("50-69")
        else:
            out.append(">=70")
    return out


def compute_subgroup_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    subgroup_labels: Sequence[str],
    *,
    subgroup_axis: str,
    class_names: Sequence[str] = PRIMARY_CLASSES,
    mask: np.ndarray | None = None,
    min_group_size: int = 30,
) -> pd.DataFrame:
    """Compute discrimination and Van Calster calibration across demographic strata."""
    y, z, vm = _validate_eval_arrays(y_true, logits, class_names, mask)
    labels = np.asarray([str(s) for s in subgroup_labels])
    if labels.shape[0] != y.shape[0]:
        raise ValueError(
            f"subgroup_labels length ({labels.shape[0]}) != n_samples ({y.shape[0]})"
        )

    rows: list[dict[str, object]] = []
    for grp in list(dict.fromkeys(labels.tolist())):
        idx = labels == grp
        n_grp = int(np.sum(idx))
        if n_grp < min_group_size:
            continue
        _, macro = compute_multilabel_metrics(
            y[idx],
            z[idx],
            class_names=class_names,
            mask=vm[idx],
        )
        rows.append(
            {
                "subgroup_axis": subgroup_axis,
                "subgroup": grp,
                "n_records": n_grp,
                **macro,
            }
        )
    return pd.DataFrame(rows)


def compute_multilabel_alert_burden(
    y_true: np.ndarray,
    logits: np.ndarray,
    *,
    class_names: Sequence[str] = PRIMARY_CLASSES,
    mask: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Quantify multi-label alert volume, co-firing, and false-alert burden."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")
    y, z, vm = _validate_eval_arrays(y_true, logits, class_names, mask)
    probs = sigmoid_stable(z)
    preds = (probs >= threshold) & vm
    y_pos = (y == 1.0) & vm

    n_rows = y.shape[0]
    if n_rows == 0:
        return {
            "mean_alerts_per_ecg": float("nan"),
            "mean_true_labels_per_ecg": float("nan"),
            "pct_ge1_alert": float("nan"),
            "pct_ge2_alerts": float("nan"),
            "pct_ge2_true": float("nan"),
            "false_alert_rate_on_all_neg": float("nan"),
            "exact_match_rate": float("nan"),
        }

    pred_counts = np.sum(preds, axis=1)
    true_counts = np.sum(y_pos, axis=1)
    all_neg = true_counts == 0
    far_neg = (
        float(np.mean(pred_counts[all_neg] > 0)) if np.any(all_neg) else float("nan")
    )
    exact_match = float(np.mean(np.all((preds == y_pos) | (~vm), axis=1)))
    return {
        "mean_alerts_per_ecg": float(np.mean(pred_counts)),
        "mean_true_labels_per_ecg": float(np.mean(true_counts)),
        "pct_ge1_alert": float(100.0 * np.mean(pred_counts >= 1)),
        "pct_ge2_alerts": float(100.0 * np.mean(pred_counts >= 2)),
        "pct_ge2_true": float(100.0 * np.mean(true_counts >= 2)),
        "false_alert_rate_on_all_neg": far_neg,
        "exact_match_rate": exact_match,
    }


def _nanmean_axis0(arr: np.ndarray) -> np.ndarray:
    """Mean over axis 0 ignoring NaNs without emitting empty-slice warnings."""
    finite = np.isfinite(arr)
    cnt = np.sum(finite, axis=0)
    tot = np.sum(np.where(finite, arr, 0.0), axis=0)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _weighted_auroc_presorted_batch(
    y_desc: np.ndarray,
    distinct_tail_idx: np.ndarray,
    w_desc: np.ndarray,
) -> np.ndarray:
    """Exact batch weighted ROC-AUC on scores pre-sorted descending (matches sklearn)."""
    pos_w = w_desc * y_desc[None, :]
    neg_w = w_desc * (1.0 - y_desc)[None, :]
    tot_pos = np.sum(pos_w, axis=1)
    tot_neg = np.sum(neg_w, axis=1)
    valid = (tot_pos > 0.0) & (tot_neg > 0.0)
    tps = np.cumsum(pos_w, axis=1)[:, distinct_tail_idx]
    fps = np.cumsum(neg_w, axis=1)[:, distinct_tail_idx]
    zeros = np.zeros((w_desc.shape[0], 1), dtype=np.float64)
    tps_prev = np.concatenate([zeros, tps[:, :-1]], axis=1)
    fps_prev = np.concatenate([zeros, fps[:, :-1]], axis=1)
    area = np.sum(0.5 * (tps + tps_prev) * (fps - fps_prev), axis=1)
    denom = tot_pos * tot_neg
    return np.where(valid, area / np.where(valid, denom, 1.0), np.nan)


def _weighted_auroc_presorted(
    y_desc: np.ndarray,
    distinct_tail_idx: np.ndarray,
    w_desc: np.ndarray,
) -> float:
    """Exact weighted ROC-AUC on scores pre-sorted descending (matches sklearn)."""
    return float(
        _weighted_auroc_presorted_batch(y_desc, distinct_tail_idx, w_desc[None, :])[0]
    )


def _weighted_citl_intercept_batch(
    y: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    """Exact batch sample-weighted 1D convex CITL (slope=1) on [-20, 20]."""
    n_batch = int(w.shape[0])
    tot_w = np.sum(w, axis=1)
    y_bar = (w @ y) / np.maximum(tot_w, 1.0)
    valid = (tot_w > 0.0) & (y_bar > 0.0) & (y_bar < 1.0)
    out = np.full(n_batch, np.nan, dtype=np.float64)
    if not np.any(valid):
        return out

    g_lo = (w @ expit(-20.0 + z)) / np.maximum(tot_w, 1.0) - y_bar
    g_hi = (w @ expit(20.0 + z)) / np.maximum(tot_w, 1.0) - y_bar
    lo_sat = valid & (g_lo >= 0.0)
    hi_sat = valid & (~lo_sat) & (g_hi <= 0.0)
    out[lo_sat] = -20.0
    out[hi_sat] = 20.0

    act_idx = np.flatnonzero(valid & (~lo_sat) & (~hi_sat))
    if act_idx.size == 0:
        return out

    lo = np.full(act_idx.size, -20.0, dtype=np.float64)
    hi = np.full(act_idx.size, 20.0, dtype=np.float64)
    alpha = np.zeros(act_idx.size, dtype=np.float64)
    still = np.arange(act_idx.size, dtype=np.int64)

    for _ in range(40):
        if still.size == 0:
            break
        rows = act_idx[still]
        ws = w[rows]
        tw = tot_w[rows]
        yb = y_bar[rows]
        a_s = alpha[still]
        p = expit(a_s[:, None] + z[None, :])
        grad = np.sum(ws * p, axis=1) / tw - yb
        done = (np.abs(grad) < 1e-11) | ((hi[still] - lo[still]) < 1e-10)
        if np.all(done):
            break
        keep_mask = ~done
        still = still[keep_mask]
        grad_k = grad[keep_mask]
        ws_k = ws[keep_mask]
        tw_k = tw[keep_mask]
        p_k = p[keep_mask]
        a_k = alpha[still]

        neg = grad_k < 0.0
        lo[still] = np.where(neg, a_k, lo[still])
        hi[still] = np.where(neg, hi[still], a_k)
        hess = np.sum(ws_k * p_k * (1.0 - p_k), axis=1) / tw_k
        mid = 0.5 * (lo[still] + hi[still])
        cand = np.where(hess > 1e-12, a_k - grad_k / np.maximum(hess, 1e-12), mid)
        inside = (cand > lo[still]) & (cand < hi[still])
        alpha[still] = np.where(inside, cand, mid)

    out[act_idx] = alpha
    return out


def _weighted_citl_intercept(
    y: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
) -> float:
    """Exact sample-weighted 1D convex CITL (slope=1) on [-20, 20]."""
    return float(_weighted_citl_intercept_batch(y, z, w[None, :])[0])


def _weighted_ece_batch(
    y: np.ndarray,
    p: np.ndarray,
    bin_idx: np.ndarray,
    w: np.ndarray,
    n_bins: int = 15,
) -> np.ndarray:
    """Exact batch sample-weighted equal-width ECE matching compute_ece_and_ace."""
    tot_w = np.sum(w, axis=1)
    bin_oh = np.zeros((y.size, n_bins), dtype=np.float64)
    bin_oh[np.arange(y.size), bin_idx] = 1.0
    diff_bin = (w * (y - p)[None, :]) @ bin_oh
    return np.where(
        tot_w > 0.0, np.sum(np.abs(diff_bin), axis=1) / np.maximum(tot_w, 1.0), np.nan
    )


def _weighted_ece(
    y: np.ndarray,
    p: np.ndarray,
    bin_idx: np.ndarray,
    w: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Exact sample-weighted equal-width ECE matching compute_ece_and_ace."""
    return float(_weighted_ece_batch(y, p, bin_idx, w[None, :], n_bins=n_bins)[0])


def _ci95_bounds(samples: np.ndarray) -> tuple[float, float]:
    valid = samples[np.isfinite(samples)]
    if valid.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(valid, [2.5, 97.5]).tolist()
    return float(lo), float(hi)


def generate_cohort_cluster_bootstrap_weights(
    full_record_ids: Sequence[str],
    *,
    full_groups: Sequence[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, int], np.ndarray]:
    """Draw cohort-consistent cluster bootstrap multiplicities (B, n_groups).

    Sharing one ``(B, n_groups)`` draw per cohort guarantees every clinical,
    DCA, alert-burden, and subgroup CI uses identical overlapping-holdout
    cluster correlation structure as ``paired_bootstrap_across_replicates``.
    """
    n_full = len(full_record_ids)
    if n_full == 0:
        raise ValueError("full_record_ids must be non-empty")
    if n_boot < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot}")
    group_keys = (
        [str(g) for g in full_groups]
        if full_groups is not None
        else [str(r) for r in full_record_ids]
    )
    if len(group_keys) != n_full:
        raise ValueError("full_groups length must match full_record_ids")
    unique_groups = list(dict.fromkeys(group_keys))
    grp_to_idx = {g: i for i, g in enumerate(unique_groups)}
    rid_to_grp = {
        str(r): grp_to_idx[g] for r, g in zip(full_record_ids, group_keys, strict=True)
    }
    n_groups = len(unique_groups)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_groups, size=(n_boot, n_groups))
    g_counts = np.zeros((n_boot, n_groups), dtype=np.float64)
    for b in range(n_boot):
        g_counts[b] = np.bincount(draws[b], minlength=n_groups)
    return rid_to_grp, g_counts


def bootstrap_operating_alert_and_dca_cis(
    rep_items: Sequence[tuple[Sequence[str], np.ndarray, np.ndarray, np.ndarray]],
    rid_to_grp: dict[str, int],
    g_counts: np.ndarray,
    *,
    class_names: Sequence[str] = PRIMARY_CLASSES,
    threshold: float = 0.5,
    target_spec: float = 0.95,
    target_sens: float = 0.90,
    dca_thresholds: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
    focus_dca_classes: Sequence[str] = ("SB", "AF"),
    oof_folds: int = 5,
    seed: int = 42,
) -> dict[str, object]:
    """Vectorized cohort-consistent 95% CIs for operating points, alerts, and DCA."""
    n_boot = int(g_counts.shape[0])
    n_reps = len(rep_items)
    n_cls = len(class_names)
    pt_arr = np.asarray(dca_thresholds, dtype=np.float64)
    n_pts = int(pt_arr.size)
    cls_to_idx = {c: i for i, c in enumerate(class_names)}

    op_keys = (
        "sensitivity_at_p50",
        "specificity_at_p50",
        "ppv_at_p50",
        "f1_at_p50",
        "sens_at_spec95_oof",
        "spec_at_sens90_oof",
    )
    op_boot = {k: np.zeros((n_reps, n_boot), dtype=np.float64) for k in op_keys}
    alert_keys = (
        "mean_alerts_per_ecg",
        "false_alert_rate_on_all_neg",
        "exact_match_rate",
    )
    alert_boot = {k: np.zeros((n_reps, n_boot), dtype=np.float64) for k in alert_keys}
    dca_scopes = ("MACRO_6", *focus_dca_classes)
    dca_nb_boot = {
        sc: np.zeros((n_reps, n_boot, n_pts), dtype=np.float64) for sc in dca_scopes
    }
    dca_gain_boot = {
        sc: np.zeros((n_reps, n_boot, n_pts), dtype=np.float64) for sc in dca_scopes
    }

    for r_idx, (eval_rids, y_raw, z_raw, m_raw) in enumerate(rep_items):
        y, z, vm = _validate_eval_arrays(y_raw, z_raw, class_names, m_raw)
        probs = sigmoid_stable(z)
        grp_k = np.asarray([rid_to_grp[str(r)] for r in eval_rids], dtype=np.int64)
        W = g_counts[:, grp_k]  # (B, n_k)
        w_row_sum = np.sum(W, axis=1)

        # Alert burden indicators (n_k, 4) -> single BLAS matmul W @ M
        preds_50 = (probs >= threshold) & vm
        y_pos = (y == 1.0) & vm
        pred_cnt = np.sum(preds_50, axis=1).astype(np.float64)
        true_cnt = np.sum(y_pos, axis=1)
        all_neg = (true_cnt == 0).astype(np.float64)
        fa_on_neg = ((true_cnt == 0) & (pred_cnt > 0)).astype(np.float64)
        exact_m = np.all((preds_50 == y_pos) | (~vm), axis=1).astype(np.float64)
        a_mat = np.column_stack([pred_cnt, fa_on_neg, all_neg, exact_m])
        a_sum = W @ a_mat  # (B, 4)
        alert_boot["mean_alerts_per_ecg"][r_idx] = np.where(
            w_row_sum > 0.0, a_sum[:, 0] / np.maximum(w_row_sum, 1.0), np.nan
        )
        alert_boot["false_alert_rate_on_all_neg"][r_idx] = np.where(
            a_sum[:, 2] > 0.0, a_sum[:, 1] / np.maximum(a_sum[:, 2], 1.0), np.nan
        )
        alert_boot["exact_match_rate"][r_idx] = np.where(
            w_row_sum > 0.0, a_sum[:, 3] / np.maximum(w_row_sum, 1.0), np.nan
        )

        # Per-class operating points (p50 + OOF iso-Spec95/iso-Sens90) and DCA
        op_acc = {k: np.zeros(n_boot, dtype=np.float64) for k in op_keys}
        op_cnt = {k: np.zeros(n_boot, dtype=np.float64) for k in op_keys}
        dca_macro_nb = np.zeros((n_boot, n_pts), dtype=np.float64)
        dca_macro_gain = np.zeros((n_boot, n_pts), dtype=np.float64)
        dca_macro_cnt = np.zeros((n_boot, n_pts), dtype=np.float64)

        for c_idx in range(n_cls):
            col_m = vm[:, c_idx]
            if not np.any(col_m):
                continue
            yc = y[col_m, c_idx]
            pc = probs[col_m, c_idx]
            n_pos = int(np.sum(yc == 1.0))
            if n_pos == 0 or n_pos == yc.size:
                continue
            Wc = W[:, col_m]
            pred_50_c = pc >= threshold
            pred_sp_oof, pred_se_oof = _oof_iso_threshold_predictions(
                yc,
                pc,
                target_spec=target_spec,
                target_sens=target_sens,
                n_folds=oof_folds,
                seed=seed + c_idx,
            )
            ind_op = np.column_stack(
                [
                    (yc == 1.0) & pred_50_c,
                    (yc == 0.0) & pred_50_c,
                    (yc == 1.0) & (~pred_50_c),
                    (yc == 0.0) & (~pred_50_c),
                    (yc == 1.0) & pred_sp_oof,
                    (yc == 1.0) & (~pred_sp_oof),
                    (yc == 0.0) & (~pred_se_oof),
                    (yc == 0.0) & pred_se_oof,
                ]
            ).astype(np.float64)
            s_op = Wc @ ind_op  # (B, 8)
            tp, fp, fn, tn = s_op[:, 0], s_op[:, 1], s_op[:, 2], s_op[:, 3]
            tp_sp, fn_sp = s_op[:, 4], s_op[:, 5]
            tn_se, fp_se = s_op[:, 6], s_op[:, 7]

            vals_c = {
                "sensitivity_at_p50": np.where(
                    tp + fn > 0.0, tp / np.maximum(tp + fn, 1.0), np.nan
                ),
                "specificity_at_p50": np.where(
                    tn + fp > 0.0, tn / np.maximum(tn + fp, 1.0), np.nan
                ),
                "ppv_at_p50": np.where(
                    tp + fp > 0.0, tp / np.maximum(tp + fp, 1.0), np.nan
                ),
                "f1_at_p50": np.where(
                    2.0 * tp + fp + fn > 0.0,
                    2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1.0),
                    np.nan,
                ),
                "sens_at_spec95_oof": np.where(
                    tp_sp + fn_sp > 0.0, tp_sp / np.maximum(tp_sp + fn_sp, 1.0), np.nan
                ),
                "spec_at_sens90_oof": np.where(
                    tn_se + fp_se > 0.0, tn_se / np.maximum(tn_se + fp_se, 1.0), np.nan
                ),
            }
            for k, arr_v in vals_c.items():
                ok = np.isfinite(arr_v)
                op_acc[k] += np.where(ok, arr_v, 0.0)
                op_cnt[k] += ok.astype(np.float64)

            # DCA across all thresholds simultaneously via one matmul
            pos_mat = ((yc[:, None] == 1.0) & (pc[:, None] >= pt_arr[None, :])).astype(
                np.float64
            )
            fp_mat = ((yc[:, None] == 0.0) & (pc[:, None] >= pt_arr[None, :])).astype(
                np.float64
            )
            y_w = Wc @ yc  # (B,)
            n_w = np.sum(Wc, axis=1)  # (B,)
            prev_b = np.where(n_w > 0.0, y_w / np.maximum(n_w, 1.0), np.nan)[:, None]
            tp_r = (Wc @ pos_mat) / np.maximum(n_w[:, None], 1.0)
            fp_r = (Wc @ fp_mat) / np.maximum(n_w[:, None], 1.0)
            odds = (pt_arr / (1.0 - pt_arr))[None, :]
            nb_m = np.where(n_w[:, None] > 0.0, tp_r - fp_r * odds, np.nan)
            nb_all = prev_b - (1.0 - prev_b) * odds
            nb_gain = nb_m - np.maximum(nb_all, 0.0)

            ok_dca = np.isfinite(nb_m) & np.isfinite(nb_gain)
            dca_macro_nb += np.where(ok_dca, nb_m, 0.0)
            dca_macro_gain += np.where(ok_dca, nb_gain, 0.0)
            dca_macro_cnt += ok_dca.astype(np.float64)
            for fc in focus_dca_classes:
                if cls_to_idx.get(fc) == c_idx:
                    dca_nb_boot[fc][r_idx] = nb_m
                    dca_gain_boot[fc][r_idx] = nb_gain

        for k in op_keys:
            op_boot[k][r_idx] = np.where(
                op_cnt[k] > 0.0, op_acc[k] / np.maximum(op_cnt[k], 1.0), np.nan
            )
        dca_nb_boot["MACRO_6"][r_idx] = np.where(
            dca_macro_cnt > 0.0, dca_macro_nb / np.maximum(dca_macro_cnt, 1.0), np.nan
        )
        dca_gain_boot["MACRO_6"][r_idx] = np.where(
            dca_macro_cnt > 0.0, dca_macro_gain / np.maximum(dca_macro_cnt, 1.0), np.nan
        )

    op_cis = {k: _ci95_bounds(_nanmean_axis0(op_boot[k])) for k in op_keys}
    alert_cis = {k: _ci95_bounds(_nanmean_axis0(alert_boot[k])) for k in alert_keys}
    dca_cis: dict[tuple[str, float], tuple[float, float, float, float]] = {}
    for sc in dca_scopes:
        nb_mean_b = _nanmean_axis0(dca_nb_boot[sc])  # (B, n_pts)
        gain_mean_b = _nanmean_axis0(dca_gain_boot[sc])
        for p_idx, pt in enumerate(pt_arr):
            nb_lo, nb_hi = _ci95_bounds(nb_mean_b[:, p_idx])
            gn_lo, gn_hi = _ci95_bounds(gain_mean_b[:, p_idx])
            dca_cis[(sc, round(float(pt), 3))] = (nb_lo, nb_hi, gn_lo, gn_hi)
    return {"operating": op_cis, "alert": alert_cis, "dca": dca_cis}


def bootstrap_subgroup_fairness_cis(
    rep_items: Sequence[
        tuple[Sequence[str], np.ndarray, np.ndarray, np.ndarray, Sequence[str]]
    ],
    rid_to_grp: dict[str, int],
    g_counts: np.ndarray,
    *,
    class_names: Sequence[str] = PRIMARY_CLASSES,
    min_group_size: int = 30,
    n_bins: int = 15,
    chunk_size: int = 250,
) -> dict[str, dict[str, tuple[float, float]]]:
    """Vectorized cohort-consistent 95% CIs for subgroup AUROC, |CITL|, and ECE."""
    n_boot = int(g_counts.shape[0])
    n_reps = len(rep_items)
    n_cls = len(class_names)

    # Discover all valid subgroup names present across replicates
    subgroups: list[str] = []
    for _, _, _, _, sg_labels in rep_items:
        arr = np.asarray([str(s) for s in sg_labels])
        for grp in list(dict.fromkeys(arr.tolist())):
            if int(np.sum(arr == grp)) >= min_group_size and grp not in subgroups:
                subgroups.append(grp)

    out_cis: dict[str, dict[str, tuple[float, float]]] = {}
    for grp in subgroups:
        auc_rep = np.full((n_reps, n_boot), np.nan, dtype=np.float64)
        citl_rep = np.full((n_reps, n_boot), np.nan, dtype=np.float64)
        ece_rep = np.full((n_reps, n_boot), np.nan, dtype=np.float64)

        for r_idx, (eval_rids, y_raw, z_raw, m_raw, sg_labels) in enumerate(rep_items):
            y, z, vm = _validate_eval_arrays(y_raw, z_raw, class_names, m_raw)
            sg_arr = np.asarray([str(s) for s in sg_labels])
            sel = sg_arr == grp
            if int(np.sum(sel)) < min_group_size:
                continue
            yg = y[sel]
            zg = np.clip(z[sel], -20.0, 20.0)
            pg = sigmoid_stable(z[sel])
            vmg = vm[sel]
            rids_g = [str(r) for r, keep in zip(eval_rids, sel, strict=True) if keep]
            grp_idx = np.asarray([rid_to_grp[r] for r in rids_g], dtype=np.int64)
            Wg = g_counts[:, grp_idx]  # (B, n_g)

            auc_sum = np.zeros(n_boot, dtype=np.float64)
            auc_cnt = np.zeros(n_boot, dtype=np.float64)
            citl_sum = np.zeros(n_boot, dtype=np.float64)
            citl_cnt = np.zeros(n_boot, dtype=np.float64)
            ece_sum = np.zeros(n_boot, dtype=np.float64)
            ece_cnt = np.zeros(n_boot, dtype=np.float64)

            for c_idx in range(n_cls):
                cm = vmg[:, c_idx]
                if not np.any(cm):
                    continue
                yc = yg[cm, c_idx]
                n_pos = int(np.sum(yc == 1.0))
                if n_pos == 0 or n_pos == yc.size:
                    continue
                zc = zg[cm, c_idx]
                pc = pg[cm, c_idx]
                order = np.argsort(-pc, kind="mergesort")
                p_desc = pc[order]
                y_desc = yc[order]
                distinct = np.flatnonzero(np.diff(p_desc))
                tail_idx = np.concatenate(
                    [distinct, np.array([p_desc.size - 1], dtype=np.int64)]
                )
                bin_c = np.minimum((pc * n_bins).astype(np.int64), n_bins - 1)
                Wc = Wg[:, cm]

                for start in range(0, n_boot, chunk_size):
                    end = min(start + chunk_size, n_boot)
                    W_ch = Wc[start:end]
                    auc_v = _weighted_auroc_presorted_batch(
                        y_desc, tail_idx, W_ch[:, order]
                    )
                    citl_v = np.abs(_weighted_citl_intercept_batch(yc, zc, W_ch))
                    ece_v = _weighted_ece_batch(yc, pc, bin_c, W_ch, n_bins=n_bins)

                    ok_a = np.isfinite(auc_v)
                    auc_sum[start:end] += np.where(ok_a, auc_v, 0.0)
                    auc_cnt[start:end] += ok_a.astype(np.float64)

                    ok_c = np.isfinite(citl_v)
                    citl_sum[start:end] += np.where(ok_c, citl_v, 0.0)
                    citl_cnt[start:end] += ok_c.astype(np.float64)

                    ok_e = np.isfinite(ece_v)
                    ece_sum[start:end] += np.where(ok_e, ece_v, 0.0)
                    ece_cnt[start:end] += ok_e.astype(np.float64)

            auc_rep[r_idx] = np.where(
                auc_cnt > 0.0, auc_sum / np.maximum(auc_cnt, 1.0), np.nan
            )
            citl_rep[r_idx] = np.where(
                citl_cnt > 0.0, citl_sum / np.maximum(citl_cnt, 1.0), np.nan
            )
            ece_rep[r_idx] = np.where(
                ece_cnt > 0.0, ece_sum / np.maximum(ece_cnt, 1.0), np.nan
            )

        out_cis[grp] = {
            "macro_auroc": _ci95_bounds(_nanmean_axis0(auc_rep)),
            "macro_abs_citl": _ci95_bounds(_nanmean_axis0(citl_rep)),
            "macro_ece": _ci95_bounds(_nanmean_axis0(ece_rep)),
        }
    return out_cis


__all__ = [
    "assign_age_bands",
    "bootstrap_operating_alert_and_dca_cis",
    "bootstrap_subgroup_fairness_cis",
    "compute_decision_curve",
    "compute_multilabel_alert_burden",
    "compute_operating_point_metrics",
    "compute_subgroup_metrics",
    "generate_cohort_cluster_bootstrap_weights",
]
