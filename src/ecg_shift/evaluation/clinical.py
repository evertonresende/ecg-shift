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


def compute_operating_point_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    *,
    class_names: Sequence[str] = PRIMARY_CLASSES,
    mask: np.ndarray | None = None,
    threshold: float = 0.5,
    target_spec: float = 0.95,
    target_sens: float = 0.90,
) -> pd.DataFrame:
    """Compute fixed-threshold and iso-specificity/sensitivity operating metrics."""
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


__all__ = [
    "assign_age_bands",
    "compute_decision_curve",
    "compute_multilabel_alert_burden",
    "compute_operating_point_metrics",
    "compute_subgroup_metrics",
]
