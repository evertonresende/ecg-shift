"""Unit and negative tests for Phase 2 metrics, Van Calster calibration, and probes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg_shift.constants import PRIMARY_CLASSES
from ecg_shift.evaluation import (
    compute_ece_and_ace,
    compute_multilabel_metrics,
    compute_van_calster_calibration,
    evaluate_site_probe,
    paired_bootstrap_across_replicates,
    paired_bootstrap_delta,
    plot_phase2_calibration_and_site_probe,
    plot_phase2_l0_shift,
    sigmoid_stable,
)


def test_van_calster_calibration_recovers_slope_and_intercept() -> None:
    """Verify exact recovery of calibration intercept and slope on synthetic logits."""
    rng = np.random.default_rng(42)
    n = 12_000
    true_logits = rng.normal(loc=-1.0, scale=1.6, size=n)
    y = rng.binomial(1, sigmoid_stable(true_logits)).astype(np.float64)

    # Well-calibrated logits -> CITL ~ 0, slope ~ 1.
    vc_good = compute_van_calster_calibration(y, true_logits)
    assert vc_good.converged
    assert abs(vc_good.citl_intercept) < 0.08
    assert abs(vc_good.slope - 1.0) < 0.08

    # Overconfident logits (2 * z) -> calibration slope ~ 0.5.
    vc_over = compute_van_calster_calibration(y, 2.0 * true_logits)
    assert vc_over.converged
    assert abs(vc_over.slope - 0.5) < 0.06

    # Positive logit bias (+1.5) -> CITL intercept ~ -1.5.
    vc_shift = compute_van_calster_calibration(y, true_logits + 1.5)
    assert vc_shift.converged
    assert abs(vc_shift.citl_intercept - (-1.5)) < 0.08

    # Degenerate all-zero target returns NaN cleanly without crashing.
    vc_deg = compute_van_calster_calibration(np.zeros(50), rng.normal(size=50))
    assert not vc_deg.converged
    assert np.isnan(vc_deg.slope)


def test_multilabel_metrics_respects_ningbo_af_mask() -> None:
    """Masked Ningbo AF column must be excluded from macro metrics completely."""
    rng = np.random.default_rng(7)
    n = 600
    c = len(PRIMARY_CLASSES)
    true_z = rng.normal(loc=-0.5, scale=1.4, size=(n, c))
    y = rng.binomial(1, sigmoid_stable(true_z)).astype(np.float64)

    # Corrupt AF column with NaN and mask it out (simulating Ningbo).
    y_masked = y.copy()
    y_masked[:, 0] = np.nan
    mask = np.ones((n, c), dtype=bool)
    mask[:, 0] = False

    pc_df, macro = compute_multilabel_metrics(
        y_masked, true_z, class_names=PRIMARY_CLASSES, mask=mask
    )
    assert macro["n_active_classes"] == 5.0
    assert pc_df.loc[0, "class"] == "AF"
    assert pc_df.loc[0, "n_valid"] == 0
    assert pd.isna(pc_df.loc[0, "auroc"])
    assert 0.70 < macro["macro_auroc"] < 0.98
    assert macro["macro_ece"] < 0.08
    assert macro["macro_ace"] < 0.08

    ece, ace = compute_ece_and_ace(y[:, 1], sigmoid_stable(true_z[:, 1]))
    assert 0.0 <= ece <= 1.0 and 0.0 <= ace <= 1.0

    # Negative tests: non-finite logits or mismatched shapes must raise.
    bad_z = true_z.copy()
    bad_z[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_multilabel_metrics(y, bad_z)
    with pytest.raises(ValueError, match="matching 2D"):
        compute_multilabel_metrics(y[:, :3], true_z)


def test_paired_bootstrap_delta_detects_superior_model() -> None:
    """Paired bootstrap CI must detect a genuine macro-AUROC improvement."""
    rng = np.random.default_rng(123)
    n = 400
    c = len(PRIMARY_CLASSES)
    true_z = rng.normal(0.0, 1.5, size=(n, c))
    y = rng.binomial(1, sigmoid_stable(true_z)).astype(np.float64)

    weak_logits = true_z + rng.normal(0.0, 2.5, size=(n, c))
    strong_logits = true_z + rng.normal(0.0, 0.3, size=(n, c))

    res = paired_bootstrap_delta(
        y,
        weak_logits,
        strong_logits,
        metric="macro_auroc",
        n_boot=200,
        seed=42,
    )
    assert res.delta > 0.05
    assert res.ci_low > 0.0
    assert 0.0 < res.p_value < 0.05
    assert res.n_boot_valid == 200

    # Cluster bootstrap (by patient_id) + Ningbo AF mask + macro_brier.
    mask = np.ones((n, c), dtype=bool)
    mask[:, 0] = False
    y_masked = y.copy()
    y_masked[:, 0] = np.nan
    groups = [f"p{i // 2}" for i in range(n)]
    res_brier = paired_bootstrap_delta(
        y_masked,
        weak_logits,
        strong_logits,
        metric="macro_brier",
        mask=mask,
        groups=groups,
        n_boot=100,
        seed=42,
    )
    assert res_brier.delta < 0.0
    assert res_brier.ci_high < 0.0
    assert 0.0 < res_brier.p_value <= 1.0

    # Cohort-consistent replicate-averaged paired bootstrap across 3 overlapping splits.
    rids = [f"r{i:04d}" for i in range(n)]
    rep_evals = [
        (rids[:200], weak_logits[:200], strong_logits[:200]),
        (rids[100:300], weak_logits[100:300], strong_logits[100:300]),
        (rids[200:], weak_logits[200:], strong_logits[200:]),
    ]
    res_multi = paired_bootstrap_across_replicates(
        rids,
        y_masked,
        mask,
        rep_evals,
        metric="macro_auroc",
        full_groups=groups,
        n_boot=100,
        seed=42,
    )
    assert res_multi.delta > 0.05
    assert res_multi.ci_low > 0.0
    assert 0.0 < res_multi.p_value < 0.05
    assert res_multi.n_boot_valid == 100

    # Non-binary targets or NaN ECE inputs must fail explicitly.
    bad_y = y.copy()
    bad_y[0, 1] = 2.0
    with pytest.raises(ValueError, match="binary"):
        compute_multilabel_metrics(bad_y, strong_logits)
    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_ece_and_ace(np.array([0.0, 1.0]), np.array([0.2, np.nan]))


def test_site_probe_separable_vs_random_embeddings() -> None:
    """Site probe achieves high AUROC on site-clustered embeddings and chance on noise."""
    rng = np.random.default_rng(99)
    sites = (
        ["PTB-XL"] * 40 + ["Chapman-Shaoxing"] * 40 + ["Ningbo"] * 40 + ["MIMIC"] * 40
    )
    means = np.array(
        [[0, 0, 0, 0], [4, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0]], dtype=float
    )
    emb_sep = np.vstack([rng.normal(loc=m, scale=0.6, size=(40, 4)) for m in means])
    res_sep = evaluate_site_probe(
        emb_sep, sites, representation="separable", n_splits=4
    )
    assert res_sep.accuracy > 0.95
    assert res_sep.macro_ovr_auroc > 0.98
    assert res_sep.n_sites == 4

    emb_noise = rng.normal(size=(160, 4))
    res_noise = evaluate_site_probe(
        emb_noise, sites, representation="noise", n_splits=4
    )
    assert res_noise.accuracy < 0.45

    with pytest.raises(ValueError, match="at least 2 distinct hospitals"):
        evaluate_site_probe(emb_noise[:20], ["PTB-XL"] * 20, representation="one")


def test_phase2_plots_render_png(tmp_path: Path) -> None:
    """Phase 2 summary and calibration/site-probe plots render valid PNG files."""
    summary_df = pd.DataFrame(
        [
            {
                "model": "xresnet1d101",
                "rung": "L0",
                "eval_cohort": "PTB-XL (test)",
                "macro_auroc": 0.93,
                "macro_abs_cal_intercept_citl": 0.10,
            },
            {
                "model": "xresnet1d101",
                "rung": "L0",
                "eval_cohort": "Chapman-Shaoxing",
                "macro_auroc": 0.87,
                "macro_abs_cal_intercept_citl": 1.15,
            },
            {
                "model": "xresnet1d101",
                "rung": "L1_saerens_em",
                "eval_cohort": "Chapman-Shaoxing",
                "macro_auroc": 0.87,
                "macro_abs_cal_intercept_citl": 0.40,
            },
            {
                "model": "ecg_jepa_ft",
                "rung": "L0",
                "eval_cohort": "PTB-XL (test)",
                "macro_auroc": 0.95,
                "macro_abs_cal_intercept_citl": 0.08,
            },
            {
                "model": "ecg_jepa_ft",
                "rung": "L0",
                "eval_cohort": "Chapman-Shaoxing",
                "macro_auroc": 0.92,
                "macro_abs_cal_intercept_citl": 0.85,
            },
        ]
    )
    per_class_df = pd.DataFrame(
        [
            {
                "model": m,
                "rung": "L0",
                "eval_cohort": "Chapman-Shaoxing",
                "class": cls,
                "auroc": 0.90 if m == "ecg_jepa_ft" else 0.85,
            }
            for m in ("xresnet1d101", "ecg_jepa_ft")
            for cls in PRIMARY_CLASSES
        ]
    )
    site_probe_df = pd.DataFrame(
        [
            {
                "representation": "ECG-JEPA (SSL)",
                "accuracy": 0.94,
                "macro_ovr_auroc": 0.99,
            },
            {
                "representation": "XResNet1D101",
                "accuracy": 0.89,
                "macro_ovr_auroc": 0.97,
            },
        ]
    )

    p1 = plot_phase2_l0_shift(summary_df, per_class_df, tmp_path / "l0.png")
    p2 = plot_phase2_calibration_and_site_probe(
        summary_df, site_probe_df, tmp_path / "cal_probe.png"
    )
    assert p1.is_file() and p1.stat().st_size > 10_000
    assert p2.is_file() and p2.stat().st_size > 10_000


def test_fast_citl_matches_scipy_lbfgsb_across_regimes() -> None:
    """Safeguarded 1D Newton-Bisection CITL matches L-BFGS-B across shift regimes."""
    from scipy.optimize import minimize
    from scipy.special import expit, log_expit

    from ecg_shift.evaluation.metrics import _fit_citl_intercept_fast

    rng = np.random.default_rng(123)
    for shift in (-8.5, -1.2, 0.0, 2.3, 7.8, 12.5):
        z = rng.normal(loc=-shift, scale=2.5, size=2000)
        y = (rng.random(2000) < expit(z + shift)).astype(np.float64)
        fast_a, ok = _fit_citl_intercept_fast(y, z)
        assert ok

        def obj(
            params: np.ndarray, y_arr: np.ndarray = y, z_arr: np.ndarray = z
        ) -> tuple[float, np.ndarray]:
            eta = float(params[0]) + z_arr
            nll = -float(
                np.mean(y_arr * log_expit(eta) + (1.0 - y_arr) * log_expit(-eta))
            )
            grad = np.array([float(np.mean(expit(eta) - y_arr))], dtype=np.float64)
            return nll, grad

        ref = minimize(
            obj,
            x0=np.array([0.0]),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-20.0, 20.0)],
            options={"ftol": 1e-15, "gtol": 1e-12},
        )
        assert abs(fast_a - float(ref.x[0])) < 1e-7
        assert abs(float(np.mean(expit(fast_a + z))) - float(np.mean(y))) < 1e-10
