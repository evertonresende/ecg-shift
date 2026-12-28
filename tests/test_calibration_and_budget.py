"""Gate 1 unit and negative tests for label accounting, paired draws, L1 EM, and L2 BCTS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg_shift.constants import INDEPENDENT_8_LEADS, PRIMARY_CLASSES
from ecg_shift.data import write_packed_shard
from ecg_shift.evaluation import compute_van_calster_calibration, sigmoid_stable
from ecg_shift.training import (
    LabelBudgetExceededError,
    LabelBudgetLedger,
    LockedCohortAccessError,
    SourceTrainConfig,
    apply_bcts,
    apply_saerens_prior_shift,
    fit_bcts,
    generate_paired_target_draws,
    load_cohort_shards_in_memory,
    saerens_em_prior_shift,
)


def test_label_budget_ledger_enforces_exact_budget_and_g12ec_lock() -> None:
    """Enforce strict target label accounting and block premature G12EC access."""
    # G12EC locked test cohort must be rejected by default.
    with pytest.raises(LockedCohortAccessError):
        LabelBudgetLedger(target_site="G12EC", budget_n=256)
    with pytest.raises(LockedCohortAccessError):
        LabelBudgetLedger(target_site="georgia_locked_test", budget_n=0)

    # Explicit unlock succeeds (for Phase 4 only after protocol freeze).
    unlocked = LabelBudgetLedger(
        target_site="G12EC", budget_n=256, allow_locked_g12ec=True
    )
    assert unlocked.n_spent == 0

    # Strict budget N = 4: reading same IDs for train + calibration counts once;
    # reading a 5th distinct ID (e.g. hidden val/threshold split) must raise.
    ledger = LabelBudgetLedger(target_site="Chapman-Shaoxing", budget_n=4)
    assert ledger.record_read(["JS00001", "JS00002", "JS00003"], purpose="train") == 3
    assert ledger.record_read(["JS00001", "JS00004"], purpose="calibration") == 4
    with pytest.raises(LabelBudgetExceededError, match="exceeded"):
        ledger.record_read(["JS00005"], purpose="threshold")
    # Zero side effect on failed read: spent remains 4.
    assert ledger.n_spent == 4
    summary = ledger.summary()
    assert summary["n_spent"] == 4
    assert summary["by_purpose"] == {
        "train": 3,
        "val": 0,
        "calibration": 2,
        "threshold": 0,
    }

    # Zero-budget ledger (L0/L1) blocks any target label read.
    zero_ledger = LabelBudgetLedger(target_site="Chapman-Shaoxing", budget_n=0)
    with pytest.raises(LabelBudgetExceededError):
        zero_ledger.record_read(["JS00001"], purpose="val")


def test_paired_target_draws_are_deterministic_disjoint_and_nested() -> None:
    """Paired draws must be deterministic, disjoint from eval, and nested across N."""
    rids = [f"JS{i:05d}" for i in range(1, 3001)]
    draws_a = generate_paired_target_draws(rids, seed=42)
    draws_b = generate_paired_target_draws(rids, seed=42)
    assert draws_a == draws_b
    assert len(draws_a) == 5 + 5 + 3

    by_key = {(d.budget, d.replicate): d for d in draws_a}
    for rep in range(3):
        d256 = by_key[(256, rep)]
        d1024 = by_key[(1024, rep)]
        dpool = by_key[("pool", rep)]
        assert len(d256.adapt_ids) == 256
        assert len(d1024.adapt_ids) == 1024
        assert len(dpool.adapt_ids) == 1500
        # Identical evaluation holdout across nested budgets for replicate rep.
        assert d256.eval_ids == d1024.eval_ids == dpool.eval_ids
        # Strictly disjoint from evaluation holdout.
        assert set(dpool.adapt_ids).isdisjoint(dpool.eval_ids)
        # Nested adaptation prefixes reduce Monte Carlo variance.
        assert d1024.adapt_ids[:256] == d256.adapt_ids
        assert dpool.adapt_ids[:1024] == d1024.adapt_ids

    with pytest.raises(ValueError, match="duplicates"):
        generate_paired_target_draws(["JS00001", "JS00001"])
    with pytest.raises(ValueError, match="positive int"):
        generate_paired_target_draws(rids, budgets=(-5,))
    with pytest.raises(ValueError, match="non-empty"):
        generate_paired_target_draws(rids, budgets=())


def test_saerens_em_recovers_target_prior_without_labels() -> None:
    """L1 Saerens EM must recover shifted target prevalence using zero target labels."""
    rng = np.random.default_rng(17)
    n = 8_000
    pi_source = np.array([0.05, 0.03, 0.04, 0.04, 0.03, 0.03], dtype=np.float64)
    pi_target = np.array([0.20, 0.38, 0.16, 0.04, 0.03, 0.05], dtype=np.float64)

    # Simulate label shift: p(x | y) invariant across sites -> Bayes-optimal source
    # logits equal true target log-odds shifted by log-odds(pi_s) - log-odds(pi_t).
    y_t = rng.binomial(1, pi_target[None, :], size=(n, 6)).astype(np.float64)
    # Generate discriminative class-conditional Gaussian scores with exact likelihood ratio.
    mu = 2.0
    x = rng.normal(loc=np.where(y_t == 1.0, mu, 0.0), scale=1.0)
    log_lr = mu * x - 0.5 * mu**2
    source_logits = log_lr + np.log(pi_source / (1.0 - pi_source))[None, :]

    em = saerens_em_prior_shift(source_logits, pi_source, is_logits=True)
    assert all(em.converged)
    assert np.max(np.abs(em.estimated_target_priors - pi_target)) < 0.02

    # Inductive application via apply_saerens_prior_shift matches in-sample shift exactly.
    inductive = apply_saerens_prior_shift(source_logits[:100], em)
    assert np.allclose(inductive, em.adjusted_logits[:100], atol=1e-12)

    # Calibration intercept (CITL) on heavily shifted SB (0.03 -> 0.38) should collapse to ~0.
    vc_before = compute_van_calster_calibration(y_t[:, 1], source_logits[:, 1])
    vc_after = compute_van_calster_calibration(y_t[:, 1], em.adjusted_logits[:, 1])
    assert abs(vc_before.citl_intercept) > 2.0
    assert abs(vc_after.citl_intercept) < 0.15

    # Reject out-of-range values when caller claims probabilities (is_logits=False).
    with pytest.raises(ValueError, match="probabilities in \\[0, 1\\]"):
        saerens_em_prior_shift(source_logits, pi_source, is_logits=False)


def test_bcts_fixes_temperature_and_class_biases_with_masking() -> None:
    """L2 BCTS (C+1=7 params) must recover temperature + per-class bias shifts."""
    rng = np.random.default_rng(21)
    n = 6_000
    c = len(PRIMARY_CLASSES)
    true_z = rng.normal(loc=-0.8, scale=1.5, size=(n, c))
    y = rng.binomial(1, sigmoid_stable(true_z)).astype(np.float64)

    # Distort logits with shared temperature T=2.2 and class-specific biases.
    true_biases = np.array([0.0, 1.4, -0.9, 0.5, -0.4, 0.8], dtype=np.float64)
    miscal_z = 2.2 * (true_z - true_biases[None, :])

    # Mask class 0 (AF on Ningbo) to verify masked classes keep zero bias cleanly.
    mask = np.ones((n, c), dtype=bool)
    mask[:, 0] = False
    y_masked = y.copy()
    y_masked[:, 0] = np.nan

    params = fit_bcts(miscal_z, y_masked, mask=mask, l2_reg=1e-5)
    assert params.converged
    assert params.n_classes == 6
    assert params.nll_after < params.nll_before
    assert abs(params.temperature - 2.2) < 0.15
    assert params.bias[0] == 0.0
    for idx in range(1, c):
        assert abs(params.bias[idx] - true_biases[idx]) < 0.15

    cal_z = apply_bcts(miscal_z, params)
    vc = compute_van_calster_calibration(y[:, 1], cal_z[:, 1])
    assert abs(vc.citl_intercept) < 0.1
    assert abs(vc.slope - 1.0) < 0.1

    # BCTS with LabelBudgetLedger enforcement and zero-positive active class (N=256 edge).
    ledger = LabelBudgetLedger(target_site="Chapman-Shaoxing", budget_n=32)
    y_small = y[:32].copy()
    y_small[:, 4] = 0.0  # Simulate 0 positives for rare class LBBB
    rids_small = [f"JS{i:05d}" for i in range(1, 33)]
    params_small = fit_bcts(
        miscal_z[:32], y_small, ledger=ledger, record_ids=rids_small
    )
    assert ledger.n_spent == 32
    assert np.isfinite(params_small.temperature) and params_small.temperature > 0.0
    with pytest.raises(LabelBudgetExceededError):
        fit_bcts(
            miscal_z[32:34],
            y[32:34],
            ledger=ledger,
            record_ids=["JS00033", "JS00034"],
        )


def test_load_cohort_shards_in_memory_aligns_and_masks(tmp_path: Path) -> None:
    """Load packed float16 shards aligned by record_id with Ningbo AF masking."""
    rng = np.random.default_rng(5)
    sig = rng.normal(0.0, 0.2, size=(4, len(INDEPENDENT_8_LEADS), 2500)).astype(
        np.float32
    )
    shard_dir = tmp_path / "shards"
    write_packed_shard(
        shard_dir / "ningbo_shard_0000.npz",
        sig,
        ["JS11001", "JS11002", "JS11003", "JS11004"],
    )

    idx_path = tmp_path / "idx.parquet"
    pd.DataFrame(
        [
            {
                "record_id": f"JS1100{i}",
                "signal_valid": i != 4,
                "qa_reason": "ok" if i != 4 else "flat_or_zero:V1",
                "shard_file": "ningbo_shard_0000.npz" if i != 4 else None,
                "shard_row": i - 1 if i != 4 else -1,
            }
            for i in range(1, 5)
        ]
    ).to_parquet(idx_path, index=False)

    man_path = tmp_path / "man.parquet"
    rows = []
    for i, age in [(1, 65.0), (2, 12.0), (3, 70.0), (4, 55.0)]:
        row: dict[str, object] = {
            "record_id": f"JS1100{i}",
            "site": "Ningbo",
            "split": "diagnostic",
            "age_years": age,
            "af_or_afl": i % 2,
        }
        for cls in PRIMARY_CLASSES:
            row[cls] = None if cls == "AF" else (i % 2)
            row[f"mask_{cls}"] = 0 if cls == "AF" else 1
        rows.append(row)
    pd.DataFrame(rows).to_parquet(man_path, index=False)

    bundle = load_cohort_shards_in_memory(shard_dir, idx_path, man_path)
    assert bundle.record_ids == ("JS11001", "JS11002", "JS11003")
    assert bundle.signals_f16.shape == (3, 8, 2500)
    assert bundle.signals_f16.dtype == np.float16
    assert np.all(bundle.masks[:, 0] == 0.0)
    assert np.all(bundle.masks[:, 1:] == 1.0)

    adults = load_cohort_shards_in_memory(shard_dir, idx_path, man_path, min_age=18.0)
    assert adults.record_ids == ("JS11001", "JS11003")

    # Config validation and locked G12EC shard guard checks
    g12_man = tmp_path / "g12_man.parquet"
    pd.DataFrame(
        [
            {
                "record_id": "JS11001",
                "site": "G12EC",
                "split": "locked_test",
                "age_years": 60.0,
                "af_or_afl": 0,
                **{cls: 0 for cls in PRIMARY_CLASSES},
                **{f"mask_{cls}": 1 for cls in PRIMARY_CLASSES},
            }
        ]
    ).to_parquet(g12_man, index=False)
    with pytest.raises(LockedCohortAccessError):
        load_cohort_shards_in_memory(shard_dir, idx_path, g12_man)

    with pytest.raises(ValueError, match="epochs"):
        SourceTrainConfig(epochs=0)
    with pytest.raises(ValueError, match="grad_accum_steps"):
        SourceTrainConfig(grad_accum_steps=0)
    with pytest.raises(ValueError, match="encoder_lr"):
        SourceTrainConfig(encoder_lr=-1e-4)
