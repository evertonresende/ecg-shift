"""Unit and negative tests for shift decomposition, Holm-Bonferroni, L2/L3/L5 CPU, and Gate 2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg_shift.constants import PRIMARY_CLASSES
from ecg_shift.evaluation import (
    compute_reliability_bins,
    decompose_sb_error_by_hr_zone,
    holm_bonferroni_adjust,
    plot_adaptation_ladder,
    plot_reliability_grid,
    sigmoid_stable,
    wilson_binomial_ci,
)
from ecg_shift.protocol import (
    ProtocolFreezeError,
    verify_g12ec_unlock_gate,
    write_gate2_lockfile,
)
from ecg_shift.training import (
    AdaptationTrainConfig,
    CohortTensorBundle,
    LabelBudgetExceededError,
    LabelBudgetLedger,
    PairedTargetDraw,
    run_l2_bcts_adaptation,
    subset_bundle_by_record_ids,
    summarize_ladder_replicates,
    validate_draw_disjointness,
)


def test_holm_bonferroni_and_wilson_ci() -> None:
    """Verify exact step-down Holm-Bonferroni adjustment and Wilson CI bounds."""
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02], atol=1e-12)

    adj_nan = holm_bonferroni_adjust([0.02, float("nan"), 0.01])
    assert np.isnan(adj_nan[1])
    assert np.allclose([adj_nan[0], adj_nan[2]], [0.02, 0.02], atol=1e-12)

    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        holm_bonferroni_adjust([-0.01, 0.2])
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        holm_bonferroni_adjust([1.5])

    lo, hi = wilson_binomial_ci(50, 100)
    assert 0.39 < lo < 0.42 and 0.58 < hi < 0.61
    lo0, hi0 = wilson_binomial_ci(0, 100)
    assert lo0 == 0.0 and 0.02 < hi0 < 0.05
    lo1, hi1 = wilson_binomial_ci(100, 100)
    assert hi1 == 1.0 and 0.95 < lo1 < 0.98
    with pytest.raises(ValueError, match="Invalid binomial"):
        wilson_binomial_ci(11, 10)
    with pytest.raises(ValueError, match="z must be finite"):
        wilson_binomial_ci(5, 10, z=-1.0)


def test_decompose_sb_error_by_hr_zone_isolates_policy_disagreement() -> None:
    """False negatives concentrated in 50-60 bpm must be isolated to policy zone."""
    hr = np.array([42.0, 46.0, 52.0, 55.0, 58.0, 59.0, 72.0, 85.0])
    # Chinese guideline: all HR < 60 labeled SB
    y_sb = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    # PTB-XL trained model predicts SB only for deep bradycardia (< 50 bpm)
    logits_sb = np.array([2.5, 1.8, -1.2, -1.5, -2.0, -2.2, -3.5, -4.0])

    df = decompose_sb_error_by_hr_zone(hr, y_sb, logits_sb, threshold=0.5).set_index(
        "hr_zone"
    )
    assert df.loc["deep_brady_lt_50", "sensitivity"] == 1.0
    assert df.loc["deep_brady_lt_50", "fn_count"] == 0
    assert df.loc["policy_zone_50_to_60", "fn_count"] == 4
    assert df.loc["policy_zone_50_to_60", "share_of_all_fn_pct"] == 100.0
    assert df.loc["norm_or_tachy_ge_60", "specificity"] == 1.0
    assert pd.isna(df.loc["policy_zone_50_to_60", "share_of_all_fp_pct"])

    # Empty zone with total_fn > 0 should report 0.0% FN share (not NaN); non-binary raises.
    df_no_deep = decompose_sb_error_by_hr_zone(
        hr[2:], y_sb[2:], logits_sb[2:]
    ).set_index("hr_zone")
    assert df_no_deep.loc["deep_brady_lt_50", "share_of_all_fn_pct"] == 0.0

    with pytest.raises(ValueError, match="binary"):
        decompose_sb_error_by_hr_zone(hr, np.array([2.0] + [0.0] * 7), logits_sb)
    with pytest.raises(ValueError, match="identical length"):
        decompose_sb_error_by_hr_zone(hr[:3], y_sb, logits_sb)


def test_reliability_bins_and_phase3_plots(tmp_path: Path) -> None:
    """Compute reliability bins and render reliability grid + adaptation ladder PNGs."""
    rng = np.random.default_rng(11)
    n = 500
    c = len(PRIMARY_CLASSES)
    z = rng.normal(-0.5, 1.3, size=(n, c))
    y = rng.binomial(1, sigmoid_stable(z)).astype(np.float64)
    mask = np.ones((n, c), dtype=bool)
    mask[:, 0] = False  # Simulate Ningbo masked AF panel

    bins_q = compute_reliability_bins(
        y[:, 1], sigmoid_stable(z[:, 1]), strategy="quantile"
    )
    bins_u = compute_reliability_bins(
        y[:, 1], sigmoid_stable(z[:, 1]), strategy="uniform"
    )
    assert len(bins_q) == 10 and int(bins_q["count"].sum()) == n
    assert int(bins_u["count"].sum()) == n

    p_rel = plot_reliability_grid(
        y,
        {"L0": z + 1.0, "L2 (BCTS)": z},
        PRIMARY_CLASSES,
        tmp_path / "rel.png",
        mask=mask,
    )
    assert p_rel.is_file() and p_rel.stat().st_size > 10_000

    rep_df = pd.DataFrame(
        [
            {
                "eval_cohort": "Chapman-Shaoxing",
                "method": m,
                "budget": b,
                "macro_auroc": 0.88 + 0.02 * i,
                "macro_auprc": 0.72 + 0.02 * i,
                "macro_brier": 0.09 - 0.01 * i,
                "macro_ece": 0.08 - 0.01 * i,
                "macro_abs_cal_intercept_citl": 1.1 - 0.25 * i,
                "macro_abs_cal_slope_err": 0.25 - 0.04 * i,
            }
            for m in ("ecg_jepa_L4_arm_S", "xresnet_L2_bcts")
            for i, b in enumerate(["0", "256", "1024", "pool"])
            for _ in range(2)
        ]
    )
    summary_df = summarize_ladder_replicates(rep_df)
    p_lad = plot_adaptation_ladder(summary_df, tmp_path / "ladder.png")
    assert p_lad.is_file() and p_lad.stat().st_size > 10_000

    # Single-replicate stratum must report SD = NaN, never 0.0.
    one_rep = summarize_ladder_replicates(rep_df.iloc[:1])
    assert pd.isna(one_rep.loc[0, "macro_auroc_sd"])


def test_adaptation_cpu_helpers_and_l2_bcts_ledger() -> None:
    """Verify disjointness guard, bundle slicing, and L2 BCTS budget enforcement."""
    rng = np.random.default_rng(7)
    n = 60
    rids = tuple(f"JS{i:05d}" for i in range(1, n + 1))
    z = rng.normal(-0.5, 1.4, size=(n, 6)).astype(np.float32)
    y = rng.binomial(1, sigmoid_stable(z)).astype(np.float32)
    bundle = CohortTensorBundle(
        site="Chapman-Shaoxing",
        split="dev",
        record_ids=rids,
        patient_ids=rids,
        signals_f16=np.zeros((n, 8, 10), dtype=np.float16),
        labels=y,
        masks=np.ones((n, 6), dtype=np.float32),
        age_years=np.full(n, 60.0, dtype=np.float32),
        af_or_afl=y[:, 0].copy(),
    )

    # Overlapping, empty, or budget-mismatched draws must raise
    bad_draw = PairedTargetDraw(
        budget=20, replicate=0, adapt_ids=rids[:20], eval_ids=rids[19:]
    )
    with pytest.raises(ValueError, match="overlap"):
        validate_draw_disjointness(bad_draw)
    with pytest.raises(ValueError, match="non-empty"):
        validate_draw_disjointness(
            PairedTargetDraw(budget="pool", replicate=0, adapt_ids=(), eval_ids=rids)
        )
    with pytest.raises(ValueError, match="budget"):
        validate_draw_disjointness(
            PairedTargetDraw(
                budget=10, replicate=0, adapt_ids=rids[:5], eval_ids=rids[5:]
            )
        )

    # Ledger that previously touched an eval ID must fail fast.
    leaked_ledger = LabelBudgetLedger(target_site="Chapman-Shaoxing", budget_n=30)
    leaked_ledger.record_read([rids[25]], purpose="val")
    draw_check = PairedTargetDraw(
        budget=20, replicate=0, adapt_ids=rids[:20], eval_ids=rids[20:]
    )
    with pytest.raises(ValueError, match="evaluation record IDs"):
        run_l2_bcts_adaptation(bundle, z, draw_check, leaked_ledger)

    sub = subset_bundle_by_record_ids(bundle, [rids[5], rids[1]])
    assert sub.record_ids == (rids[5], rids[1])
    with pytest.raises(KeyError):
        subset_bundle_by_record_ids(bundle, ["JS99999"])

    draw = PairedTargetDraw(
        budget=20, replicate=0, adapt_ids=rids[:20], eval_ids=rids[20:]
    )
    ledger = LabelBudgetLedger(target_site="Chapman-Shaoxing", budget_n=20)
    outcome, params = run_l2_bcts_adaptation(bundle, z * 2.0 + 1.0, draw, ledger)
    assert outcome.n_labels_spent == 20
    assert outcome.eval_logits.shape == (40, 6)
    assert outcome.n_trainable_params == 7
    assert params.n_classes == 6

    # Exceeding budget raises immediately
    tiny_ledger = LabelBudgetLedger(target_site="Chapman-Shaoxing", budget_n=10)
    with pytest.raises(LabelBudgetExceededError):
        run_l2_bcts_adaptation(bundle, z, draw, tiny_ledger)

    with pytest.raises(ValueError, match="lora_r"):
        AdaptationTrainConfig(lora_r=0)


def test_gate2_protocol_freeze_lock_and_tamper_detection(tmp_path: Path) -> None:
    """Repository G12EC gate must be locked while DRAFT; frozen gate catches tampering."""
    repo_root = Path(__file__).resolve().parents[1]
    # Current repo PROTOCOL.md and configs/frozen_g12ec.yaml are DRAFT -> MUST fail.
    with pytest.raises(ProtocolFreezeError):
        verify_g12ec_unlock_gate(
            protocol_path=repo_root / "PROTOCOL.md",
            config_path=repo_root / "configs" / "frozen_g12ec.yaml",
            lockfile_path=repo_root / "configs" / "frozen_g12ec_lock.json",
        )

    proto = tmp_path / "PROTOCOL.md"
    cfg = tmp_path / "frozen_g12ec.yaml"
    lock = tmp_path / "frozen_g12ec_lock.json"

    valid_sha = "a" * 64
    valid_cfg = json.loads(
        (repo_root / "configs" / "frozen_g12ec.yaml").read_text(encoding="utf-8")
    )
    valid_cfg["status"] = "FROZEN"
    valid_cfg["source_checkpoints"]["xresnet1d101_sha256"] = valid_sha
    valid_cfg["source_checkpoints"]["ecg_jepa_ft_sha256"] = valid_sha
    for k, v in list(valid_cfg["frozen_adaptation_hyperparameters"].items()):
        if isinstance(v, str) and "TBD" in v:
            valid_cfg["frozen_adaptation_hyperparameters"][k] = 0.001

    # 1. DRAFT + substring spoof of FROZEN in body must fail.
    proto.write_text(
        "# Proto\n> **Protocol Status:** `DRAFT`\nNote: set **Protocol Status:** `FROZEN` later.\n",
        encoding="utf-8",
    )
    cfg.write_text(json.dumps(valid_cfg), encoding="utf-8")
    with pytest.raises(ProtocolFreezeError, match="DRAFT"):
        write_gate2_lockfile(protocol_path=proto, config_path=cfg, lockfile_path=lock)

    # 2. Unresolved TBD inside PROTOCOL.md must fail even if status is FROZEN.
    proto.write_text(
        "# Proto\n> **Protocol Status:** `FROZEN`\nLR is TBD_after_phase3.\n",
        encoding="utf-8",
    )
    with pytest.raises(ProtocolFreezeError, match="placeholders"):
        write_gate2_lockfile(protocol_path=proto, config_path=cfg, lockfile_path=lock)

    # 3. Lowercase TBD inside config or bad checkpoint SHA-256 must fail.
    proto.write_text(
        "# Proto\n> **Protocol Status:** `FROZEN`\nAll set.\n", encoding="utf-8"
    )
    bad_cfg = json.loads(json.dumps(valid_cfg))
    bad_cfg["frozen_adaptation_hyperparameters"]["L4_lora_lr"] = "TBD_after_phase3"
    cfg.write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises(ProtocolFreezeError, match="TBD/null"):
        write_gate2_lockfile(protocol_path=proto, config_path=cfg, lockfile_path=lock)

    bad_sha_cfg = json.loads(json.dumps(valid_cfg))
    bad_sha_cfg["source_checkpoints"]["xresnet1d101_sha256"] = "not-a-sha"
    cfg.write_text(json.dumps(bad_sha_cfg), encoding="utf-8")
    with pytest.raises(ProtocolFreezeError, match="64-hex SHA-256"):
        write_gate2_lockfile(protocol_path=proto, config_path=cfg, lockfile_path=lock)

    # 4. Fully valid frozen bundle passes Gate 2 verification.
    cfg.write_text(json.dumps(valid_cfg), encoding="utf-8")
    write_gate2_lockfile(protocol_path=proto, config_path=cfg, lockfile_path=lock)
    res = verify_g12ec_unlock_gate(
        protocol_path=proto, config_path=cfg, lockfile_path=lock
    )
    assert len(res.protocol_sha256) == 64
    assert res.config["inference"]["h4_non_inferiority_margin_auroc"] == 0.01

    # 5. Any post-freeze tamper or corrupt lockfile must fail with ProtocolFreezeError.
    tampered = json.loads(json.dumps(valid_cfg))
    tampered["frozen_adaptation_hyperparameters"]["L4_lora_lr"] = 0.002
    cfg.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ProtocolFreezeError, match="SHA-256 mismatch"):
        verify_g12ec_unlock_gate(
            protocol_path=proto, config_path=cfg, lockfile_path=lock
        )
    cfg.write_text(json.dumps(valid_cfg), encoding="utf-8")
    lock.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ProtocolFreezeError, match="corrupt JSON"):
        verify_g12ec_unlock_gate(
            protocol_path=proto, config_path=cfg, lockfile_path=lock
        )


def test_plot_sb_hr_zone_decomposition_writes_png(tmp_path: Path) -> None:
    """SB HR-zone error decomposition plot must write a non-empty PNG cleanly."""
    from ecg_shift.evaluation import plot_sb_hr_zone_decomposition

    hr = np.array([45.0, 47.0, 52.0, 55.0, 58.0, 68.0, 75.0])
    y_sb = np.array([1, 1, 1, 1, 1, 0, 0], dtype=np.float64)
    df0 = decompose_sb_error_by_hr_zone(
        hr, y_sb, np.array([2.0, 1.5, -1.0, -1.2, -0.8, -2.5, -3.0])
    )
    df0.insert(0, "method", "JEPA L0")
    df1 = decompose_sb_error_by_hr_zone(
        hr, y_sb, np.array([2.5, 2.0, 0.8, 0.6, 0.5, -2.0, -2.5])
    )
    df1.insert(0, "method", "JEPA L2 BCTS")
    out = plot_sb_hr_zone_decomposition(
        pd.concat([df0, df1], ignore_index=True),
        tmp_path / "sb_hr_decomp.png",
    )
    assert out.is_file() and out.stat().st_size > 1000
