"""Regression and negative tests for MIT-level statistical, clinical, and I/O upgrades."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import wfdb

from ecg_shift.constants import CANONICAL_12_LEADS, PRIMARY_CLASSES
from ecg_shift.data import (
    benchmark_record_storage_formats,
    roundtrip_flac_516,
    verify_wfdb_metadata_fidelity,
)
from ecg_shift.evaluation import (
    assign_age_bands,
    bootstrap_operating_alert_and_dca_cis,
    bootstrap_subgroup_fairness_cis,
    compute_decision_curve,
    compute_ece_and_ace,
    compute_multilabel_alert_burden,
    compute_operating_point_metrics,
    compute_reliability_bins,
    compute_subgroup_metrics,
    compute_van_calster_calibration,
    generate_cohort_cluster_bootstrap_weights,
    paired_bootstrap_non_inferiority,
    plot_decision_curves,
    plot_fair_l5_ablation,
    plot_multiseed_3arch_summary,
    plot_subgroup_fairness,
    plot_track_b_codec_comparison,
    sigmoid_stable,
)
from ecg_shift.evaluation.clinical import (
    _weighted_auroc_presorted,
    _weighted_citl_intercept,
    _weighted_ece,
)
from ecg_shift.models import InceptionTime1DConfig
from ecg_shift.training import (
    SaerensEMResult,
    apply_saerens_prior_shift,
    split_adapt_ids_for_internal_val,
)


def test_citl_boundary_saturation_marks_unconverged_and_ece_rejects_bad_probs() -> None:
    """CITL at +/-20 boundary must report converged=False; ECE rejects probs outside [0,1]."""
    y = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float64)
    extreme_logits = np.array([-20.0, -20.0, -20.0, -20.0], dtype=np.float64)
    vc = compute_van_calster_calibration(y, extreme_logits)
    assert not vc.converged

    with pytest.raises(ValueError, match="probabilities in \\[0, 1\\]"):
        compute_ece_and_ace(np.array([0.0, 1.0]), np.array([-0.2, 0.5]))
    with pytest.raises(ValueError, match="probabilities in \\[0, 1\\]"):
        compute_ece_and_ace(np.array([0.0, 1.0]), np.array([0.2, 1.25]))


def test_saerens_em_require_converged_guard() -> None:
    """apply_saerens_prior_shift raises when require_converged=True and any class fails."""
    fake = SaerensEMResult(
        adjusted_logits=np.zeros((4, 2)),
        estimated_target_priors=np.array([0.1, 0.2]),
        source_priors=np.array([0.1, 0.2]),
        delta_logits=np.array([0.0, 0.0]),
        n_iters=(10, 1000),
        converged=(True, False),
    )
    with pytest.raises(RuntimeError, match="did not converge"):
        apply_saerens_prior_shift(np.zeros((4, 2)), fake, require_converged=True)


def test_paired_bootstrap_non_inferiority_margin_logic() -> None:
    """Exact margin-based NI test passes when B matches A and fails when B degrades."""
    rng = np.random.default_rng(7)
    n = 400
    c = len(PRIMARY_CLASSES)
    z = rng.normal(0.0, 1.6, size=(n, c))
    y = rng.binomial(1, sigmoid_stable(z)).astype(np.float64)
    rids = [f"r{i:04d}" for i in range(n)]

    z_good = z + rng.normal(0.0, 0.3, size=(n, c))
    z_near = z + rng.normal(0.0, 0.32, size=(n, c))
    z_bad = z + rng.normal(0.0, 3.0, size=(n, c))

    res_pass = paired_bootstrap_non_inferiority(
        rids,
        y,
        None,
        [
            (rids[:200], z_good[:200], z_near[:200]),
            (rids[200:], z_good[200:], z_near[200:]),
        ],
        margin=0.05,
        n_boot=200,
        seed=42,
    )
    assert res_pass.passed_one_sided_95
    assert res_pass.passed_two_sided_95
    assert res_pass.p_value_margin < 0.05
    assert res_pass.ci_low_one_sided_95 >= res_pass.ci_low_two_sided_95

    res_fail = paired_bootstrap_non_inferiority(
        rids,
        y,
        None,
        [(rids[:200], z_good[:200], z_bad[:200])],
        margin=0.01,
        n_boot=200,
        seed=42,
    )
    assert not res_fail.passed_one_sided_95
    assert res_fail.p_value_margin > 0.50

    with pytest.raises(ValueError, match="margin must be finite and > 0"):
        paired_bootstrap_non_inferiority(
            rids, y, None, [(rids, z_good, z_near)], margin=0.0
        )


def test_clinical_utility_dca_operating_points_and_subgroups() -> None:
    """Decision curves, operating points, alert burden, and subgroup audit work cleanly."""
    rng = np.random.default_rng(11)
    n = 600
    c = len(PRIMARY_CLASSES)
    z_true = rng.normal(-1.2, 1.5, size=(n, c))
    y = rng.binomial(1, sigmoid_stable(z_true)).astype(np.float64)
    z_miscal = z_true - 2.5  # strong under-prediction shift

    op_cal = compute_operating_point_metrics(y, z_true)
    op_bad = compute_operating_point_metrics(y, z_miscal)
    assert len(op_cal) == c
    assert float(op_cal["f1_at_p50"].mean()) > float(op_bad["f1_at_p50"].mean())

    dca_cal = compute_decision_curve(y, z_true, thresholds=[0.10, 0.20, 0.30])
    dca_bad = compute_decision_curve(y, z_miscal, thresholds=[0.10, 0.20, 0.30])
    assert float(dca_cal["net_benefit_model"].mean()) > float(
        dca_bad["net_benefit_model"].mean()
    )

    sex = ["Male"] * 300 + ["Female"] * 300
    ages = np.concatenate(
        [rng.uniform(25, 49, 200), rng.uniform(50, 69, 200), rng.uniform(70, 88, 200)]
    )
    sg_sex = compute_subgroup_metrics(y, z_true, sex, subgroup_axis="sex")
    sg_age = compute_subgroup_metrics(
        y, z_true, assign_age_bands(ages), subgroup_axis="age_band"
    )
    assert set(sg_sex["subgroup"]) == {"Male", "Female"}
    assert set(sg_age["subgroup"]) == {"<50", "50-69", ">=70"}

    burden = compute_multilabel_alert_burden(y, z_true)
    assert 0.0 <= burden["exact_match_rate"] <= 1.0
    assert burden["mean_alerts_per_ecg"] >= 0.0


def test_inceptiontime1d_config_and_internal_val_split() -> None:
    """InceptionTime1DConfig validates inputs and internal val split is disjoint."""
    cfg = InceptionTime1DConfig()
    assert cfg.in_channels == 8
    assert cfg.block_out_channels == 256
    assert cfg.embedding_dim == 512

    with pytest.raises(ValueError, match="positive odd integers"):
        InceptionTime1DConfig(kernel_sizes=(10, 19, 39))
    with pytest.raises(ValueError, match="in_channels"):
        InceptionTime1DConfig(in_channels=3)

    ids = [f"rec_{i:04d}" for i in range(100)]
    tr, va = split_adapt_ids_for_internal_val(ids, val_fraction=0.15, seed=42)
    assert len(va) == 15 and len(tr) == 85
    assert set(tr).isdisjoint(va)
    assert set(tr) | set(va) == set(ids)


def test_wfdb_flac_metadata_fidelity_edge_cases_and_codec_benchmark(
    tmp_path: Path,
) -> None:
    """Verify FLAC metadata fidelity, 16-ch split, 24-bit, corrupt rejection, and codecs."""
    rng = np.random.default_rng(99)
    n_frames = 1000
    # 1. Non-zero baseline, odd ADC gain, comments, and multi-codec comparison (12-lead)
    sig12 = rng.integers(-3000, 3000, size=(n_frames, 12), dtype=np.int16)
    src12 = tmp_path / "rec12"
    wfdb.write_signals(
        src12,
        sig12,
        fs=500,
        channel_names=list(CANONICAL_12_LEADS),
        units=["mV"] * 12,
        formats="16",
        adc_gain=[333.5] * 12,
        baseline=[125] * 12,
        comments=["Age: 64", "Sex: Female", "Dx: 164889003"],
        kind="digital",
        missing="none",
    )
    rt12 = roundtrip_flac_516(
        src12,
        tmp_path / "rec12_flac",
        assert_bit_exact=True,
        assert_metadata_exact=True,
    )
    assert rt12.bit_exact and rt12.mask_exact and rt12.metadata_exact

    orig = wfdb.read_record(src12, layout="uniform", kind="digital")
    reloaded = wfdb.read_record(
        tmp_path / "rec12_flac", layout="uniform", kind="digital"
    )
    mf = verify_wfdb_metadata_fidelity(orig, reloaded)
    assert mf.all_exact

    # Multi-codec benchmark (16, 212, 516, gzip, FLAC levels)
    bench_rows = benchmark_record_storage_formats(
        src12, tmp_path / "codec_bench", include_flac_levels=(0.0, 0.5, 1.0)
    )
    codecs = {r.codec: r for r in bench_rows}
    assert (
        "wfdb_16" in codecs
        and "wfdb_flac_516" in codecs
        and "wfdb_16_gzip_l6" in codecs
    )
    assert codecs["wfdb_flac_516"].bit_exact and codecs["wfdb_flac_516"].metadata_exact
    # Raw soundfile FLAC-level rows do not roundtrip WFDB .hea metadata (metadata_exact=None).
    assert codecs["flac_level_0.00"].bit_exact
    assert codecs["flac_level_0.00"].metadata_exact is None
    # Format 212 must flag lossy clipping / overflow rejection when int16 exceeds [-2048, 2047]
    assert not codecs["wfdb_212"].bit_exact

    # 2. >12 channels (16 channels -> 2 FLAC files of 8+8)
    sig16 = rng.integers(-500, 500, size=(n_frames, 16), dtype=np.int16)
    src16 = tmp_path / "rec16"
    wfdb.write_signals(
        src16,
        sig16,
        fs=500,
        channel_names=[f"CH{i}" for i in range(16)],
        units=["mV"] * 16,
        formats="16",
        adc_gain=[1000.0] * 16,
        baseline=[0] * 16,
        kind="digital",
        missing="none",
    )
    rt16 = roundtrip_flac_516(
        src16,
        tmp_path / "rec16_flac",
        assert_bit_exact=True,
        assert_metadata_exact=True,
    )
    assert rt16.n_channels == 16 and len(rt16.data_files) == 2

    # 3. 24-bit FLAC format 524 roundtrip
    sig24 = rng.integers(-500_000, 500_000, size=(n_frames, 4), dtype=np.int32)
    src24 = tmp_path / "rec24"
    wfdb.write_signals(
        src24,
        sig24,
        fs=250,
        channel_names=["I", "II", "V1", "V2"],
        units=["mV"] * 4,
        formats="24",
        adc_gain=[10000.0] * 4,
        baseline=[0] * 4,
        kind="digital",
        missing="none",
    )
    rt24 = roundtrip_flac_516(
        src24,
        tmp_path / "rec24_flac",
        assert_bit_exact=True,
        assert_metadata_exact=True,
        target_format="524",
    )
    assert (
        rt24.bit_exact and rt24.metadata_exact and rt24.storage_formats == ("524",) * 4
    )

    # 4. Corrupt / truncated FLAC file must fail explicitly on read
    corrupt_dat = tmp_path / rt12.data_files[0]
    corrupt_dat.write_bytes(corrupt_dat.read_bytes()[:48])
    with pytest.raises((ValueError, RuntimeError, OSError)):
        wfdb.read_record(tmp_path / "rec12_flac", layout="uniform", kind="digital")

    # 5. Negative tests for benchmark_record_storage_formats failure guards (F8):
    # (a) 24-bit input overflowing int16 must report bit_exact=False & metadata_exact=None on flac_level
    # and raise RuntimeError when format 16 baseline cannot represent >16-bit values.
    with pytest.raises(RuntimeError, match="WFDB format 16 baseline output missing"):
        benchmark_record_storage_formats(
            src24, tmp_path / "bench24_fail", include_flac_levels=(0.0,)
        )

    # (b) Explicitly test fits_i16=False on flac_level when source exceeds int16 range
    # by monkeypatching wfdb_16 write path via a 16-bit header + >16-bit digital array.
    sig_overflow_test = rng.integers(
        -40_000, 40_000, size=(n_frames, 4), dtype=np.int32
    )
    src24_small = tmp_path / "rec24_ovf"
    wfdb.write_signals(
        src24_small,
        sig_overflow_test,
        fs=250,
        channel_names=["I", "II", "V1", "V2"],
        units=["mV"] * 4,
        formats="24",
        adc_gain=[1000.0] * 4,
        baseline=[0] * 4,
        kind="digital",
        missing="none",
    )
    # Create dummy _wfdb_16 baseline so benchmark exercises the flac_level >16-bit path
    ovf_dir = tmp_path / "bench_ovf_flac"
    ovf_dir.mkdir()
    (ovf_dir / "rec24_ovf_wfdb_16.hea").write_text("rec24_ovf_wfdb_16 4 250 1000\n")
    (ovf_dir / "rec24_ovf_wfdb_16.dat").write_bytes(b"\x00" * 16)
    ovf_rows = {
        r.codec: r
        for r in benchmark_record_storage_formats(
            src24_small, ovf_dir, include_flac_levels=(0.0,)
        )
    }
    assert not ovf_rows["flac_level_0.00"].bit_exact
    assert ovf_rows["flac_level_0.00"].metadata_exact is None


def test_merged_tie_reliability_and_new_publication_plots(tmp_path: Path) -> None:
    """Merged-tie bins remove vertical artifacts and all new plots render cleanly."""
    import pandas as pd

    y_ties = np.array([0.0] * 80 + [1.0] * 20, dtype=np.float64)
    p_ties = np.array([1e-5] * 60 + [0.2] * 20 + [0.8] * 20, dtype=np.float64)
    b_raw = compute_reliability_bins(y_ties, p_ties, n_bins=10, merge_ties=False)
    b_merged = compute_reliability_bins(y_ties, p_ties, n_bins=10, merge_ties=True)
    assert len(b_merged) < len(b_raw)
    assert int(b_merged["count"].sum()) == 100

    dca_df = pd.DataFrame(
        [
            {
                "cohort": "G12EC",
                "method": m,
                "class": c,
                "threshold_pt": pt,
                "net_benefit_model": 0.08 - 0.05 * pt,
                "net_benefit_ci95_low": 0.075 - 0.05 * pt,
                "net_benefit_ci95_high": 0.085 - 0.05 * pt,
                "net_benefit_treat_all": 0.05 - 0.5 * pt,
            }
            for m in ("JEPA L0 (N=0)", "JEPA L2 BCTS (N=256)", "JEPA L4 Arm S (pool)")
            for c in ("MACRO_6", "SB", "AF")
            for pt in (0.05, 0.15, 0.30, 0.50)
        ]
    )
    p_dca = plot_decision_curves(dca_df, tmp_path / "dca.png", cohort="G12EC")
    assert p_dca.is_file() and p_dca.stat().st_size > 10_000

    fair_df = pd.DataFrame(
        [
            {
                "cohort": "G12EC",
                "method": m,
                "subgroup_axis": axis,
                "subgroup": grp,
                "macro_auroc": 0.96,
                "macro_auroc_ci95_low": 0.95,
                "macro_auroc_ci95_high": 0.97,
                "macro_abs_citl": 0.20,
                "macro_abs_citl_ci95_low": 0.15,
                "macro_abs_citl_ci95_high": 0.25,
            }
            for m in ("JEPA L0 (N=0)", "JEPA L4 Arm S (pool)")
            for axis, grps in [
                ("sex", ("Male", "Female")),
                ("age_band", ("<50", "50-69", ">=70")),
            ]
            for grp in grps
        ]
    )
    p_fair = plot_subgroup_fairness(fair_df, tmp_path / "fair.png", cohort="G12EC")
    assert p_fair.is_file() and p_fair.stat().st_size > 10_000

    l5_df = pd.DataFrame(
        [
            {
                "eval_cohort": "Chapman-Shaoxing",
                "method": m,
                "macro_auroc_mean": 0.985,
                "macro_abs_citl_mean": 0.15,
                "macro_abs_slope_err_mean": 0.12,
            }
            for m in (
                "ecg_jepa_L3_linear",
                "ecg_jepa_L4_arm_S_fixed",
                "ecg_jepa_L5_fixed_8ep",
                "ecg_jepa_L5_fair_es_bcts",
            )
        ]
    )
    p_l5 = plot_fair_l5_ablation(l5_df, tmp_path / "l5.png")
    assert p_l5.is_file() and p_l5.stat().st_size > 10_000

    codec_df = pd.DataFrame(
        [
            {
                "dataset": ds,
                "codec": c,
                "overall_ratio": 3.5,
                "bit_mask_exact_pct": 100.0 if c != "wfdb_212" else 72.0,
                "warm_read_p50_ms": 2.5,
                "cold_read_p50_ms": 4.2,
            }
            for ds in ("PTB-XL", "MIMIC-IV-ECG")
            for c in ("wfdb_16", "wfdb_212", "wfdb_16_gzip_l6", "wfdb_flac_516")
        ]
    )
    p_cod = plot_track_b_codec_comparison(codec_df, tmp_path / "codecs.png")
    assert p_cod.is_file() and p_cod.stat().st_size > 10_000

    ms_rows = []
    for cohort, buds in [
        ("PTB-XL (test)", [("L0", "0")]),
        ("Chapman-Shaoxing", [("L0", "0"), ("L2_bcts", "256"), ("L3_linear", "pool")]),
        ("Ningbo", [("L0", "0"), ("L2_bcts", "256"), ("L3_linear", "pool")]),
    ]:
        for fam in ("ecg_jepa", "xresnet1d101", "inceptiontime1d"):
            for suf, bud in buds:
                ms_rows.append(
                    {
                        "eval_cohort": cohort,
                        "model_family": fam,
                        "method": f"{fam}_{suf}",
                        "budget": bud,
                        "macro_auroc_mean": 0.985,
                        "macro_auroc_sd": 0.002,
                        "macro_abs_citl_mean": 0.35 if suf != "L0" else 2.0,
                        "macro_abs_citl_sd": 0.05,
                    }
                )
        if cohort != "PTB-XL (test)":
            ms_rows.append(
                {
                    "eval_cohort": cohort,
                    "model_family": "ecg_jepa",
                    "method": "ecg_jepa_L4_arm_S",
                    "budget": "pool",
                    "macro_auroc_mean": 0.992,
                    "macro_auroc_sd": 0.001,
                    "macro_abs_citl_mean": 0.25,
                    "macro_abs_citl_sd": 0.03,
                }
            )
    p_ms = plot_multiseed_3arch_summary(pd.DataFrame(ms_rows), tmp_path / "ms.png")
    assert p_ms.is_file() and p_ms.stat().st_size > 10_000


def test_oof_operating_points_and_exact_weighted_bootstrap_cis() -> None:
    """Verify OOF thresholds, exact weighted math parity, and cohort-consistent CIs."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(123)
    n = 300
    z_vec = np.round(rng.normal(-0.8, 1.4, size=n), 1)  # deliberate ties
    p_vec = sigmoid_stable(z_vec)
    y_vec = rng.binomial(1, p_vec).astype(np.float64)
    w_int = rng.integers(0, 4, size=n)
    w_flt = w_int.astype(np.float64)

    # 1. Exact numerical identity vs sklearn / expanded np.repeat (< 1e-8)
    order = np.argsort(-p_vec, kind="mergesort")
    p_desc = p_vec[order]
    y_desc = y_vec[order]
    distinct = np.flatnonzero(np.diff(p_desc))
    tail_idx = np.concatenate([distinct, np.array([p_desc.size - 1], dtype=np.int64)])
    auc_fast = _weighted_auroc_presorted(y_desc, tail_idx, w_flt[order])
    auc_ref = float(roc_auc_score(y_vec, p_vec, sample_weight=w_flt))
    assert abs(auc_fast - auc_ref) < 1e-10

    y_exp = np.repeat(y_vec, w_int)
    z_exp = np.repeat(z_vec, w_int)
    p_exp = np.repeat(p_vec, w_int)
    citl_fast = _weighted_citl_intercept(y_vec, np.clip(z_vec, -20.0, 20.0), w_flt)
    citl_ref = compute_van_calster_calibration(y_exp, z_exp).citl_intercept
    assert abs(citl_fast - citl_ref) < 1e-7

    bin_idx = np.minimum((p_vec * 15).astype(np.int64), 14)
    ece_fast = _weighted_ece(y_vec, p_vec, bin_idx, w_flt, n_bins=15)
    ece_ref, _ = compute_ece_and_ace(y_exp, p_exp, n_bins=15)
    assert abs(ece_fast - ece_ref) < 1e-10

    # 2. End-to-end OOF operating points + overlapping-replicate bootstrap CIs
    c = len(PRIMARY_CLASSES)
    z_mat = rng.normal(-1.0, 1.6, size=(n, c))
    y_mat = rng.binomial(1, sigmoid_stable(z_mat)).astype(np.float64)
    m_mat = np.ones((n, c), dtype=bool)
    rids = [f"rec_{i:04d}" for i in range(n)]
    pids = [f"pat_{i // 2:04d}" for i in range(n)]
    sex = ["Male" if i % 2 == 0 else "Female" for i in range(n)]

    op_df = compute_operating_point_metrics(y_mat, z_mat, mask=m_mat)
    assert (op_df["oof_threshold_scope"] == "eval_5fold_oof_outside_N").all()
    assert not bool(op_df["oof_fallback_used"].any())
    for col in (
        "sens_at_spec95_oof",
        "achieved_spec_at_95_oof",
        "spec_at_sens90_oof",
        "achieved_sens_at_90_oof",
    ):
        assert col in op_df.columns
        vals = op_df[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals))
        assert np.all((vals >= 0.0) & (vals <= 1.0))

    # L2 negative check: k < 2 positives must explicitly flag oof_fallback_used=True
    y_rare = np.zeros((20, 1), dtype=np.float64)
    y_rare[0, 0] = 1.0
    z_rare = np.linspace(-2.0, 2.0, 20, dtype=np.float64)[:, None]
    op_rare = compute_operating_point_metrics(y_rare, z_rare, class_names=("AF",))
    assert bool(op_rare["oof_fallback_used"].iloc[0]) is True

    rid_to_grp, g_counts = generate_cohort_cluster_bootstrap_weights(
        rids, full_groups=pids, n_boot=80, seed=42
    )
    rep1 = (rids[:220], y_mat[:220], z_mat[:220], m_mat[:220])
    rep2 = (rids[80:], y_mat[80:], z_mat[80:], m_mat[80:])
    b_res = bootstrap_operating_alert_and_dca_cis(
        [rep1, rep2],
        rid_to_grp,
        g_counts,
        dca_thresholds=(0.10, 0.25),
    )
    for k in ("f1_at_p50", "sens_at_spec95_oof", "spec_at_sens90_oof"):
        lo, hi = b_res["operating"][k]  # type: ignore[index]
        assert np.isfinite(lo) and np.isfinite(hi) and 0.0 <= lo <= hi <= 1.0
    for sc in ("MACRO_6", "SB", "AF"):
        nb_lo, nb_hi, gn_lo, gn_hi = b_res["dca"][(sc, 0.1)]  # type: ignore[index]
        assert np.isfinite(nb_lo) and np.isfinite(nb_hi) and nb_lo <= nb_hi
        assert np.isfinite(gn_lo) and np.isfinite(gn_hi) and gn_lo <= gn_hi

    sg_cis = bootstrap_subgroup_fairness_cis(
        [(*rep1, sex[:220]), (*rep2, sex[80:])],
        rid_to_grp,
        g_counts,
        min_group_size=30,
    )
    assert set(sg_cis) == {"Male", "Female"}
    for grp in ("Male", "Female"):
        assert set(sg_cis[grp]) == {"macro_auroc"}
        lo, hi = sg_cis[grp]["macro_auroc"]
        assert np.isfinite(lo) and np.isfinite(hi) and 0.0 <= lo <= hi <= 1.0


def test_shard_sha_verification_and_manifest_validation(tmp_path: Path) -> None:
    """Verify M6 shard SHA-256 checking in loader and L7 manifest/JS validations."""
    import pandas as pd

    from ecg_shift.cohort import (
        classify_ecg_arrhythmia_subset,
        parse_wfdb_hea_manifest_row,
    )
    from ecg_shift.constants import INDEPENDENT_8_LEADS
    from ecg_shift.data.shards import write_packed_shard
    from ecg_shift.training.source_trainer import load_cohort_shards_in_memory

    # L7: invalid cohort_subset raises ValueError; JS > 45551 warns explicitly
    hea_min = "JS00001 12 500 5000\n#Age: 50\n#Sex: Male\n#Dx: 426783006\n"
    with pytest.raises(ValueError, match="Unsupported cohort_subset"):
        parse_wfdb_hea_manifest_row(
            hea_min,
            rel_path="JS00001.hea",
            cohort_subset="unknown_site",  # type: ignore[arg-type]
        )
    with pytest.warns(UserWarning, match="exceeds documented ecg-arrhythmia"):
        assert classify_ecg_arrhythmia_subset("JS99999") == "ningbo"

    # M6: load_cohort_shards_in_memory verifies shard_sha256 and rejects tampered shard
    sdir = tmp_path / "shards"
    sigs = np.ones((2, len(INDEPENDENT_8_LEADS), 2500), dtype=np.float32) * 0.25
    meta = write_packed_shard(
        sdir / "dev_shard_0000.npz",
        sigs,
        ["r0", "r1"],
        fs=250,
        lead_names=INDEPENDENT_8_LEADS,
    )
    idx_p = tmp_path / "idx.parquet"
    man_p = tmp_path / "man.parquet"
    pd.DataFrame(
        [
            {
                "record_id": f"r{i}",
                "signal_valid": True,
                "qa_reason": "ok",
                "shard_file": "dev_shard_0000.npz",
                "shard_row": i,
                "shard_sha256": meta.sha256,
            }
            for i in range(2)
        ]
    ).to_parquet(idx_p, index=False)
    pd.DataFrame(
        [
            {
                "record_id": f"r{i}",
                "patient_id": f"r{i}",
                "site": "Chapman-Shaoxing",
                "split": "dev",
                "age_years": 60.0,
                "af_or_afl": 0,
                **{c: 0 for c in PRIMARY_CLASSES},
                **{f"mask_{c}": 1 for c in PRIMARY_CLASSES},
            }
            for i in range(2)
        ]
    ).to_parquet(man_p, index=False)

    bundle = load_cohort_shards_in_memory(sdir, idx_p, man_p)
    assert bundle.signals_f16.shape == (2, 8, 2500)

    # Tamper expected hash -> must raise ValueError immediately
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_cohort_shards_in_memory(
            sdir, idx_p, man_p, shard_hashes={"dev_shard_0000.npz": "0" * 64}
        )
