#!/usr/bin/env python3
"""Read-only MIT-grade reanalysis of saved Phase 1-4 predictions and manifests.

Performs zero new model inference or tuning on locked G12EC. Computes:
1. Clean pre-registered primary hypothesis family (H1-H4, exact margin-based NI
   for H4 at B=1000 and B=2500) strictly separated from exploratory tests.
2. Clinical utility: operating-point metrics (Sens/Spec/PPV/NPV/F1, Sens@Spec95),
   Decision Curve Analysis (Vickers & Elkin Net Benefit), and alert burden.
3. Demographic fairness & calibration audit by sex and age band (<50, 50-69, >=70).
4. QA-valid multi-site Table 1 (21,798 / 10,231 / 33,328 / 10,277) + Ningbo
   pediatric QA exclusion comparison.
5. Track B MIMIC-IV-ECG 5,000/5,000 aVF/aVL audit + 800,035-record bootstrap CI.
6. Enriched cryptographic audit addendum (phase4_g12ec_audit_receipt_v2.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_shift.cohort.manifests import build_table1_by_site
from ecg_shift.constants import PRIMARY_CLASSES
from ecg_shift.evaluation import (
    assign_age_bands,
    bootstrap_operating_alert_and_dca_cis,
    bootstrap_subgroup_fairness_cis,
    compute_decision_curve,
    compute_multilabel_alert_burden,
    compute_operating_point_metrics,
    compute_subgroup_metrics,
    generate_cohort_cluster_bootstrap_weights,
    holm_bonferroni_adjust,
    paired_bootstrap_across_replicates,
    paired_bootstrap_non_inferiority,
)
from ecg_shift.protocol import compute_file_sha256, verify_g12ec_unlock_gate

DEFAULT_SCRATCH = Path(os.environ.get("ECG_SHIFT_SCRATCH", "scratch"))


def _save_table(df: pd.DataFrame, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = out_dir / f"{stem}.csv"
    md_p = out_dir / f"{stem}.md"
    df.to_csv(csv_p, index=False)
    md_p.write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
    return csv_p, md_p


def _extract_y_mask(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    y = np.column_stack(
        [df[f"y_{c}"].to_numpy(dtype=np.float64) for c in PRIMARY_CLASSES]
    )
    m = np.column_stack(
        [df[f"mask_{c}"].to_numpy(dtype=np.float64) > 0.5 for c in PRIMARY_CLASSES]
    )
    return y, m


def _extract_logits(df: pd.DataFrame, prefix: str) -> np.ndarray:
    return np.column_stack(
        [df[f"{prefix}_logit_{c}"].to_numpy(dtype=np.float64) for c in PRIMARY_CLASSES]
    )


def _load_replicate_parquets(pred_dir: Path, stem: str) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    for rep in range(5):
        p = pred_dir / f"{stem}_rep{rep}_eval_logits.parquet"
        if p.is_file():
            out[rep] = pd.read_parquet(p)
    if not out:
        raise FileNotFoundError(f"No replicate parquets found for {stem} in {pred_dir}")
    return out


def _build_full_cohort_arrays(
    reps: dict[int, pd.DataFrame],
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    combined = pd.concat(list(reps.values()), ignore_index=True)
    uniq = combined.drop_duplicates(subset=["record_id"]).sort_values("record_id")
    rids = uniq["record_id"].astype(str).tolist()
    pids = uniq["patient_id"].astype(str).tolist()
    y, m = _extract_y_mask(uniq)
    return rids, pids, y, m


def _run_one_primary(
    args: tuple[
        str,
        str,
        str,
        str,
        str,
        list[str],
        list[str],
        np.ndarray,
        np.ndarray,
        list[tuple[list[str], np.ndarray, np.ndarray]],
        float,
    ],
) -> dict[str, object]:
    (
        hyp,
        ttype,
        pa,
        pb,
        metric,
        full_rids,
        full_pids,
        full_y,
        full_m,
        rep_evals,
        h4_margin,
    ) = args
    if ttype == "non_inferiority":
        r1k = paired_bootstrap_non_inferiority(
            full_rids,
            full_y,
            full_m,
            rep_evals,
            margin=h4_margin,
            metric=metric,
            full_groups=full_pids,
            n_boot=1000,
            seed=42,
        )
        r2k = paired_bootstrap_non_inferiority(
            full_rids,
            full_y,
            full_m,
            rep_evals,
            margin=h4_margin,
            metric=metric,
            full_groups=full_pids,
            n_boot=2500,
            seed=42,
        )
        return {
            "hypothesis": hyp,
            "family": "primary_preregistered",
            "test_type": "non_inferiority_margin_-0.010",
            "n_replicates": len(rep_evals),
            "method_a": pa,
            "method_b": pb,
            "metric": metric,
            "value_a": round(r1k.value_a, 4),
            "value_b": round(r1k.value_b, 4),
            "delta": round(r1k.delta, 4),
            "ci_low_95_two_sided": round(r1k.ci_low_two_sided_95, 4),
            "ci_high_95_two_sided": round(r1k.ci_high_two_sided_95, 4),
            "ci_low_95_one_sided": round(r1k.ci_low_one_sided_95, 4),
            "ni_margin": h4_margin,
            "ni_passed_one_sided_95": r1k.passed_one_sided_95,
            "ni_passed_two_sided_95": r1k.passed_two_sided_95,
            "p_value_b1000": round(r1k.p_value_margin, 6),
            "p_value_b2500": round(r2k.p_value_margin, 6),
            "verdict": (
                "Non-inferior (Confirmed)" if r1k.passed_one_sided_95 else "Failed"
            ),
        }
    r1k = paired_bootstrap_across_replicates(
        full_rids,
        full_y,
        full_m,
        rep_evals,
        metric=metric,
        full_groups=full_pids,
        n_boot=1000,
        seed=42,
    )
    r2k = paired_bootstrap_across_replicates(
        full_rids,
        full_y,
        full_m,
        rep_evals,
        metric=metric,
        full_groups=full_pids,
        n_boot=2500,
        seed=42,
    )
    return {
        "hypothesis": hyp,
        "family": "primary_preregistered",
        "test_type": "two_sided_superiority",
        "n_replicates": len(rep_evals),
        "method_a": pa,
        "method_b": pb,
        "metric": metric,
        "value_a": round(r1k.value_a, 4),
        "value_b": round(r1k.value_b, 4),
        "delta": round(r1k.delta, 4),
        "ci_low_95_two_sided": round(r1k.ci_low, 4),
        "ci_high_95_two_sided": round(r1k.ci_high, 4),
        "ci_low_95_one_sided": np.nan,
        "ni_margin": np.nan,
        "ni_passed_one_sided_95": None,
        "ni_passed_two_sided_95": None,
        "p_value_b1000": round(r1k.p_value, 6),
        "p_value_b2500": round(r2k.p_value, 6),
        "verdict": "Confirmed" if r1k.p_value < 0.05 else "Not confirmed",
    }


def _run_one_exploratory(
    args: tuple[
        str,
        str,
        str,
        str,
        list[str],
        list[str],
        np.ndarray,
        np.ndarray,
        list[tuple[list[str], np.ndarray, np.ndarray]],
    ],
) -> dict[str, object]:
    name, pa, pb, metric, full_rids, full_pids, full_y, full_m, rep_evals = args
    r = paired_bootstrap_across_replicates(
        full_rids,
        full_y,
        full_m,
        rep_evals,
        metric=metric,
        full_groups=full_pids,
        n_boot=2500,
        seed=42,
    )
    return {
        "comparison": name,
        "family": "exploratory_posthoc",
        "n_replicates": len(rep_evals),
        "method_a": pa,
        "method_b": pb,
        "metric": metric,
        "value_a": round(r.value_a, 4),
        "value_b": round(r.value_b, 4),
        "delta": round(r.delta, 4),
        "ci_low_95": round(r.ci_low, 4),
        "ci_high_95": round(r.ci_high, 4),
        "p_value_b2500": round(r.p_value, 6),
    }


def run_g12ec_hypothesis_reanalysis(
    g12_reps: dict[int, pd.DataFrame],
    tables_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate pre-registered primary family (H1-H4) from exploratory comparisons."""
    full_rids, full_pids, full_y, full_m = _build_full_cohort_arrays(g12_reps)
    h4_margin = 0.010

    def _shared_evals(
        pref_a: str, pref_b: str
    ) -> list[tuple[list[str], np.ndarray, np.ndarray]]:
        col_a = f"{pref_a}_logit_AF"
        col_b = f"{pref_b}_logit_AF"
        evals: list[tuple[list[str], np.ndarray, np.ndarray]] = []
        for rep in sorted(g12_reps):
            df = g12_reps[rep]
            if col_a in df.columns and col_b in df.columns:
                evals.append(
                    (
                        df["record_id"].astype(str).tolist(),
                        _extract_logits(df, pref_a),
                        _extract_logits(df, pref_b),
                    )
                )
        return evals

    primary_specs = [
        (
            "H1_em",
            "superiority",
            "ecg_jepa_L0_b0",
            "ecg_jepa_L1_em_b0",
            "macro_abs_cal_intercept_citl",
        ),
        (
            "H1_adabn",
            "superiority",
            "xresnet_L0_b0",
            "xresnet_L1_adabn_em_b0",
            "macro_abs_cal_intercept_citl",
        ),
        (
            "H2_bcts",
            "superiority",
            "ecg_jepa_L0_b0",
            "ecg_jepa_L2_bcts_b256",
            "macro_abs_cal_intercept_citl",
        ),
        (
            "H3_256",
            "superiority",
            "ecg_jepa_L4_arm_B_b256",
            "ecg_jepa_L4_arm_S_b256",
            "macro_auroc",
        ),
        (
            "H3_1024",
            "superiority",
            "ecg_jepa_L4_arm_B_b1024",
            "ecg_jepa_L4_arm_S_b1024",
            "macro_auroc",
        ),
        (
            "H4_pool_ni",
            "non_inferiority",
            "ecg_jepa_L5_full_ft_bpool",
            "ecg_jepa_L4_arm_S_bpool",
            "macro_auroc",
        ),
    ]
    p_tasks = [
        (
            hyp,
            ttype,
            pa,
            pb,
            metric,
            full_rids,
            full_pids,
            full_y,
            full_m,
            _shared_evals(pa, pb),
            h4_margin,
        )
        for hyp, ttype, pa, pb, metric in primary_specs
    ]
    with ProcessPoolExecutor(max_workers=2) as ex:
        prim_rows = list(ex.map(_run_one_primary, p_tasks))

    prim_df = pd.DataFrame(prim_rows)
    prim_df["p_holm_b1000"] = [
        round(v, 6) for v in holm_bonferroni_adjust(prim_df["p_value_b1000"].tolist())
    ]
    prim_df["p_holm_b2500"] = [
        round(v, 6) for v in holm_bonferroni_adjust(prim_df["p_value_b2500"].tolist())
    ]
    _save_table(prim_df, tables_dir, "g12ec_primary_preregistered_hypotheses")

    expl_specs = [
        (
            "L4_vs_L3_at_256",
            "ecg_jepa_L3_linear_b256",
            "ecg_jepa_L4_arm_S_b256",
            "macro_auroc",
        ),
        (
            "L4_vs_L3_at_1024",
            "ecg_jepa_L3_linear_b1024",
            "ecg_jepa_L4_arm_S_b1024",
            "macro_auroc",
        ),
        (
            "L4_vs_L3_at_pool",
            "ecg_jepa_L3_linear_bpool",
            "ecg_jepa_L4_arm_S_bpool",
            "macro_auroc",
        ),
        (
            "L3_vs_L5_at_pool",
            "ecg_jepa_L5_full_ft_bpool",
            "ecg_jepa_L3_linear_bpool",
            "macro_auroc",
        ),
        (
            "L4_vs_L5_superiority_pool",
            "ecg_jepa_L5_full_ft_bpool",
            "ecg_jepa_L4_arm_S_bpool",
            "macro_auroc",
        ),
        (
            "L4_vs_L5_citl_pool",
            "ecg_jepa_L5_full_ft_bpool",
            "ecg_jepa_L4_arm_S_bpool",
            "macro_abs_cal_intercept_citl",
        ),
        (
            "Jepa_L4_vs_XR_L5_pool",
            "xresnet_L5_full_ft_bpool",
            "ecg_jepa_L4_arm_S_bpool",
            "macro_auroc",
        ),
    ]
    e_tasks = [
        (
            name,
            pa,
            pb,
            metric,
            full_rids,
            full_pids,
            full_y,
            full_m,
            _shared_evals(pa, pb),
        )
        for name, pa, pb, metric in expl_specs
    ]
    with ProcessPoolExecutor(max_workers=2) as ex:
        expl_rows = list(ex.map(_run_one_exploratory, e_tasks))
    expl_df = pd.DataFrame(expl_rows)
    expl_df["p_holm_exploratory"] = [
        round(v, 6) for v in holm_bonferroni_adjust(expl_df["p_value_b2500"].tolist())
    ]
    _save_table(expl_df, tables_dir, "g12ec_exploratory_comparisons")
    return prim_df, expl_df


def run_clinical_and_fairness_analyses(
    scratch_dir: Path,
    chap_reps: dict[int, pd.DataFrame],
    g12_reps: dict[int, pd.DataFrame],
    tables_dir: Path,
) -> None:
    """Compute operating points, DCA Net Benefit, alert burden, and sex/age fairness."""
    man_dir = scratch_dir / "phase1_manifests"
    ptb_man = pd.read_parquet(man_dir / "ptbxl_manifest.parquet")
    chap_man = pd.read_parquet(man_dir / "chapman_shaoxing_manifest.parquet")
    g12_man = pd.read_parquet(man_dir / "g12ec_locked_manifest.parquet")
    sex_maps = {
        "PTB-XL": dict(
            zip(
                ptb_man["record_id"].astype(str),
                ptb_man["sex"].astype(str),
                strict=True,
            )
        ),
        "Chapman-Shaoxing": dict(
            zip(
                chap_man["record_id"].astype(str),
                chap_man["sex"].astype(str),
                strict=True,
            )
        ),
        "G12EC": dict(
            zip(
                g12_man["record_id"].astype(str),
                g12_man["sex"].astype(str),
                strict=True,
            )
        ),
    }

    ptb_pred = pd.read_parquet(
        scratch_dir / "phase2_predictions/ptbxl_test_logits.parquet"
    )

    target_methods = [
        ("ecg_jepa_L0_b0", "JEPA L0 (N=0)"),
        ("ecg_jepa_L1_em_b0", "JEPA L1 EM (N=0)"),
        ("ecg_jepa_L2_bcts_b256", "JEPA L2 BCTS (N=256)"),
        ("ecg_jepa_L3_linear_b256", "JEPA L3 Lin (N=256)"),
        ("ecg_jepa_L3_linear_b1024", "JEPA L3 Lin (N=1024)"),
        ("ecg_jepa_L3_linear_bpool", "JEPA L3 Lin (pool)"),
        ("ecg_jepa_L4_arm_S_b256", "JEPA L4 Arm S (N=256)"),
        ("ecg_jepa_L4_arm_S_b1024", "JEPA L4 Arm S (N=1024)"),
        ("ecg_jepa_L4_arm_S_bpool", "JEPA L4 Arm S (pool)"),
        ("ecg_jepa_L5_full_ft_bpool", "JEPA L5 Full FT (pool)"),
        ("xresnet_L0_b0", "XResNet L0 (N=0)"),
        ("xresnet_L2_bcts_b256", "XResNet L2 BCTS (N=256)"),
        ("xresnet_L3_linear_bpool", "XResNet L3 Lin (pool)"),
        ("xresnet_L5_full_ft_bpool", "XResNet L5 Full FT (pool)"),
    ]

    op_rows: list[dict[str, object]] = []
    dca_rows: list[dict[str, object]] = []
    burden_rows: list[dict[str, object]] = []
    fair_rows: list[dict[str, object]] = []

    dca_thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    # 1. PTB-XL internal test (single split, patient-clustered bootstrap B=1000)
    y_ptb, m_ptb = _extract_y_mask(ptb_pred)
    ptb_rids = ptb_pred["record_id"].astype(str).tolist()
    ptb_pids = ptb_pred["patient_id"].astype(str).tolist()
    ptb_rid_to_grp, ptb_g_counts = generate_cohort_cluster_bootstrap_weights(
        ptb_rids, full_groups=ptb_pids, n_boot=1000, seed=42
    )
    sex_ptb = [sex_maps["PTB-XL"].get(r, "Unknown") for r in ptb_rids]
    age_ptb = assign_age_bands(ptb_pred["age_years"].to_numpy(dtype=np.float64))
    for pref, label in [
        ("ecg_jepa_ft_L0", "JEPA FT (PTB-XL L0)"),
        ("ecg_jepa_lp_L0", "JEPA LP (PTB-XL L0)"),
        ("xresnet1d101_L0", "XResNet (PTB-XL L0)"),
    ]:
        z = _extract_logits(ptb_pred, pref)
        op_df = compute_operating_point_metrics(y_ptb, z, mask=m_ptb)
        dca_ptb = compute_decision_curve(
            y_ptb, z, mask=m_ptb, thresholds=dca_thresholds
        )
        burden_ptb = compute_multilabel_alert_burden(y_ptb, z, mask=m_ptb)
        b_res = bootstrap_operating_alert_and_dca_cis(
            [(ptb_rids, y_ptb, z, m_ptb)],
            ptb_rid_to_grp,
            ptb_g_counts,
            dca_thresholds=dca_thresholds,
        )
        op_cis = b_res["operating"]  # type: ignore[assignment]
        alert_cis = b_res["alert"]  # type: ignore[assignment]
        dca_cis = b_res["dca"]  # type: ignore[assignment]
        op_rows.append(
            {
                "cohort": "PTB-XL (test)",
                "method": label,
                "n_replicates": 1,
                "oof_threshold_scope": "eval_5fold_oof_outside_N",
                "oof_fallback_used": bool(op_df["oof_fallback_used"].any()),
                **{
                    k: round(float(op_df[k].mean()), 4)
                    for k in [
                        "sensitivity_at_p50",
                        "specificity_at_p50",
                        "ppv_at_p50",
                        "npv_at_p50",
                        "f1_at_p50",
                        "alert_rate_at_p50",
                        "sens_at_spec95",
                        "sens_at_spec95_oof",
                        "achieved_spec_at_95_oof",
                        "ppv_at_spec95_oof",
                        "spec_at_sens90",
                        "spec_at_sens90_oof",
                        "achieved_sens_at_90_oof",
                    ]
                },
                "f1_ci95_low": round(op_cis["f1_at_p50"][0], 4),
                "f1_ci95_high": round(op_cis["f1_at_p50"][1], 4),
                "sens_at_p50_ci95_low": round(op_cis["sensitivity_at_p50"][0], 4),
                "sens_at_p50_ci95_high": round(op_cis["sensitivity_at_p50"][1], 4),
                "sens_at_spec95_oof_ci95_low": round(
                    op_cis["sens_at_spec95_oof"][0], 4
                ),
                "sens_at_spec95_oof_ci95_high": round(
                    op_cis["sens_at_spec95_oof"][1], 4
                ),
                "spec_at_sens90_oof_ci95_low": round(
                    op_cis["spec_at_sens90_oof"][0], 4
                ),
                "spec_at_sens90_oof_ci95_high": round(
                    op_cis["spec_at_sens90_oof"][1], 4
                ),
            }
        )
        dca_ptb_macro = dca_ptb.groupby("threshold_pt", as_index=False)[
            [
                "net_benefit_model",
                "net_benefit_treat_all",
                "net_benefit_treat_none",
                "net_benefit_gain_over_default",
                "net_interventions_avoided_per_100",
            ]
        ].mean()
        for _, drow in dca_ptb_macro.iterrows():
            pt_r = round(float(drow["threshold_pt"]), 3)
            nb_lo, nb_hi, gn_lo, gn_hi = dca_cis[("MACRO_6", pt_r)]
            dca_rows.append(
                {
                    "cohort": "PTB-XL (test)",
                    "method": label,
                    "class": "MACRO_6",
                    "threshold_pt": pt_r,
                    "net_benefit_model": round(float(drow["net_benefit_model"]), 5),
                    "net_benefit_ci95_low": round(nb_lo, 5),
                    "net_benefit_ci95_high": round(nb_hi, 5),
                    "net_benefit_treat_all": round(
                        float(drow["net_benefit_treat_all"]), 5
                    ),
                    "net_benefit_gain_over_default": round(
                        float(drow["net_benefit_gain_over_default"]), 5
                    ),
                    "nb_gain_ci95_low": round(gn_lo, 5),
                    "nb_gain_ci95_high": round(gn_hi, 5),
                    "net_interventions_avoided_per_100": round(
                        float(drow["net_interventions_avoided_per_100"]), 2
                    ),
                }
            )
        for focus_cls in ("SB", "AF"):
            dca_c = dca_ptb[dca_ptb["class"] == focus_cls]
            for _, drow in dca_c.iterrows():
                pt_r = round(float(drow["threshold_pt"]), 3)
                nb_lo, nb_hi, gn_lo, gn_hi = dca_cis[(focus_cls, pt_r)]
                dca_rows.append(
                    {
                        "cohort": "PTB-XL (test)",
                        "method": label,
                        "class": focus_cls,
                        "threshold_pt": pt_r,
                        "net_benefit_model": round(float(drow["net_benefit_model"]), 5),
                        "net_benefit_ci95_low": round(nb_lo, 5),
                        "net_benefit_ci95_high": round(nb_hi, 5),
                        "net_benefit_treat_all": round(
                            float(drow["net_benefit_treat_all"]), 5
                        ),
                        "net_benefit_gain_over_default": round(
                            float(drow["net_benefit_gain_over_default"]), 5
                        ),
                        "nb_gain_ci95_low": round(gn_lo, 5),
                        "nb_gain_ci95_high": round(gn_hi, 5),
                        "net_interventions_avoided_per_100": round(
                            float(drow["net_interventions_avoided_per_100"]), 2
                        ),
                    }
                )
        burden_rows.append(
            {
                "cohort": "PTB-XL (test)",
                "method": label,
                "n_replicates": 1,
                **{k: round(float(v), 4) for k, v in burden_ptb.items()},
                "alerts_per_ecg_ci95_low": round(
                    alert_cis["mean_alerts_per_ecg"][0], 4
                ),
                "alerts_per_ecg_ci95_high": round(
                    alert_cis["mean_alerts_per_ecg"][1], 4
                ),
                "far_all_neg_ci95_low": round(
                    alert_cis["false_alert_rate_on_all_neg"][0], 4
                ),
                "far_all_neg_ci95_high": round(
                    alert_cis["false_alert_rate_on_all_neg"][1], 4
                ),
                "exact_match_ci95_low": round(alert_cis["exact_match_rate"][0], 4),
                "exact_match_ci95_high": round(alert_cis["exact_match_rate"][1], 4),
            }
        )
        for axis_name, grp_vals in [("sex", sex_ptb), ("age_band", age_ptb)]:
            sg = compute_subgroup_metrics(
                y_ptb, z, grp_vals, subgroup_axis=axis_name, mask=m_ptb
            )
            sg_cis = bootstrap_subgroup_fairness_cis(
                [(ptb_rids, y_ptb, z, m_ptb, grp_vals)],
                ptb_rid_to_grp,
                ptb_g_counts,
            )
            for _, srow in sg.iterrows():
                g_key = str(srow["subgroup"])
                c_map = sg_cis.get(g_key, {})
                auc_ci = c_map.get("macro_auroc", (float("nan"), float("nan")))
                fair_rows.append(
                    {
                        "cohort": "PTB-XL (test)",
                        "method": label,
                        "subgroup_axis": axis_name,
                        "subgroup": g_key,
                        "n_records_mean": float(srow["n_records"]),
                        "macro_auroc": round(float(srow["macro_auroc"]), 4),
                        "macro_auroc_ci95_low": round(auc_ci[0], 4),
                        "macro_auroc_ci95_high": round(auc_ci[1], 4),
                        "macro_auprc": round(float(srow["macro_auprc"]), 4),
                        "macro_ece": round(float(srow["macro_ece"]), 4),
                        "macro_abs_citl": round(
                            float(srow["macro_abs_cal_intercept_citl"]), 4
                        ),
                        "macro_abs_slope_err": round(
                            float(srow["macro_abs_cal_slope_err"]), 4
                        ),
                    }
                )

    # 2. Chapman-Shaoxing and locked G12EC (cohort-consistent cluster bootstrap B=1000)
    for cohort_name, reps in [("Chapman-Shaoxing", chap_reps), ("G12EC", g12_reps)]:
        smap = sex_maps[cohort_name]
        full_rids, full_pids, _, _ = _build_full_cohort_arrays(reps)
        rid_to_grp, g_counts = generate_cohort_cluster_bootstrap_weights(
            full_rids, full_groups=full_pids, n_boot=1000, seed=42
        )
        for pref, label in target_methods:
            col_check = f"{pref}_logit_AF"
            active_reps = [r for r in sorted(reps) if col_check in reps[r].columns]
            if not active_reps:
                continue

            rep_ops: list[pd.DataFrame] = []
            rep_dcas: list[pd.DataFrame] = []
            rep_burdens: list[dict[str, float]] = []
            rep_fair: list[pd.DataFrame] = []
            rep_boot_items: list[
                tuple[list[str], np.ndarray, np.ndarray, np.ndarray]
            ] = []
            rep_sex_items: list[
                tuple[list[str], np.ndarray, np.ndarray, np.ndarray, list[str]]
            ] = []
            rep_age_items: list[
                tuple[list[str], np.ndarray, np.ndarray, np.ndarray, list[str]]
            ] = []
            compute_fair = pref in {
                "ecg_jepa_L0_b0",
                "ecg_jepa_L2_bcts_b256",
                "ecg_jepa_L3_linear_bpool",
                "ecg_jepa_L4_arm_S_b1024",
                "ecg_jepa_L4_arm_S_bpool",
                "ecg_jepa_L5_full_ft_bpool",
                "xresnet_L0_b0",
                "xresnet_L5_full_ft_bpool",
            }

            for rep in active_reps:
                df = reps[rep]
                rids = df["record_id"].astype(str).tolist()
                y, m = _extract_y_mask(df)
                z = _extract_logits(df, pref)
                rep_ops.append(compute_operating_point_metrics(y, z, mask=m))
                rep_dcas.append(
                    compute_decision_curve(y, z, mask=m, thresholds=dca_thresholds)
                )
                rep_burdens.append(compute_multilabel_alert_burden(y, z, mask=m))
                rep_boot_items.append((rids, y, z, m))

                if compute_fair:
                    sex_vals = [smap.get(r, "Unknown") for r in rids]
                    age_vals = assign_age_bands(
                        df["age_years"].to_numpy(dtype=np.float64)
                    )
                    rep_sex_items.append((rids, y, z, m, sex_vals))
                    rep_age_items.append((rids, y, z, m, age_vals))
                    for axis_name, gvals in [("sex", sex_vals), ("age_band", age_vals)]:
                        sg = compute_subgroup_metrics(
                            y, z, gvals, subgroup_axis=axis_name, mask=m
                        )
                        rep_fair.append(sg)

            b_res = bootstrap_operating_alert_and_dca_cis(
                rep_boot_items,
                rid_to_grp,
                g_counts,
                dca_thresholds=dca_thresholds,
            )
            op_cis = b_res["operating"]  # type: ignore[assignment]
            alert_cis = b_res["alert"]  # type: ignore[assignment]
            dca_cis = b_res["dca"]  # type: ignore[assignment]

            op_cat = pd.concat(rep_ops, ignore_index=True)
            op_rows.append(
                {
                    "cohort": cohort_name,
                    "method": label,
                    "n_replicates": len(active_reps),
                    "oof_threshold_scope": "eval_5fold_oof_outside_N",
                    "oof_fallback_used": bool(op_cat["oof_fallback_used"].any()),
                    **{
                        k: round(float(op_cat[k].mean()), 4)
                        for k in [
                            "sensitivity_at_p50",
                            "specificity_at_p50",
                            "ppv_at_p50",
                            "npv_at_p50",
                            "f1_at_p50",
                            "alert_rate_at_p50",
                            "sens_at_spec95",
                            "sens_at_spec95_oof",
                            "achieved_spec_at_95_oof",
                            "ppv_at_spec95_oof",
                            "spec_at_sens90",
                            "spec_at_sens90_oof",
                            "achieved_sens_at_90_oof",
                        ]
                    },
                    "f1_ci95_low": round(op_cis["f1_at_p50"][0], 4),
                    "f1_ci95_high": round(op_cis["f1_at_p50"][1], 4),
                    "sens_at_p50_ci95_low": round(op_cis["sensitivity_at_p50"][0], 4),
                    "sens_at_p50_ci95_high": round(op_cis["sensitivity_at_p50"][1], 4),
                    "sens_at_spec95_oof_ci95_low": round(
                        op_cis["sens_at_spec95_oof"][0], 4
                    ),
                    "sens_at_spec95_oof_ci95_high": round(
                        op_cis["sens_at_spec95_oof"][1], 4
                    ),
                    "spec_at_sens90_oof_ci95_low": round(
                        op_cis["spec_at_sens90_oof"][0], 4
                    ),
                    "spec_at_sens90_oof_ci95_high": round(
                        op_cis["spec_at_sens90_oof"][1], 4
                    ),
                }
            )

            dca_cat = pd.concat(rep_dcas, ignore_index=True)
            dca_macro = dca_cat.groupby("threshold_pt", as_index=False)[
                [
                    "net_benefit_model",
                    "net_benefit_treat_all",
                    "net_benefit_treat_none",
                    "net_benefit_gain_over_default",
                    "net_interventions_avoided_per_100",
                ]
            ].mean()
            for _, drow in dca_macro.iterrows():
                pt_r = round(float(drow["threshold_pt"]), 3)
                nb_lo, nb_hi, gn_lo, gn_hi = dca_cis[("MACRO_6", pt_r)]
                dca_rows.append(
                    {
                        "cohort": cohort_name,
                        "method": label,
                        "class": "MACRO_6",
                        "threshold_pt": pt_r,
                        "net_benefit_model": round(float(drow["net_benefit_model"]), 5),
                        "net_benefit_ci95_low": round(nb_lo, 5),
                        "net_benefit_ci95_high": round(nb_hi, 5),
                        "net_benefit_treat_all": round(
                            float(drow["net_benefit_treat_all"]), 5
                        ),
                        "net_benefit_gain_over_default": round(
                            float(drow["net_benefit_gain_over_default"]), 5
                        ),
                        "nb_gain_ci95_low": round(gn_lo, 5),
                        "nb_gain_ci95_high": round(gn_hi, 5),
                        "net_interventions_avoided_per_100": round(
                            float(drow["net_interventions_avoided_per_100"]), 2
                        ),
                    }
                )
            for focus_cls in ("SB", "AF"):
                dca_c = (
                    dca_cat[dca_cat["class"] == focus_cls]
                    .groupby("threshold_pt", as_index=False)[
                        [
                            "net_benefit_model",
                            "net_benefit_treat_all",
                            "net_benefit_gain_over_default",
                            "net_interventions_avoided_per_100",
                        ]
                    ]
                    .mean()
                )
                for _, drow in dca_c.iterrows():
                    pt_r = round(float(drow["threshold_pt"]), 3)
                    nb_lo, nb_hi, gn_lo, gn_hi = dca_cis[(focus_cls, pt_r)]
                    dca_rows.append(
                        {
                            "cohort": cohort_name,
                            "method": label,
                            "class": focus_cls,
                            "threshold_pt": pt_r,
                            "net_benefit_model": round(
                                float(drow["net_benefit_model"]), 5
                            ),
                            "net_benefit_ci95_low": round(nb_lo, 5),
                            "net_benefit_ci95_high": round(nb_hi, 5),
                            "net_benefit_treat_all": round(
                                float(drow["net_benefit_treat_all"]), 5
                            ),
                            "net_benefit_gain_over_default": round(
                                float(drow["net_benefit_gain_over_default"]), 5
                            ),
                            "nb_gain_ci95_low": round(gn_lo, 5),
                            "nb_gain_ci95_high": round(gn_hi, 5),
                            "net_interventions_avoided_per_100": round(
                                float(drow["net_interventions_avoided_per_100"]), 2
                            ),
                        }
                    )

            bdf = pd.DataFrame(rep_burdens)
            burden_rows.append(
                {
                    "cohort": cohort_name,
                    "method": label,
                    "n_replicates": len(active_reps),
                    **{k: round(float(bdf[k].mean()), 4) for k in bdf.columns},
                    "alerts_per_ecg_ci95_low": round(
                        alert_cis["mean_alerts_per_ecg"][0], 4
                    ),
                    "alerts_per_ecg_ci95_high": round(
                        alert_cis["mean_alerts_per_ecg"][1], 4
                    ),
                    "far_all_neg_ci95_low": round(
                        alert_cis["false_alert_rate_on_all_neg"][0], 4
                    ),
                    "far_all_neg_ci95_high": round(
                        alert_cis["false_alert_rate_on_all_neg"][1], 4
                    ),
                    "exact_match_ci95_low": round(alert_cis["exact_match_rate"][0], 4),
                    "exact_match_ci95_high": round(alert_cis["exact_match_rate"][1], 4),
                }
            )

            if rep_fair:
                sex_cis = bootstrap_subgroup_fairness_cis(
                    rep_sex_items, rid_to_grp, g_counts
                )
                age_cis = bootstrap_subgroup_fairness_cis(
                    rep_age_items, rid_to_grp, g_counts
                )
                axis_ci_lookup = {"sex": sex_cis, "age_band": age_cis}
                fcat = pd.concat(rep_fair, ignore_index=True)
                fgrp = fcat.groupby(["subgroup_axis", "subgroup"], as_index=False)[
                    [
                        "n_records",
                        "macro_auroc",
                        "macro_auprc",
                        "macro_ece",
                        "macro_abs_cal_intercept_citl",
                        "macro_abs_cal_slope_err",
                    ]
                ].mean()
                for _, srow in fgrp.iterrows():
                    ax_key = str(srow["subgroup_axis"])
                    g_key = str(srow["subgroup"])
                    c_map = axis_ci_lookup.get(ax_key, {}).get(g_key, {})
                    auc_ci = c_map.get("macro_auroc", (float("nan"), float("nan")))
                    fair_rows.append(
                        {
                            "cohort": cohort_name,
                            "method": label,
                            "subgroup_axis": ax_key,
                            "subgroup": g_key,
                            "n_records_mean": round(float(srow["n_records"]), 1),
                            "macro_auroc": round(float(srow["macro_auroc"]), 4),
                            "macro_auroc_ci95_low": round(auc_ci[0], 4),
                            "macro_auroc_ci95_high": round(auc_ci[1], 4),
                            "macro_auprc": round(float(srow["macro_auprc"]), 4),
                            "macro_ece": round(float(srow["macro_ece"]), 4),
                            "macro_abs_citl": round(
                                float(srow["macro_abs_cal_intercept_citl"]), 4
                            ),
                            "macro_abs_slope_err": round(
                                float(srow["macro_abs_cal_slope_err"]), 4
                            ),
                        }
                    )

    _save_table(pd.DataFrame(op_rows), tables_dir, "clinical_operating_points")
    _save_table(pd.DataFrame(dca_rows), tables_dir, "clinical_decision_curves")
    _save_table(pd.DataFrame(burden_rows), tables_dir, "clinical_alert_burden")
    _save_table(pd.DataFrame(fair_rows), tables_dir, "demographic_subgroup_fairness")


def run_qa_table1_and_mimic_ci(scratch_dir: Path, tables_dir: Path) -> None:
    """Build QA-valid Table 1 + Ningbo exclusion audit + MIMIC 5,000 CI & lead audit."""
    man_dir = scratch_dir / "phase1_manifests"
    p4_dir = scratch_dir / "phase4_predictions"

    qa_manifests: list[pd.DataFrame] = []
    qa_pairs = [
        (man_dir / "ptbxl_manifest.parquet", man_dir / "ptbxl_shard_index.parquet"),
        (
            man_dir / "chapman_shaoxing_manifest.parquet",
            man_dir / "chapman_shaoxing_shard_index.parquet",
        ),
        (man_dir / "ningbo_manifest.parquet", man_dir / "ningbo_shard_index.parquet"),
        (
            man_dir / "g12ec_locked_manifest.parquet",
            p4_dir / "g12ec_shard_index.parquet",
        ),
    ]
    ningbo_audit_rows: list[dict[str, object]] = []
    for mp, sp in qa_pairs:
        mdf = pd.read_parquet(mp)
        sdf = pd.read_parquet(sp)[["record_id", "signal_valid", "qa_reason"]]
        merged = mdf.merge(sdf, on="record_id", how="inner")
        valid_df = merged[merged["signal_valid"]].copy()
        qa_manifests.append(valid_df)

        if "ningbo" in mp.name:
            for lbl, sub in [
                ("Ningbo_all_headers", merged),
                ("Ningbo_QA_valid", merged[merged["signal_valid"]]),
                ("Ningbo_QA_excluded", merged[~merged["signal_valid"]]),
            ]:
                ages = pd.to_numeric(sub["age_years"], errors="coerce")
                ningbo_audit_rows.append(
                    {
                        "subset": lbl,
                        "n_records": len(sub),
                        "pct_of_total": round(100.0 * len(sub) / len(merged), 2),
                        "age_median": round(float(ages.median()), 1),
                        "pct_pediatric_lt18": round(
                            float(100.0 * (ages < 18).mean()), 2
                        ),
                        "pct_male": round(
                            float(100.0 * (sub["sex"] == "Male").mean()), 2
                        ),
                        "pct_SB": round(
                            float(
                                100.0 * pd.to_numeric(sub["SB"], errors="coerce").mean()
                            ),
                            2,
                        ),
                        "pct_STach": round(
                            float(
                                100.0
                                * pd.to_numeric(sub["STach"], errors="coerce").mean()
                            ),
                            2,
                        ),
                        "pct_AFL": round(
                            float(
                                100.0
                                * pd.to_numeric(sub["AFL"], errors="coerce").mean()
                            ),
                            2,
                        ),
                        "pct_RBBB": round(
                            float(
                                100.0
                                * pd.to_numeric(sub["RBBB"], errors="coerce").mean()
                            ),
                            2,
                        ),
                    }
                )

    t1_qa_df, t1_qa_md = build_table1_by_site(
        pd.concat(qa_manifests, ignore_index=True)
    )
    t1_qa_df.to_csv(tables_dir / "table1_cohorts_qa_valid.csv", index=False)
    (tables_dir / "table1_cohorts_qa_valid.md").write_text(
        t1_qa_md.rstrip() + "\n", encoding="utf-8"
    )
    _save_table(
        pd.DataFrame(ningbo_audit_rows), tables_dir, "ningbo_qa_exclusion_sensitivity"
    )

    # MIMIC 5,000/5,000 aVF/aVL audit + bootstrap 95% CI on 800,035-record archive
    flac_df = pd.read_parquet(man_dir / "flac516_per_record.parquet")
    mimic = flac_df[flac_df["source_path"].str.contains("mimic", case=False)].copy()
    n_mimic = len(mimic)
    avf_before_avl = int(
        mimic["channel_names"]
        .apply(lambda ch: list(ch).index("aVF") < list(ch).index("aVL"))
        .sum()
    )
    src_b = mimic["source_bytes"].to_numpy(dtype=np.float64)
    flc_b = mimic["flac_bytes"].to_numpy(dtype=np.float64)
    archive_n = 800_035.0
    rng = np.random.default_rng(42)
    proj_src_gb: list[float] = []
    proj_flc_gb: list[float] = []
    proj_sav_pct: list[float] = []
    proj_ratio: list[float] = []
    for _ in range(5000):
        idx = rng.integers(0, n_mimic, size=n_mimic)
        sb = float(np.mean(src_b[idx])) * archive_n / 1e9
        fb = float(np.mean(flc_b[idx])) * archive_n / 1e9
        proj_src_gb.append(sb)
        proj_flc_gb.append(fb)
        proj_ratio.append(sb / fb)
        proj_sav_pct.append(100.0 * (1.0 - fb / sb))

    point_src_gb = float(np.mean(src_b)) * archive_n / 1e9
    point_flc_gb = float(np.mean(flc_b)) * archive_n / 1e9
    point_ratio = point_src_gb / point_flc_gb
    point_sav_pct = 100.0 * (1.0 - point_flc_gb / point_src_gb)
    proj_df = pd.DataFrame(
        [
            {
                "n_mimic_audited": n_mimic,
                "avf_before_avl_count": avf_before_avl,
                "avf_before_avl_pct": round(100.0 * avf_before_avl / n_mimic, 2),
                "archive_records_projected": int(archive_n),
                "raw_archive_gb_point": round(point_src_gb, 3),
                "raw_archive_gb_ci95_low": round(
                    float(np.percentile(proj_src_gb, 2.5)), 3
                ),
                "raw_archive_gb_ci95_high": round(
                    float(np.percentile(proj_src_gb, 97.5)), 3
                ),
                "flac_archive_gb_point": round(point_flc_gb, 3),
                "flac_archive_gb_ci95_low": round(
                    float(np.percentile(proj_flc_gb, 2.5)), 3
                ),
                "flac_archive_gb_ci95_high": round(
                    float(np.percentile(proj_flc_gb, 97.5)), 3
                ),
                "overall_ratio_point": round(point_ratio, 4),
                "overall_ratio_ci95_low": round(
                    float(np.percentile(proj_ratio, 2.5)), 4
                ),
                "overall_ratio_ci95_high": round(
                    float(np.percentile(proj_ratio, 97.5)), 4
                ),
                "savings_pct_point": round(point_sav_pct, 2),
                "savings_pct_ci95_low": round(
                    float(np.percentile(proj_sav_pct, 2.5)), 2
                ),
                "savings_pct_ci95_high": round(
                    float(np.percentile(proj_sav_pct, 97.5)), 2
                ),
            }
        ]
    )
    _save_table(proj_df, tables_dir, "track_b_mimic_projection_ci")


def write_enriched_audit_receipt(
    repo_dir: Path,
    scratch_dir: Path,
    tables_dir: Path,
) -> Path:
    """Write phase4_g12ec_audit_receipt_v2.json with full code, parquet, and table hashes."""
    gate = verify_g12ec_unlock_gate(
        protocol_path=repo_dir / "PROTOCOL.md",
        config_path=repo_dir / "configs/frozen_g12ec.yaml",
        lockfile_path=repo_dir / "configs/frozen_g12ec_lock.json",
    )
    orig = json.loads(
        (tables_dir / "phase4_g12ec_audit_receipt.json").read_text(encoding="utf-8")
    )
    git_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True
    ).strip()
    git_dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_dir, text=True
        ).strip()
    )
    single_pass_runner_bytes = subprocess.check_output(
        ["git", "show", "6f28d7b:scripts/run_phase4_g12ec.py"], cwd=repo_dir
    )
    single_pass_runner_sha = hashlib.sha256(single_pass_runner_bytes).hexdigest()

    p4_pred_dir = scratch_dir / "phase4_predictions"
    parquet_hashes = {
        p.name: compute_file_sha256(p)
        for p in sorted(p4_pred_dir.glob("g12ec_*.parquet"))
    }
    eval_split_hashes: dict[str, str] = {}
    for rep in range(5):
        p = p4_pred_dir / f"g12ec_rep{rep}_eval_logits.parquet"
        if p.is_file():
            rids = (
                pd.read_parquet(p, columns=["record_id"])["record_id"]
                .astype(str)
                .tolist()
            )
            eval_split_hashes[f"rep{rep}_eval_ids_sha256"] = hashlib.sha256(
                "\n".join(rids).encode("utf-8")
            ).hexdigest()

    output_table_hashes = {
        p.name: compute_file_sha256(p)
        for p in sorted(tables_dir.glob("*.csv"))
        if p.name.startswith(("phase4_g12ec_", "g12ec_"))
    }
    clinical_table_hashes = {
        p.name: compute_file_sha256(p)
        for p in sorted(tables_dir.glob("*.csv"))
        if p.name.startswith(("clinical_", "demographic_subgroup_"))
    }

    receipt_v2 = {
        **orig,
        "addendum_generated_utc": datetime.now(UTC).isoformat(),
        "single_pass_status": "UNMODIFIED_NO_NEW_FORWARD_PASS",
        "gate2_reverified": {
            "protocol_sha256": gate.protocol_sha256,
            "config_sha256": gate.config_sha256,
            "lockfile_sha256": compute_file_sha256(
                repo_dir / "configs/frozen_g12ec_lock.json"
            ),
        },
        "git_head_at_addendum": git_head,
        "generated_from_dirty_tree": git_dirty,
        "script_hashes_sha256": {
            "scripts/run_phase4_g12ec.py@6f28d7b_single_pass": single_pass_runner_sha,
            "scripts/run_phase4_g12ec.py": compute_file_sha256(
                repo_dir / "scripts/run_phase4_g12ec.py"
            ),
            "scripts/reanalyze_saved_predictions.py": compute_file_sha256(
                repo_dir / "scripts/reanalyze_saved_predictions.py"
            ),
        },
        "runner_post_execution_diff_note": (
            "Commit 17d02bf changed only L5 LabelBudgetLedger(budget_n=None) to "
            "budget_n=len(draw.adapt_ids) in scripts/run_phase4_g12ec.py for "
            "strict budget metadata hardening; locked G12EC was never re-run "
            "after the single-pass execution recorded at commit 6f28d7b."
        ),
        "saved_g12ec_prediction_parquets_sha256": parquet_hashes,
        "g12ec_eval_split_id_digests": eval_split_hashes,
        "g12ec_output_tables_sha256": output_table_hashes,
        "exploratory_clinical_tables_sha256": clinical_table_hashes,
        "reanalysis_notes": (
            "All tables in g12ec_primary_preregistered_hypotheses, "
            "g12ec_exploratory_comparisons, clinical_*, and "
            "demographic_subgroup_fairness were computed strictly read-only from "
            "the immutable single-pass prediction parquets saved on 2026-12-29T05:32:57Z."
        ),
    }
    out_p = tables_dir / "phase4_g12ec_audit_receipt_v2.json"
    out_p.write_text(json.dumps(receipt_v2, indent=2) + "\n", encoding="utf-8")
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, default=Path("."))
    parser.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--skip-boot-and-clinical", action="store_true")
    parser.add_argument("--clinical-only", action="store_true")
    parser.add_argument("--receipt-only", action="store_true")
    args = parser.parse_args()

    repo_dir = args.repo_dir.resolve()
    tables_dir = repo_dir / "reports/tables"
    if args.receipt_only:
        receipt_p = write_enriched_audit_receipt(repo_dir, args.scratch_dir, tables_dir)
        print("Updated receipt only:", receipt_p, flush=True)
        return
    if args.clinical_only:
        chap_reps = _load_replicate_parquets(
            args.scratch_dir / "phase3_predictions", "chapman"
        )
        g12_reps = _load_replicate_parquets(
            args.scratch_dir / "phase4_predictions", "g12ec"
        )
        print(
            "[Clinical + Fairness] Computing OOF thresholds + cohort-consistent "
            "B=1000 cluster bootstrap 95% CIs...",
            flush=True,
        )
        run_clinical_and_fairness_analyses(
            args.scratch_dir, chap_reps, g12_reps, tables_dir
        )
        receipt_p = write_enriched_audit_receipt(repo_dir, args.scratch_dir, tables_dir)
        print(
            "Done! Updated clinical/fairness tables + receipt:", receipt_p, flush=True
        )
        return
    if not args.skip_boot_and_clinical:
        chap_reps = _load_replicate_parquets(
            args.scratch_dir / "phase3_predictions", "chapman"
        )
        g12_reps = _load_replicate_parquets(
            args.scratch_dir / "phase4_predictions", "g12ec"
        )

        print(
            "[1/4] Reanalyzing G12EC primary pre-registered (H1-H4) vs exploratory tests...",
            flush=True,
        )
        prim_df, expl_df = run_g12ec_hypothesis_reanalysis(g12_reps, tables_dir)
        print(
            prim_df[
                [
                    "hypothesis",
                    "delta",
                    "p_value_b1000",
                    "p_holm_b1000",
                    "p_holm_b2500",
                    "verdict",
                ]
            ].to_string(index=False),
            flush=True,
        )
        print(
            expl_df[
                ["comparison", "delta", "p_value_b2500", "p_holm_exploratory"]
            ].to_string(index=False),
            flush=True,
        )

        print(
            "[2/4] Computing operating points, Decision Curve Analysis, alert burden, and sex/age fairness...",
            flush=True,
        )
        run_clinical_and_fairness_analyses(
            args.scratch_dir, chap_reps, g12_reps, tables_dir
        )

    print(
        "[3/4] Building QA-valid Table 1, Ningbo QA exclusion sensitivity, and MIMIC 5,000 CI...",
        flush=True,
    )
    run_qa_table1_and_mimic_ci(args.scratch_dir, tables_dir)

    print("[4/4] Writing enriched cryptographic audit addendum...", flush=True)
    receipt_p = write_enriched_audit_receipt(repo_dir, args.scratch_dir, tables_dir)
    print("Done! Wrote:", receipt_p, flush=True)


if __name__ == "__main__":
    main()
