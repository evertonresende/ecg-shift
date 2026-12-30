#!/usr/bin/env python3
"""Render all redesigned and newly added MIT-grade publication figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_shift.constants import PRIMARY_CLASSES
from ecg_shift.evaluation import (
    plot_adaptation_ladder,
    plot_decision_curves,
    plot_fair_l5_ablation,
    plot_multiseed_3arch_summary,
    plot_reliability_grid,
    plot_subgroup_fairness,
    plot_track_b_codec_comparison,
)

DEFAULT_SCRATCH = Path(
    "/home/ubuntu/.t3/userdata/providers/antigravity/"
    "ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/"
    "antigravity-acp/brain/5275b752-6d15-47c9-9445-d04a7be1a5c2/scratch"
)


def _stack_replicates_for_reliability(
    pred_dir: Path,
    stem: str,
    rungs: list[tuple[str, str]],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], int]:
    """Pool all shared replicate holdouts so reliability plots reflect every draw."""
    dfs: list[pd.DataFrame] = []
    for rep in range(5):
        p = pred_dir / f"{stem}_rep{rep}_eval_logits.parquet"
        if p.is_file():
            df = pd.read_parquet(p)
            if all(f"{pref}_logit_AF" in df.columns for _, pref in rungs):
                dfs.append(df)
    if not dfs:
        raise FileNotFoundError(f"No matching parquets for {stem} in {pred_dir}")
    cat = pd.concat(dfs, ignore_index=True)
    y = np.column_stack(
        [cat[f"y_{c}"].to_numpy(dtype=np.float64) for c in PRIMARY_CLASSES]
    )
    m = np.column_stack(
        [cat[f"mask_{c}"].to_numpy(dtype=np.float64) > 0.5 for c in PRIMARY_CLASSES]
    )
    logits_map = {
        lbl: np.column_stack(
            [
                cat[f"{pref}_logit_{c}"].to_numpy(dtype=np.float64)
                for c in PRIMARY_CLASSES
            ]
        )
        for lbl, pref in rungs
    }
    return y, m, logits_map, len(dfs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, default=Path("."))
    parser.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH)
    args = parser.parse_args()

    repo = args.repo_dir.resolve()
    tables = repo / "reports/tables"
    figs = repo / "reports/figures"
    figs.mkdir(parents=True, exist_ok=True)

    # 1. Redesigned 3-panel adaptation ladders (Chapman + Locked G12EC)
    p3_sum = pd.read_csv(tables / "phase3_ladder_summary.csv")
    chap_sum = p3_sum[p3_sum["eval_cohort"] == "Chapman-Shaoxing"]
    plot_adaptation_ladder(
        chap_sum,
        figs / "phase3_chapman_ladder.png",
        title="Phase 3 Development Target (Chapman-Shaoxing): Adaptation Ladder (L0 to L5)",
    )
    p4_sum = pd.read_csv(tables / "phase4_g12ec_ladder_summary.csv")
    plot_adaptation_ladder(
        p4_sum,
        figs / "phase4_g12ec_ladder.png",
        title="Phase 4 Locked Single-Pass External Test (G12EC, SSL-Unseen): L0 to L5",
    )

    # 2. Redesigned pooled multi-replicate reliability diagrams with density rugs
    rungs = [
        ("L0 (Source)", "ecg_jepa_L0_b0"),
        ("L1 (Saerens EM)", "ecg_jepa_L1_em_b0"),
        ("L2 (BCTS N=256)", "ecg_jepa_L2_bcts_b256"),
        ("L3 (Linear pool)", "ecg_jepa_L3_linear_bpool"),
        ("L4 (Arm S pool)", "ecg_jepa_L4_arm_S_bpool"),
    ]
    for stem, pred_sub, out_name, label in [
        (
            "chapman",
            "phase3_predictions",
            "phase3_chapman_reliability.png",
            "Chapman-Shaoxing",
        ),
        ("g12ec", "phase4_predictions", "phase4_g12ec_reliability.png", "Locked G12EC"),
    ]:
        pdir = args.scratch_dir / pred_sub
        if pdir.is_dir():
            y, m, lg_map, n_rep = _stack_replicates_for_reliability(pdir, stem, rungs)
            plot_reliability_grid(
                y,
                lg_map,
                PRIMARY_CLASSES,
                figs / out_name,
                mask=m,
                title=f"{label} Reliability Diagrams (ECG-JEPA, Pooled Across K={n_rep} Replicates)",
            )

    # 3. Decision Curve Analysis (Net Benefit) and Demographic Fairness figures
    dca_p = tables / "clinical_decision_curves.csv"
    if dca_p.is_file():
        dca_df = pd.read_csv(dca_p)
        plot_decision_curves(
            dca_df,
            figs / "g12ec_decision_curves.png",
            cohort="G12EC",
            title="Decision Curve Analysis (Exploratory, Locked G12EC): Net Benefit by Rung",
        )
        plot_decision_curves(
            dca_df,
            figs / "chapman_decision_curves.png",
            cohort="Chapman-Shaoxing",
            title="Decision Curve Analysis (Chapman-Shaoxing): Net Benefit by Rung",
        )

    fair_p = tables / "demographic_subgroup_fairness.csv"
    if fair_p.is_file():
        fair_df = pd.read_csv(fair_p)
        plot_subgroup_fairness(
            fair_df,
            figs / "g12ec_subgroup_fairness.png",
            cohort="G12EC",
            title="Demographic Subgroup Fairness and Calibration Audit (Exploratory, G12EC)",
        )
        plot_subgroup_fairness(
            fair_df,
            figs / "chapman_subgroup_fairness.png",
            cohort="Chapman-Shaoxing",
            title="Demographic Subgroup Fairness and Calibration Audit (Chapman-Shaoxing)",
        )

    # 4. Phase 5 GPU figures (rendered automatically once Phase 5 tables arrive)
    p5a_p = tables / "phase5a_fair_l5_summary.csv"
    if p5a_p.is_file():
        p5a_df = pd.read_csv(p5a_p)
        plot_fair_l5_ablation(
            p5a_df,
            figs / "phase5a_fair_l5_ablation.png",
            cohort="Chapman-Shaoxing",
        )

    p5b_p = tables / "phase5b_multiseed_summary.csv"
    if p5b_p.is_file():
        p5b_df = pd.read_csv(p5b_p)
        plot_multiseed_3arch_summary(
            p5b_df,
            figs / "phase5b_multiseed_3arch.png",
        )

    tb_p = tables / "track_b_codec_comparison_summary.csv"
    if tb_p.is_file():
        tb_df = pd.read_csv(tb_p)
        plot_track_b_codec_comparison(
            tb_df,
            figs / "track_b_codec_comparison.png",
        )

    print("Rendered publication figures cleanly into", figs)


if __name__ == "__main__":
    main()
