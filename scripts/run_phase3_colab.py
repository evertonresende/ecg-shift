#!/usr/bin/env python3
"""Phase 3 full L0-L5 label-budgeted adaptation ladder on Chapman-Shaoxing and Ningbo.

Executes on Google Colab GPU (H100 / L4 / T4) strictly following PLAN.md §2.4-2.5:
- Primary dev target: Chapman-Shaoxing (all 6 primary classes valid), budgets
  N in {256, 1024, pool} with paired draws K = 5 / 5 / 3 at natural prevalence.
- Diagnostic cohort: Ningbo (5 valid classes, AF strictly masked + af_or_afl
  composite sensitivity) for label-policy shift analysis.
- Inductive L1 (Saerens EM and AdaBN) fits strictly on the disjoint unlabeled
  candidate pool (complement of eval_ids) and evaluates inductively on eval_ids.
- Compares XResNet1D101 and ECG-JEPA across L0, L1 (Saerens EM, AdaBN,
  AdaBN+EM), L2 (BCTS C+1=7 params), L3 (fast feature-cached Linear head),
  L4 (Arm S source-init LoRA vs. Arm B backbone-direct LoRA with fp32 merge
  parity check), and L5 (Full FT at pool only).
- Uses cohort-consistent replicate-averaged paired bootstrap across all shared
  replicates with Holm-Bonferroni FWER adjustment.
- Never touches locked G12EC data (enforced by LabelBudgetLedger at entry).
"""

from __future__ import annotations

import argparse
import gc
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

from ecg_shift.constants import (
    DEFAULT_SAMPLING_RATE_HZ,
    INDEPENDENT_8_LEADS,
    PRIMARY_CLASSES,
)
from ecg_shift.evaluation import (
    compute_multilabel_metrics,
    decompose_sb_error_by_hr_zone,
    estimate_hr_xqrs,
    holm_bonferroni_adjust,
    paired_bootstrap_across_replicates,
    plot_adaptation_ladder,
    plot_reliability_grid,
    plot_sb_hr_zone_decomposition,
)
from ecg_shift.models import (
    ECG_JEPA_MULTIBLOCK_SHA256,
    ECGJEPAEncoder,
    ECGJEPAForClassification,
    XResNet1D101,
    load_ecg_jepa_encoder,
)
from ecg_shift.training import (
    AdaptationTrainConfig,
    CohortTensorBundle,
    LabelBudgetLedger,
    PairedTargetDraw,
    adapt_ecg_jepa_lora,
    adapt_full_finetune,
    adapt_linear_head_on_features,
    apply_adabn,
    apply_saerens_prior_shift,
    generate_paired_target_draws,
    load_cohort_shards_in_memory,
    predict_logits_and_embeddings,
    run_l2_bcts_adaptation,
    saerens_em_prior_shift,
    subset_bundle_by_record_ids,
    summarize_ladder_replicates,
)

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from run_phase2_colab import (
    _copy_if_persist,
    ensure_ecg_jepa_checkpoint,
    ensure_stage_and_shards,
)


def _load_source_models_cpu(
    ckpt_dir: Path,
    jepa_ssl_path: Path,
) -> tuple[XResNet1D101, ECGJEPAForClassification, ECGJEPAForClassification]:
    """Load Phase 2 source models on CPU to keep GPU VRAM free for active runs."""
    xr_path = ckpt_dir / "xresnet1d101_ptbxl.safetensors"
    ft_path = ckpt_dir / "ecg_jepa_ft_ptbxl.safetensors"
    if not xr_path.is_file() or not ft_path.is_file():
        raise FileNotFoundError(
            f"Phase 2 source checkpoints missing in {ckpt_dir}. "
            "Run scripts/run_phase2_colab.py first."
        )

    xresnet = XResNet1D101(in_channels=8, num_classes=len(PRIMARY_CLASSES), dropout=0.1)
    xresnet.load_state_dict(load_file(str(xr_path)), strict=True)
    xresnet.eval()

    # Load verified SSL checkpoint once (for Arm B); Arm S loads full FT safetensors.
    arm_b_encoder = load_ecg_jepa_encoder(
        jepa_ssl_path,
        map_location="cpu",
        expected_sha256=ECG_JEPA_MULTIBLOCK_SHA256,
    )
    arm_b_model = ECGJEPAForClassification(
        arm_b_encoder, num_classes=len(PRIMARY_CLASSES)
    )
    arm_b_model.eval()

    arm_s_model = ECGJEPAForClassification(
        ECGJEPAEncoder(), num_classes=len(PRIMARY_CLASSES)
    )
    arm_s_model.load_state_dict(load_file(str(ft_path)), strict=True)
    arm_s_model.eval()
    return xresnet, arm_s_model, arm_b_model


def _record_eval(
    rep_rows: list[dict[str, object]],
    per_class_rows: list[dict[str, object]],
    *,
    eval_cohort: str,
    method: str,
    budget: int | str,
    replicate: int,
    eval_bundle: CohortTensorBundle,
    eval_logits: np.ndarray,
    n_labels_spent: int,
    n_trainable_params: int = 0,
    merge_max_abs_diff: float | None = None,
) -> dict[str, float]:
    pc_df, macro = compute_multilabel_metrics(
        eval_bundle.labels,
        eval_logits,
        class_names=PRIMARY_CLASSES,
        mask=(eval_bundle.masks > 0.5),
    )
    rep_rows.append(
        {
            "eval_cohort": eval_cohort,
            "method": method,
            "budget": str(budget),
            "replicate": replicate,
            "n_eval": len(eval_bundle.record_ids),
            "n_labels_spent": n_labels_spent,
            "n_trainable_params": n_trainable_params,
            "merge_max_abs_diff": (
                round(merge_max_abs_diff, 8)
                if merge_max_abs_diff is not None
                else np.nan
            ),
            "macro_auroc": round(macro["macro_auroc"], 4),
            "macro_auprc": round(macro["macro_auprc"], 4),
            "macro_brier": round(macro["macro_brier"], 4),
            "macro_ece": round(macro["macro_ece"], 4),
            "macro_ace": round(macro["macro_ace"], 4),
            "macro_abs_cal_intercept_citl": round(
                macro["macro_abs_cal_intercept_citl"], 4
            ),
            "macro_abs_cal_slope_err": round(macro["macro_abs_cal_slope_err"], 4),
        }
    )
    for row in pc_df.to_dict(orient="records"):
        per_class_rows.append(
            {
                "eval_cohort": eval_cohort,
                "method": method,
                "budget": str(budget),
                "replicate": replicate,
                **row,
            }
        )
    return macro


def _make_adapt_config(
    *,
    budget: int | str,
    rung: str,
    model_family: str,
    seed: int,
    batch_size_jepa: int,
    grad_accum_jepa: int,
) -> AdaptationTrainConfig:
    """Fixed deterministic adaptation schedule (zero extra target val labels)."""
    is_pool = budget == "pool"
    if rung == "L3":
        return AdaptationTrainConfig(
            epochs=25 if not is_pool else 15,
            batch_size=64 if not is_pool else 256,
            grad_accum_steps=1,
            lr=3e-3,
            weight_decay=1e-4,
            seed=seed,
        )
    if rung == "L4":
        return AdaptationTrainConfig(
            epochs=15 if budget == 256 else (12 if budget == 1024 else 8),
            batch_size=batch_size_jepa,
            grad_accum_steps=grad_accum_jepa,
            lr=3e-4,
            weight_decay=1e-2,
            lora_r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            seed=seed,
        )
    if model_family == "ecg_jepa":
        return AdaptationTrainConfig(
            epochs=8,
            batch_size=batch_size_jepa,
            grad_accum_steps=grad_accum_jepa,
            lr=3e-4,
            encoder_lr=3e-5,
            weight_decay=1e-2,
            seed=seed,
        )
    return AdaptationTrainConfig(
        epochs=15,
        batch_size=64,
        grad_accum_steps=1,
        lr=3e-4,
        weight_decay=1e-2,
        seed=seed,
    )


def run_cohort_ladder(
    *,
    cohort_name: str,
    bundle: CohortTensorBundle,
    source_priors: np.ndarray,
    xresnet_cpu: XResNet1D101,
    arm_s_cpu: ECGJEPAForClassification,
    arm_b_cpu: ECGJEPAForClassification,
    draws: list[PairedTargetDraw],
    device: torch.device,
    seed: int,
    batch_size_jepa: int,
    grad_accum_jepa: int,
    run_full_l4_l5: bool = True,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    dict[tuple[str, str, int], np.ndarray],
    dict[int, tuple[str, ...]],
]:
    """Run paired inductive L0-L5 ladder on one target cohort."""
    # Entry guard: blocks locked G12EC immediately before any GPU pass.
    _entry_guard = LabelBudgetLedger(target_site=cohort_name, budget_n=0)
    if _entry_guard.n_spent != 0:
        raise RuntimeError("Entry guard must start at 0 spent labels")

    rep_rows: list[dict[str, object]] = []
    per_class_rows: list[dict[str, object]] = []
    eval_logits_map: dict[tuple[str, str, int], np.ndarray] = {}

    # Extract full-cohort L0 logits and frozen features once (saves >500k ViT passes).
    xr_gpu = xresnet_cpu.to(device)
    xr_full_l0, xr_full_feats = predict_logits_and_embeddings(
        xr_gpu,
        bundle.signals_f16,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    xresnet_cpu.to("cpu")
    torch.cuda.empty_cache()

    arms_gpu = arm_s_cpu.to(device)
    jepa_full_l0, jepa_full_feats = predict_logits_and_embeddings(
        arms_gpu,
        bundle.signals_f16,
        batch_size=64,
        device=device,
        extract_embeddings=True,
    )
    arm_s_cpu.to("cpu")
    torch.cuda.empty_cache()
    assert xr_full_feats is not None and jepa_full_feats is not None

    xr_total_params = sum(p.numel() for p in xresnet_cpu.parameters())
    jepa_total_params = sum(p.numel() for p in arm_s_cpu.parameters())

    eval_by_rep: dict[int, tuple[str, ...]] = {}
    for d in draws:
        eval_by_rep.setdefault(d.replicate, d.eval_ids)

    idx_map = {rid: i for i, rid in enumerate(bundle.record_ids)}
    all_rid_list = list(bundle.record_ids)

    # Inductive L0 and L1 (fit L1 strictly on disjoint unlabeled complement pool_ids)
    for rep, eval_ids in sorted(eval_by_rep.items()):
        eval_set = set(eval_ids)
        pool_ids = tuple(r for r in all_rid_list if r not in eval_set)
        pool_idx = np.asarray([idx_map[r] for r in pool_ids], dtype=np.int64)
        eval_idx = np.asarray([idx_map[r] for r in eval_ids], dtype=np.int64)
        pool_b = subset_bundle_by_record_ids(bundle, pool_ids)
        eval_b = subset_bundle_by_record_ids(bundle, eval_ids)

        # L0: Source-only
        xr_l0_eval = xr_full_l0[eval_idx]
        jp_l0_eval = jepa_full_l0[eval_idx]
        eval_logits_map[("xresnet_L0", "0", rep)] = xr_l0_eval
        eval_logits_map[("ecg_jepa_L0", "0", rep)] = jp_l0_eval
        _record_eval(
            rep_rows,
            per_class_rows,
            eval_cohort=cohort_name,
            method="xresnet_L0",
            budget=0,
            replicate=rep,
            eval_bundle=eval_b,
            eval_logits=xr_l0_eval,
            n_labels_spent=0,
        )
        _record_eval(
            rep_rows,
            per_class_rows,
            eval_cohort=cohort_name,
            method="ecg_jepa_L0",
            budget=0,
            replicate=rep,
            eval_bundle=eval_b,
            eval_logits=jp_l0_eval,
            n_labels_spent=0,
        )

        # Inductive L1 Saerens EM: fit prior shift on unlabeled pool_idx -> apply to eval
        xr_em_fit = saerens_em_prior_shift(xr_full_l0[pool_idx], source_priors)
        xr_em_eval = apply_saerens_prior_shift(xr_l0_eval, xr_em_fit).astype(np.float32)

        jp_em_fit = saerens_em_prior_shift(jepa_full_l0[pool_idx], source_priors)
        jp_em_eval = apply_saerens_prior_shift(jp_l0_eval, jp_em_fit).astype(np.float32)

        # Inductive L1 AdaBN: compute BN stats strictly on unlabeled pool_b -> eval on eval_b
        xr_adabn_m = apply_adabn(
            xresnet_cpu, pool_b.signals_f16, device=device, seed=seed + rep
        )
        xr_adabn_pool, _ = predict_logits_and_embeddings(
            xr_adabn_m, pool_b.signals_f16, batch_size=128, device=device
        )
        xr_adabn_eval, _ = predict_logits_and_embeddings(
            xr_adabn_m, eval_b.signals_f16, batch_size=128, device=device
        )
        del xr_adabn_m, pool_b
        torch.cuda.empty_cache()

        xr_adabn_em_fit = saerens_em_prior_shift(xr_adabn_pool, source_priors)
        xr_adabn_em_eval = apply_saerens_prior_shift(
            xr_adabn_eval, xr_adabn_em_fit
        ).astype(np.float32)

        for m_tag, lg in [
            ("xresnet_L1_em", xr_em_eval),
            ("xresnet_L1_adabn", xr_adabn_eval),
            ("xresnet_L1_adabn_em", xr_adabn_em_eval),
            ("ecg_jepa_L1_em", jp_em_eval),
        ]:
            eval_logits_map[(m_tag, "0", rep)] = lg
            _record_eval(
                rep_rows,
                per_class_rows,
                eval_cohort=cohort_name,
                method=m_tag,
                budget=0,
                replicate=rep,
                eval_bundle=eval_b,
                eval_logits=lg,
                n_labels_spent=0,
            )

    # Supervised rungs L2, L3 (cached features), L4 (Arm S & B), and L5 (pool only)
    for draw in draws:
        b_str = str(draw.budget)
        b_limit = None if draw.budget == "pool" else int(draw.budget)
        eval_b = subset_bundle_by_record_ids(bundle, draw.eval_ids)
        run_seed = seed + 100 * draw.replicate + (0 if b_limit is None else b_limit)
        print(
            f"[{cohort_name}] Budget={b_str} rep={draw.replicate} "
            f"(adapt={len(draw.adapt_ids)}, eval={len(draw.eval_ids)})",
            flush=True,
        )

        # L2: BCTS on XResNet & ECG-JEPA
        for m_tag, full_lg in [
            ("xresnet_L2_bcts", xr_full_l0),
            ("ecg_jepa_L2_bcts", jepa_full_l0),
        ]:
            ledger = LabelBudgetLedger(target_site=cohort_name, budget_n=b_limit)
            out, _ = run_l2_bcts_adaptation(bundle, full_lg, draw, ledger)
            eval_logits_map[(m_tag, b_str, draw.replicate)] = out.eval_logits
            _record_eval(
                rep_rows,
                per_class_rows,
                eval_cohort=cohort_name,
                method=m_tag,
                budget=b_str,
                replicate=draw.replicate,
                eval_bundle=eval_b,
                eval_logits=out.eval_logits,
                n_labels_spent=out.n_labels_spent,
                n_trainable_params=out.n_trainable_params,
            )

        # L3: Fast feature-cached Linear head adaptation (mathematically exact for frozen backbone)
        l3_cfg = _make_adapt_config(
            budget=draw.budget,
            rung="L3",
            model_family="ecg_jepa",
            seed=run_seed,
            batch_size_jepa=batch_size_jepa,
            grad_accum_jepa=grad_accum_jepa,
        )
        for m_tag, head_mod, feats, tot_p in [
            ("xresnet_L3_linear", xresnet_cpu.head, xr_full_feats, xr_total_params),
            ("ecg_jepa_L3_linear", arm_s_cpu.head, jepa_full_feats, jepa_total_params),
        ]:
            ledger = LabelBudgetLedger(target_site=cohort_name, budget_n=b_limit)
            out = adapt_linear_head_on_features(
                head_mod,
                feats,
                bundle,
                draw,
                ledger,
                l3_cfg,
                n_total_params=tot_p,
                device=device,
            )
            eval_logits_map[(m_tag, b_str, draw.replicate)] = out.eval_logits
            _record_eval(
                rep_rows,
                per_class_rows,
                eval_cohort=cohort_name,
                method=m_tag,
                budget=b_str,
                replicate=draw.replicate,
                eval_bundle=eval_b,
                eval_logits=out.eval_logits,
                n_labels_spent=out.n_labels_spent,
                n_trainable_params=out.n_trainable_params,
            )

        if not run_full_l4_l5:
            continue

        # L4: Two-arm LoRA (Arm S source-initialized vs. Arm B backbone-direct)
        l4_cfg = _make_adapt_config(
            budget=draw.budget,
            rung="L4",
            model_family="ecg_jepa",
            seed=run_seed,
            batch_size_jepa=batch_size_jepa,
            grad_accum_jepa=grad_accum_jepa,
        )
        for arm, m_tag, base_m, reinit in [
            ("S", "ecg_jepa_L4_arm_S", arm_s_cpu, False),
            ("B", "ecg_jepa_L4_arm_B", arm_b_cpu, True),
        ]:
            ledger = LabelBudgetLedger(target_site=cohort_name, budget_n=b_limit)
            out = adapt_ecg_jepa_lora(
                base_m,
                bundle,
                draw,
                ledger,
                l4_cfg,
                arm=arm,
                device=device,
                reinit_head=reinit,
            )
            eval_logits_map[(m_tag, b_str, draw.replicate)] = out.eval_logits
            _record_eval(
                rep_rows,
                per_class_rows,
                eval_cohort=cohort_name,
                method=m_tag,
                budget=b_str,
                replicate=draw.replicate,
                eval_bundle=eval_b,
                eval_logits=out.eval_logits,
                n_labels_spent=out.n_labels_spent,
                n_trainable_params=out.n_trainable_params,
                merge_max_abs_diff=out.merge_max_abs_diff,
            )
            torch.cuda.empty_cache()

        # L5: Full Fine-Tuning strictly at budget='pool'
        if draw.budget == "pool":
            for m_tag, fam, base_m in [
                ("xresnet_L5_full_ft", "xresnet", xresnet_cpu),
                ("ecg_jepa_L5_full_ft", "ecg_jepa", arm_s_cpu),
            ]:
                l5_cfg = _make_adapt_config(
                    budget="pool",
                    rung="L5",
                    model_family=fam,
                    seed=run_seed,
                    batch_size_jepa=batch_size_jepa,
                    grad_accum_jepa=grad_accum_jepa,
                )
                ledger = LabelBudgetLedger(
                    target_site=cohort_name, budget_n=len(draw.adapt_ids)
                )
                out = adapt_full_finetune(
                    base_m, bundle, draw, ledger, l5_cfg, device=device
                )
                eval_logits_map[(m_tag, "pool", draw.replicate)] = out.eval_logits
                _record_eval(
                    rep_rows,
                    per_class_rows,
                    eval_cohort=cohort_name,
                    method=m_tag,
                    budget="pool",
                    replicate=draw.replicate,
                    eval_bundle=eval_b,
                    eval_logits=out.eval_logits,
                    n_labels_spent=out.n_labels_spent,
                    n_trainable_params=out.n_trainable_params,
                )
                torch.cuda.empty_cache()
        gc.collect()

    return rep_rows, per_class_rows, eval_logits_map, eval_by_rep


def _xqrs_worker(sig_f16: np.ndarray) -> float:
    """Compute objective xqrs heart rate (bpm) on one 250 Hz 8-lead record."""
    res = estimate_hr_xqrs(
        np.asarray(sig_f16, dtype=np.float64),
        INDEPENDENT_8_LEADS,
        float(DEFAULT_SAMPLING_RATE_HZ),
    )
    return float(res.hr_bpm) if res.hr_bpm is not None else float("nan")


def _compute_or_load_eval_xqrs_hr(
    eval_bundle: CohortTensorBundle,
    cache_path: Path,
) -> np.ndarray:
    """Compute or load cached wfdb.processing.xqrs heart rates for eval_bundle."""
    if cache_path.is_file():
        cached = pd.read_parquet(cache_path)
        hr_map = dict(
            zip(cached["record_id"].astype(str), cached["xqrs_hr_bpm"], strict=True)
        )
        if all(r in hr_map for r in eval_bundle.record_ids):
            return np.asarray(
                [hr_map[r] for r in eval_bundle.record_ids], dtype=np.float64
            )

    n_workers = min(8, max(1, os.cpu_count() or 2))
    signals = [eval_bundle.signals_f16[i] for i in range(len(eval_bundle.record_ids))]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        hrs = list(pool.map(_xqrs_worker, signals, chunksize=64))
    hr_arr = np.asarray(hrs, dtype=np.float64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"record_id": list(eval_bundle.record_ids), "xqrs_hr_bpm": hr_arr}
    ).to_parquet(cache_path, index=False)
    return hr_arr


def _persist_eval_logits(
    out_dir: Path,
    persist_dir: Path | None,
    cohort_slug: str,
    bundle: CohortTensorBundle,
    eval_logits_map: dict[tuple[str, str, int], np.ndarray],
    eval_by_rep: dict[int, tuple[str, ...]],
    *,
    persist_subdir: str = "phase3_predictions",
    extra_record_maps: dict[str, dict[str, object]] | None = None,
) -> None:
    """Persist per-replicate evaluation logits as compact parquets for offline Phase 5."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for rep, eval_ids in sorted(eval_by_rep.items()):
        eval_b = subset_bundle_by_record_ids(bundle, eval_ids)
        data: dict[str, object] = {
            "record_id": list(eval_b.record_ids),
            "patient_id": list(eval_b.patient_ids),
            "age_years": eval_b.age_years,
            "af_or_afl": eval_b.af_or_afl,
        }
        if extra_record_maps:
            for col_name, mapping in extra_record_maps.items():
                data[col_name] = [mapping[rid] for rid in eval_b.record_ids]
        for c_idx, cls in enumerate(PRIMARY_CLASSES):
            data[f"y_{cls}"] = eval_b.labels[:, c_idx]
            data[f"mask_{cls}"] = eval_b.masks[:, c_idx]
        for (method, budget, r), arr in sorted(eval_logits_map.items()):
            if r != rep:
                continue
            prefix = f"{method}_b{budget}"
            for c_idx, cls in enumerate(PRIMARY_CLASSES):
                data[f"{prefix}_logit_{cls}"] = arr[:, c_idx].astype(np.float32)
        p_file = out_dir / f"{cohort_slug}_rep{rep}_eval_logits.parquet"
        pd.DataFrame(data).to_parquet(p_file, index=False)
        _copy_if_persist(p_file, persist_dir, persist_subdir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ecg-shift Phase 3 ladder on GPU.")
    parser.add_argument(
        "--stage-root", type=Path, default=Path("/content/ecg_shift_stage")
    )
    parser.add_argument("--repo-root", type=Path, default=Path("/content/ecg-shift"))
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--persist-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jepa-batch-size", type=int, default=16)
    parser.add_argument("--jepa-grad-accum", type=int, default=2)
    parser.add_argument("--skip-ningbo-l4", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 3 requires a CUDA GPU runtime (Colab H100/L4/T4).")
    device = torch.device("cuda")
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)

    ckpt_dir = (
        args.ckpt_dir
        if args.ckpt_dir is not None
        else (args.stage_root / "phase2_checkpoints")
    )
    tables_dir = args.repo_root / "reports" / "tables"
    figures_dir = args.repo_root / "reports" / "figures"
    preds_dir = args.stage_root / "phase3_predictions"
    for d in (tables_dir, figures_dir, preds_dir):
        d.mkdir(parents=True, exist_ok=True)

    jepa_ckpt = ensure_ecg_jepa_checkpoint(args.stage_root)
    manifests_dir, shards_dir = ensure_stage_and_shards(args.stage_root)

    ptb_train = load_cohort_shards_in_memory(
        shards_dir / "ptbxl",
        manifests_dir / "ptbxl_shard_index.parquet",
        manifests_dir / "ptbxl_manifest.parquet",
        split="train",
    )
    source_priors = (ptb_train.labels * ptb_train.masks).sum(axis=0) / np.maximum(
        ptb_train.masks.sum(axis=0), 1.0
    )
    del ptb_train

    chap = load_cohort_shards_in_memory(
        shards_dir / "chapman_shaoxing",
        manifests_dir / "chapman_shaoxing_shard_index.parquet",
        manifests_dir / "chapman_shaoxing_manifest.parquet",
    )
    ningbo = load_cohort_shards_in_memory(
        shards_dir / "ningbo",
        manifests_dir / "ningbo_shard_index.parquet",
        manifests_dir / "ningbo_manifest.parquet",
    )
    xresnet_cpu, arm_s_cpu, arm_b_cpu = _load_source_models_cpu(ckpt_dir, jepa_ckpt)

    chap_draws = generate_paired_target_draws(
        chap.record_ids,
        budgets=(256, 1024, "pool"),
        k_by_budget={256: 5, 1024: 5, "pool": 3},
        pool_fraction=0.5,
        seed=args.seed,
    )
    chap_rows, chap_pc_rows, chap_logits, chap_eval_by_rep = run_cohort_ladder(
        cohort_name="Chapman-Shaoxing",
        bundle=chap,
        source_priors=source_priors,
        xresnet_cpu=xresnet_cpu,
        arm_s_cpu=arm_s_cpu,
        arm_b_cpu=arm_b_cpu,
        draws=chap_draws,
        device=device,
        seed=args.seed,
        batch_size_jepa=args.jepa_batch_size,
        grad_accum_jepa=args.jepa_grad_accum,
        run_full_l4_l5=True,
    )
    _persist_eval_logits(
        preds_dir,
        args.persist_dir,
        "chapman",
        chap,
        chap_logits,
        chap_eval_by_rep,
    )
    pd.DataFrame(chap_rows).to_csv(
        preds_dir / "chapman_replicates_checkpoint.csv", index=False
    )
    pd.DataFrame(chap_pc_rows).to_csv(
        preds_dir / "chapman_per_class_checkpoint.csv", index=False
    )
    print(
        f"[Phase 3] Chapman-Shaoxing complete in {time.perf_counter() - t_start:.1f}s "
        f"({len(chap_rows)} replicate rows). Starting Ningbo...",
        flush=True,
    )

    ningbo_draws = generate_paired_target_draws(
        ningbo.record_ids,
        budgets=(256, 1024, "pool"),
        k_by_budget={256: 3, 1024: 3, "pool": 1},
        pool_fraction=0.5,
        seed=args.seed,
    )
    ningbo_rows, ningbo_pc_rows, ningbo_logits, ningbo_eval_by_rep = run_cohort_ladder(
        cohort_name="Ningbo",
        bundle=ningbo,
        source_priors=source_priors,
        xresnet_cpu=xresnet_cpu,
        arm_s_cpu=arm_s_cpu,
        arm_b_cpu=arm_b_cpu,
        draws=ningbo_draws,
        device=device,
        seed=args.seed + 500,
        batch_size_jepa=args.jepa_batch_size,
        grad_accum_jepa=args.jepa_grad_accum,
        run_full_l4_l5=(not args.skip_ningbo_l4),
    )
    _persist_eval_logits(
        preds_dir,
        args.persist_dir,
        "ningbo",
        ningbo,
        ningbo_logits,
        ningbo_eval_by_rep,
    )

    # Ningbo AF_or_AFL composite sensitivity (source AF logit vs collapsed AFL label)
    af_idx = PRIMARY_CLASSES.index("AF")
    ningbo_af_rows: list[dict[str, object]] = []
    for (method, budget, rep), arr in sorted(ningbo_logits.items()):
        eval_b = subset_bundle_by_record_ids(ningbo, ningbo_eval_by_rep[rep])
        pc_comp, _ = compute_multilabel_metrics(
            eval_b.af_or_afl[:, None],
            arr[:, af_idx : af_idx + 1],
            class_names=("af_or_afl",),
        )
        r = pc_comp.iloc[0].to_dict()
        ningbo_af_rows.append(
            {
                "method": method,
                "budget": budget,
                "replicate": rep,
                "auroc": round(float(r["auroc"]), 4),
                "auprc": round(float(r["auprc"]), 4),
                "brier": round(float(r["brier"]), 4),
                "cal_intercept_citl": round(float(r["cal_intercept_citl"]), 4),
            }
        )

    rep_df = pd.DataFrame(chap_rows + ningbo_rows)
    pc_all_df = pd.DataFrame(chap_pc_rows + ningbo_pc_rows)
    summary_df = summarize_ladder_replicates(rep_df)

    # Cohort-consistent replicate-averaged paired bootstrap across ALL shared K draws
    boot_pairs = [
        (
            "H1_em",
            "ecg_jepa_L0",
            "0",
            "ecg_jepa_L1_em",
            "0",
            "macro_abs_cal_intercept_citl",
        ),
        (
            "H1_adabn",
            "xresnet_L0",
            "0",
            "xresnet_L1_adabn_em",
            "0",
            "macro_abs_cal_intercept_citl",
        ),
        (
            "H2_bcts",
            "ecg_jepa_L0",
            "0",
            "ecg_jepa_L2_bcts",
            "256",
            "macro_abs_cal_intercept_citl",
        ),
        (
            "H3_256",
            "ecg_jepa_L4_arm_B",
            "256",
            "ecg_jepa_L4_arm_S",
            "256",
            "macro_auroc",
        ),
        (
            "H3_1024",
            "ecg_jepa_L4_arm_B",
            "1024",
            "ecg_jepa_L4_arm_S",
            "1024",
            "macro_auroc",
        ),
        (
            "L4_vs_L3",
            "ecg_jepa_L3_linear",
            "1024",
            "ecg_jepa_L4_arm_S",
            "1024",
            "macro_auroc",
        ),
        (
            "H4_pool",
            "ecg_jepa_L5_full_ft",
            "pool",
            "ecg_jepa_L4_arm_S",
            "pool",
            "macro_auroc",
        ),
        (
            "Jepa_vs_XR",
            "xresnet_L5_full_ft",
            "pool",
            "ecg_jepa_L4_arm_S",
            "pool",
            "macro_auroc",
        ),
    ]
    boot_rows: list[dict[str, object]] = []
    for hyp, ma, ba, mb, bb, metric_name in boot_pairs:
        shared_reps = sorted(
            rep
            for rep in chap_eval_by_rep
            if (ma, ba, rep) in chap_logits and (mb, bb, rep) in chap_logits
        )
        if not shared_reps:
            continue
        rep_evals = [
            (chap_eval_by_rep[r], chap_logits[(ma, ba, r)], chap_logits[(mb, bb, r)])
            for r in shared_reps
        ]
        res = paired_bootstrap_across_replicates(
            chap.record_ids,
            chap.labels,
            chap.masks > 0.5,
            rep_evals,
            metric=metric_name,
            class_names=PRIMARY_CLASSES,
            full_groups=chap.patient_ids,
            n_boot=1000,
            seed=args.seed,
        )
        boot_rows.append(
            {
                "hypothesis": hyp,
                "eval_cohort": "Chapman-Shaoxing",
                "n_replicates": len(shared_reps),
                "method_a": f"{ma}@{ba}",
                "method_b": f"{mb}@{bb}",
                **asdict(res),
            }
        )
    boot_df = pd.DataFrame(boot_rows)
    if not boot_df.empty:
        boot_df["p_holm"] = holm_bonferroni_adjust(boot_df["p_value"].tolist())

    # Physiological SB HR-zone error decomposition on Chapman-Shaoxing rep 0
    eval0 = subset_bundle_by_record_ids(chap, chap_eval_by_rep[0])
    chap_eval0_hr = _compute_or_load_eval_xqrs_hr(
        eval0, manifests_dir / "chapman_rep0_xqrs_hr.parquet"
    )
    sb_idx = PRIMARY_CLASSES.index("SB")
    sb_y0 = eval0.labels[:, sb_idx]
    sb_decomp_frames: list[pd.DataFrame] = []
    sb_specs = [
        ("JEPA L0", ("ecg_jepa_L0", "0", 0)),
        ("JEPA L1 EM", ("ecg_jepa_L1_em", "0", 0)),
        ("JEPA L2 BCTS (256)", ("ecg_jepa_L2_bcts", "256", 0)),
        ("JEPA L3 Lin (1024)", ("ecg_jepa_L3_linear", "1024", 0)),
        ("JEPA L4 Arm S (1024)", ("ecg_jepa_L4_arm_S", "1024", 0)),
        ("JEPA L5 FT (pool)", ("ecg_jepa_L5_full_ft", "pool", 0)),
        ("XR L0", ("xresnet_L0", "0", 0)),
        ("XR L1 AdaBN+EM", ("xresnet_L1_adabn_em", "0", 0)),
        ("XR L2 BCTS (256)", ("xresnet_L2_bcts", "256", 0)),
        ("XR L5 FT (pool)", ("xresnet_L5_full_ft", "pool", 0)),
    ]
    for label, key in sb_specs:
        if key not in chap_logits:
            continue
        df_z = decompose_sb_error_by_hr_zone(
            chap_eval0_hr, sb_y0, chap_logits[key][:, sb_idx]
        )
        df_z.insert(0, "method", label)
        df_z.insert(0, "eval_cohort", "Chapman-Shaoxing")
        sb_decomp_frames.append(df_z)
    sb_decomp_df = (
        pd.concat(sb_decomp_frames, ignore_index=True)
        if sb_decomp_frames
        else pd.DataFrame()
    )

    # Chapman-Shaoxing 5-class uncontaminated sensitivity slice (excl. LBBB due to
    # upstream PhysioNet ConditionNames_SNOMED-CT.csv LAFB/LPFB -> LBBB collapse).
    chap_pc_df = pd.DataFrame(chap_pc_rows)
    chap_5c_df = pd.DataFrame()
    if not chap_pc_df.empty:
        sub5 = chap_pc_df[chap_pc_df["class"] != "LBBB"].copy()
        per_rep_5 = sub5.groupby(["method", "budget", "replicate"], as_index=False).agg(
            macro_auroc_5c=("auroc", "mean"),
            macro_auprc_5c=("auprc", "mean"),
            macro_brier_5c=("brier", "mean"),
            macro_ece_5c=("ece", "mean"),
        )
        rows_5c: list[dict[str, object]] = []
        for (method, budget), grp in per_rep_5.groupby(
            ["method", "budget"], sort=False
        ):
            r5: dict[str, object] = {
                "eval_cohort": "Chapman-Shaoxing (5-class excl. LBBB)",
                "method": str(method),
                "budget": str(budget),
                "n_replicates": len(grp),
            }
            for col in (
                "macro_auroc_5c",
                "macro_auprc_5c",
                "macro_brier_5c",
                "macro_ece_5c",
            ):
                vals = grp[col].dropna().to_numpy(dtype=np.float64)
                r5[f"{col}_mean"] = (
                    round(float(np.mean(vals)), 4) if vals.size > 0 else np.nan
                )
                r5[f"{col}_sd"] = (
                    round(float(np.std(vals, ddof=1)), 4) if vals.size > 1 else np.nan
                )
            rows_5c.append(r5)
        chap_5c_df = pd.DataFrame(rows_5c)

    outputs = {
        "phase3_replicates": rep_df,
        "phase3_per_class": pc_all_df,
        "phase3_ladder_summary": summary_df,
        "phase3_chapman_5class_sensitivity": chap_5c_df,
        "phase3_ningbo_af_or_afl": pd.DataFrame(ningbo_af_rows),
        "phase3_bootstrap_holm": boot_df,
        "phase3_sb_hr_zone_decomposition": sb_decomp_df,
    }
    for stem, df in outputs.items():
        csv_p = tables_dir / f"{stem}.csv"
        md_p = tables_dir / f"{stem}.md"
        df.to_csv(csv_p, index=False)
        md_p.write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
        _copy_if_persist(csv_p, args.persist_dir, "tables")
        _copy_if_persist(md_p, args.persist_dir, "tables")

    chap_summary = summary_df[summary_df["eval_cohort"] == "Chapman-Shaoxing"]
    fig_ladder = plot_adaptation_ladder(
        chap_summary,
        figures_dir / "phase3_chapman_ladder.png",
        title="Phase 3 Chapman-Shaoxing Adaptation Ladder (L0 to L5)",
    )
    _copy_if_persist(fig_ladder, args.persist_dir, "figures")

    if not sb_decomp_df.empty:
        jepa_sb_df = sb_decomp_df[sb_decomp_df["method"].str.startswith("JEPA")]
        if not jepa_sb_df.empty:
            fig_sb = plot_sb_hr_zone_decomposition(
                jepa_sb_df,
                figures_dir / "phase3_sb_hr_zone_decomposition.png",
                title=(
                    "Chapman-Shaoxing SB Error Decomposition by xqrs HR Zone "
                    "(ECG-JEPA, Rep 0)"
                ),
            )
            _copy_if_persist(fig_sb, args.persist_dir, "figures")

    rel_map = {
        label: chap_logits[key]
        for label, key in [
            ("L0 (Source)", ("ecg_jepa_L0", "0", 0)),
            ("L1 (Saerens EM)", ("ecg_jepa_L1_em", "0", 0)),
            ("L2 (BCTS N=256)", ("ecg_jepa_L2_bcts", "256", 0)),
            ("L4 (Arm S N=1024)", ("ecg_jepa_L4_arm_S", "1024", 0)),
        ]
        if key in chap_logits
    }
    if rel_map:
        fig_rel = plot_reliability_grid(
            eval0.labels,
            rel_map,
            PRIMARY_CLASSES,
            figures_dir / "phase3_chapman_reliability.png",
            title="Chapman-Shaoxing Reliability Diagrams (ECG-JEPA, Rep 0)",
        )
        _copy_if_persist(fig_rel, args.persist_dir, "figures")

    print("\n=== PHASE 3 LADDER SUMMARY ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    if not boot_df.empty:
        print("\n=== PHASE 3 PAIRED BOOTSTRAP (ALL REPLICATES, HOLM) ===", flush=True)
        print(boot_df.to_string(index=False), flush=True)
    print(f"\n[Phase 3] ALL DONE in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
