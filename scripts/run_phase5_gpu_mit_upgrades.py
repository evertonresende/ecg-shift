#!/usr/bin/env python3
"""Phase 5 MIT-grade GPU & Track B upgrade suite (Colab H100 / A100 / L4).

Strictly excludes locked G12EC (never downloads, reads, or touches G12EC).
Runs three complementary experiments to close every methodological and storage
gap identified in peer review:

1. Experiment 5A (Fair L5 Full FT + L4/L5+BCTS ablation on Chapman-Shaoxing K=3
   and Ningbo K=1): compares fixed-schedule L5 vs. strictly budget-accounted
   internal 85/15 early-stopped + LR/WD-swept L5 (+ post-hoc BCTS) vs. L4 Arm S
   (+ internal BCTS) vs. L3 Linear, all inside the exact same label budget N=pool.
2. Experiment 5B (Multi-seed PTB-XL source training S=3 seeds: 42, 137, 2026 +
   3rd clean-room MIT SSL-unseen architecture InceptionTime1D): trains
   InceptionTime1D (3 seeds), XResNet1D101 (reusing seed 42 + seeds 137, 2026),
   and ECG-JEPA FT (reusing seed 42 + seeds 137, 2026), evaluating all 9 source
   models on PTB-XL test, Chapman-Shaoxing (L0-L4), and Ningbo (L0-L4 + af_or_afl).
3. Experiment 5C (Track B multi-codec storage & cold-cache validation): benchmarks
   wfdb format 16, format 212 (12-bit overflow rate), gzip-6, zstd-3, wfdb FLAC
   516, and FLAC levels (0.0, 0.5, 1.0) with warm-cache and POSIX_FADV_DONTNEED
   cold-cache read latency + full metadata fidelity across 1,000 PTB-XL and
   1,000 MIMIC-IV-ECG clinical 12-lead ECGs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import multiprocessing
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from sklearn.metrics import average_precision_score, roc_auc_score

from ecg_shift.cohort import select_mimic_5000_subjects
from ecg_shift.constants import PRIMARY_CLASSES
from ecg_shift.data import benchmark_record_storage_formats
from ecg_shift.evaluation import (
    compute_multilabel_metrics,
    holm_bonferroni_adjust,
    paired_bootstrap_across_replicates,
    sigmoid_stable,
)
from ecg_shift.models import (
    ECG_JEPA_MULTIBLOCK_SHA256,
    ECGJEPAEncoder,
    ECGJEPAForClassification,
    InceptionTime1D,
    XResNet1D101,
    load_ecg_jepa_encoder,
)
from ecg_shift.protocol import compute_file_sha256
from ecg_shift.training import (
    AdaptationTrainConfig,
    CohortTensorBundle,
    LabelBudgetLedger,
    SourceTrainConfig,
    adapt_ecg_jepa_lora,
    adapt_ecg_jepa_lora_with_internal_bcts,
    adapt_full_finetune,
    adapt_full_finetune_with_internal_val,
    adapt_linear_head_on_features,
    apply_adabn,
    apply_saerens_prior_shift,
    generate_paired_target_draws,
    load_cohort_shards_in_memory,
    predict_logits_and_embeddings,
    run_l2_bcts_adaptation,
    saerens_em_prior_shift,
    save_checkpoint_safetensors,
    subset_bundle_by_record_ids,
    train_source_classifier,
)

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from run_phase1_colab import MIMIC_BASE_URL, _download_with_retry
from run_phase2_colab import (
    _download_ranged_file,
    ensure_ecg_jepa_checkpoint,
    ensure_stage_and_shards,
)


def _save_table(df: pd.DataFrame, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    (out_dir / f"{stem}.md").write_text(
        df.to_markdown(index=False) + "\n", encoding="utf-8"
    )


def _eval_macro_row(
    *,
    cohort: str,
    model_family: str,
    source_seed: int,
    method: str,
    budget: int | str,
    replicate: int,
    bundle: CohortTensorBundle,
    logits: np.ndarray,
    n_labels_spent: int,
    n_trainable_params: int = 0,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    _, macro = compute_multilabel_metrics(
        bundle.labels,
        logits,
        class_names=PRIMARY_CLASSES,
        mask=(bundle.masks > 0.5),
    )
    row: dict[str, object] = {
        "eval_cohort": cohort,
        "model_family": model_family,
        "source_seed": source_seed,
        "method": method,
        "budget": str(budget),
        "replicate": replicate,
        "n_eval": len(bundle.record_ids),
        "n_labels_spent": n_labels_spent,
        "n_trainable_params": n_trainable_params,
        "macro_auroc": round(macro["macro_auroc"], 4),
        "macro_auprc": round(macro["macro_auprc"], 4),
        "macro_brier": round(macro["macro_brier"], 4),
        "macro_ece": round(macro["macro_ece"], 4),
        "macro_ace": round(macro["macro_ace"], 4),
        "macro_abs_citl": round(macro["macro_abs_cal_intercept_citl"], 4),
        "macro_abs_slope_err": round(macro["macro_abs_cal_slope_err"], 4),
    }
    if cohort == "Ningbo":
        y_af = bundle.af_or_afl.astype(np.float64)
        p_af = sigmoid_stable(logits[:, 0])
        if 0 < int(np.sum(y_af == 1.0)) < len(y_af):
            row["ningbo_af_or_afl_auroc"] = round(float(roc_auc_score(y_af, p_af)), 4)
            row["ningbo_af_or_afl_auprc"] = round(
                float(average_precision_score(y_af, p_af)), 4
            )
    if extra:
        row.update(extra)
    return row


def _codec_worker(
    args: tuple[str, str],
) -> list[dict[str, object]]:
    src_str, dataset_tag = args
    with tempfile.TemporaryDirectory(prefix="trackb_cmp_") as tmp_d:
        rows = benchmark_record_storage_formats(
            src_str,
            tmp_d,
            gzip_level=6,
            zstd_level=3,
            include_flac_levels=(0.0, 0.5, 1.0),
        )
        return [{"dataset": dataset_tag, **asdict(r)} for r in rows]


def run_experiment_5c_track_b_codecs(
    stage_root: Path,
    manifests_dir: Path,
    out_tables: Path,
    out_preds: Path,
    *,
    n_per_dataset: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Benchmark wfdb 16, 212, gzip-6, zstd-3, wfdb FLAC 516, and FLAC levels."""
    print(
        f"\n[Exp 5C] Track B multi-codec + cold-cache benchmark "
        f"(n={n_per_dataset} PTB-XL + n={n_per_dataset} MIMIC-IV-ECG)...",
        flush=True,
    )
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # 1. Sample PTB-XL records already staged on local NVMe
    ptb_man = pd.read_parquet(manifests_dir / "ptbxl_manifest.parquet")
    ptb_root_hits = list((stage_root / "raw" / "ptbxl").rglob("ptbxl_database.csv"))
    if not ptb_root_hits:
        raise FileNotFoundError("Staged PTB-XL raw directory missing for Exp 5C")
    ptb_root = ptb_root_hits[0].parent
    ptb_idx = rng.choice(
        len(ptb_man), size=min(n_per_dataset, len(ptb_man)), replace=False
    )
    tasks: list[tuple[str, str]] = [
        (str(ptb_root / str(ptb_man.iloc[int(i)]["rel_path"])), "PTB-XL")
        for i in sorted(ptb_idx)
    ]

    # 2. Download deterministic MIMIC-IV-ECG sample onto local NVMe
    mimic_dir = stage_root / "raw" / "mimic_trackb_cmp"
    mimic_dir.mkdir(parents=True, exist_ok=True)
    rl_path = _download_ranged_file(
        f"{MIMIC_BASE_URL}/record_list.csv", mimic_dir / "record_list.csv", n_parts=12
    )
    selected = select_mimic_5000_subjects(
        pd.read_csv(rl_path), n_subjects=5000, seed=seed
    )
    mimic_idx = rng.choice(
        len(selected), size=min(n_per_dataset, len(selected)), replace=False
    )
    mimic_paths = [str(selected.iloc[int(i)]["path"]) for i in sorted(mimic_idx)]

    def _fetch_mimic(rel_path: str) -> str | None:
        try:
            _download_with_retry(
                f"{MIMIC_BASE_URL}/{rel_path}.hea", mimic_dir / f"{rel_path}.hea"
            )
            _download_with_retry(
                f"{MIMIC_BASE_URL}/{rel_path}.dat", mimic_dir / f"{rel_path}.dat"
            )
            return str(mimic_dir / rel_path)
        except (RuntimeError, OSError):
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        fetched = [p for p in pool.map(_fetch_mimic, mimic_paths) if p is not None]
    for p in fetched:
        tasks.append((p, "MIMIC-IV-ECG"))
    print(
        f"[Exp 5C] Ready: {len(tasks)} records ({len(fetched)} MIMIC downloaded in "
        f"{time.perf_counter() - t0:.1f}s). Running 8-worker codec benchmark...",
        flush=True,
    )

    n_workers = min(8, os.cpu_count() or 4)
    mp_ctx = multiprocessing.get_context("spawn")
    all_rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as ex:
        for res_rows in ex.map(_codec_worker, tasks, chunksize=8):
            all_rows.extend(res_rows)

    per_rec_df = pd.DataFrame(all_rows)
    out_preds.mkdir(parents=True, exist_ok=True)
    per_rec_df.to_parquet(
        out_preds / "track_b_codec_comparison_per_record.parquet", index=False
    )

    summary_rows: list[dict[str, object]] = []
    for (ds, codec), g in per_rec_df.groupby(["dataset", "codec"], sort=True):
        valid = g[g["encoded_bytes"] > 0]
        n_total = len(g)
        n_valid = len(valid)
        n_exact = int((g["bit_exact"] & g["mask_exact"]).sum())
        meta_col = g["metadata_exact"]
        meta_pct: float = (
            float("nan")
            if meta_col.isna().all()
            else round(100.0 * int(meta_col.fillna(False).sum()) / n_total, 2)
        )
        if valid.empty:
            summary_rows.append(
                {
                    "dataset": ds,
                    "codec": codec,
                    "n_records": n_total,
                    "n_valid_records": 0,
                    "bit_mask_exact_pct": round(100.0 * n_exact / n_total, 2),
                    "metadata_exact_pct": meta_pct,
                    "overall_ratio": np.nan,
                    "median_ratio": np.nan,
                    "bits_per_sample": np.nan,
                    "write_p50_ms": np.nan,
                    "warm_read_p50_ms": np.nan,
                    "warm_read_p99_ms": np.nan,
                    "cold_read_p50_ms": np.nan,
                    "cold_read_p99_ms": np.nan,
                }
            )
            continue
        overall_ratio = float(valid["source_bytes"].sum()) / float(
            valid["encoded_bytes"].sum()
        )
        summary_rows.append(
            {
                "dataset": ds,
                "codec": codec,
                "n_records": n_total,
                "n_valid_records": n_valid,
                "bit_mask_exact_pct": round(100.0 * n_exact / n_total, 2),
                "metadata_exact_pct": meta_pct,
                "overall_ratio": round(overall_ratio, 4),
                "median_ratio": round(float(valid["compression_ratio"].median()), 4),
                "bits_per_sample": round(float(valid["bits_per_sample"].mean()), 3),
                "write_p50_ms": round(float(valid["write_seconds"].median() * 1e3), 2),
                "warm_read_p50_ms": round(
                    float(valid["warm_read_seconds"].median() * 1e3), 2
                ),
                "warm_read_p99_ms": round(
                    float(np.percentile(valid["warm_read_seconds"], 99) * 1e3), 2
                ),
                "cold_read_p50_ms": round(
                    float(valid["cold_read_seconds"].median() * 1e3), 2
                ),
                "cold_read_p99_ms": round(
                    float(np.percentile(valid["cold_read_seconds"], 99) * 1e3), 2
                ),
            }
        )
    sum_df = pd.DataFrame(summary_rows)
    _save_table(sum_df, out_tables, "track_b_codec_comparison_summary")
    print(sum_df.to_string(index=False), flush=True)
    print(f"[Exp 5C] Finished in {time.perf_counter() - t0:.1f}s.", flush=True)
    return sum_df


def run_experiment_5a_fair_l5_ablation(
    chap_bundle: CohortTensorBundle,
    ningbo_bundle: CohortTensorBundle,
    xresnet_cpu: XResNet1D101,
    jepa_ft_cpu: ECGJEPAForClassification,
    out_tables: Path,
    out_preds: Path,
    *,
    device: torch.device,
    jepa_batch_size: int = 32,
    jepa_grad_accum: int = 1,
) -> pd.DataFrame:
    """Strictly budget-accounted Fair L5 (85/15 ES + LR/WD grid + BCTS) vs L4/L3."""
    print(
        "\n[Exp 5A] Fair L5 Full FT (internal 85/15 ES + LR/WD sweep + BCTS) vs "
        "L4 Arm S (+ BCTS) and L3 Linear on Chapman-Shaoxing (K=3) and Ningbo (K=1)...",
        flush=True,
    )
    t0 = time.perf_counter()
    rows: list[dict[str, object]] = []
    boot_rows: list[dict[str, object]] = []

    jepa_l5_grid = [
        AdaptationTrainConfig(
            epochs=12,
            batch_size=jepa_batch_size,
            grad_accum_steps=jepa_grad_accum,
            lr=1e-4,
            encoder_lr=1e-5,
            weight_decay=1e-2,
        ),
        AdaptationTrainConfig(
            epochs=12,
            batch_size=jepa_batch_size,
            grad_accum_steps=jepa_grad_accum,
            lr=3e-4,
            encoder_lr=3e-5,
            weight_decay=1e-2,
        ),
        AdaptationTrainConfig(
            epochs=12,
            batch_size=jepa_batch_size,
            grad_accum_steps=jepa_grad_accum,
            lr=3e-4,
            encoder_lr=3e-5,
            weight_decay=5e-2,
        ),
    ]
    xr_l5_grid = [
        AdaptationTrainConfig(
            epochs=20, batch_size=64, grad_accum_steps=1, lr=1e-4, weight_decay=1e-2
        ),
        AdaptationTrainConfig(
            epochs=20, batch_size=64, grad_accum_steps=1, lr=3e-4, weight_decay=1e-2
        ),
        AdaptationTrainConfig(
            epochs=20, batch_size=64, grad_accum_steps=1, lr=3e-4, weight_decay=5e-2
        ),
    ]

    for cohort_name, bundle, k_pool in [
        ("Chapman-Shaoxing", chap_bundle, 3),
        ("Ningbo", ningbo_bundle, 1),
    ]:
        # Entry guard confirms locked G12EC can never pass here
        _ = LabelBudgetLedger(target_site=cohort_name, budget_n=0)
        draws = generate_paired_target_draws(
            bundle.record_ids,
            budgets=("pool",),
            k_by_budget={"pool": k_pool},
            pool_fraction=0.5,
            seed=42,
        )

        # Precompute frozen source embeddings once for fast L3 Linear reference
        jepa_gpu = jepa_ft_cpu.to(device)
        _, jepa_emb = predict_logits_and_embeddings(
            jepa_gpu,
            bundle.signals_f16,
            batch_size=64,
            device=device,
            use_amp=True,
            extract_embeddings=True,
        )
        assert jepa_emb is not None
        jepa_ft_cpu.to("cpu")
        torch.cuda.empty_cache()

        eval_logits_map: dict[tuple[str, int], np.ndarray] = {}
        eval_ids_by_rep: dict[int, tuple[str, ...]] = {}

        for draw in draws:
            rep = draw.replicate
            run_seed = 4200 + rep * 17
            eval_b = subset_bundle_by_record_ids(bundle, draw.eval_ids)
            eval_ids_by_rep[rep] = draw.eval_ids
            pool_n = len(draw.adapt_ids)

            # 1. L3 Linear reference (pool)
            l3_led = LabelBudgetLedger(target_site=cohort_name, budget_n=pool_n)
            l3_out = adapt_linear_head_on_features(
                jepa_ft_cpu.head,
                jepa_emb,
                bundle,
                draw,
                l3_led,
                AdaptationTrainConfig(
                    epochs=15,
                    batch_size=64,
                    grad_accum_steps=1,
                    lr=3e-3,
                    weight_decay=1e-4,
                    seed=run_seed,
                ),
                device=device,
            )
            eval_logits_map[("ecg_jepa_L3_linear", rep)] = l3_out.eval_logits
            rows.append(
                _eval_macro_row(
                    cohort=cohort_name,
                    model_family="ecg_jepa",
                    source_seed=42,
                    method="ecg_jepa_L3_linear",
                    budget="pool",
                    replicate=rep,
                    bundle=eval_b,
                    logits=l3_out.eval_logits,
                    n_labels_spent=l3_out.n_labels_spent,
                    n_trainable_params=l3_out.n_trainable_params,
                )
            )

            # 2. L4 Arm S fixed (8 ep)
            l4_fix_led = LabelBudgetLedger(target_site=cohort_name, budget_n=pool_n)
            l4_fix_out = adapt_ecg_jepa_lora(
                jepa_ft_cpu,
                bundle,
                draw,
                l4_fix_led,
                AdaptationTrainConfig(
                    epochs=8,
                    batch_size=jepa_batch_size,
                    grad_accum_steps=jepa_grad_accum,
                    lr=3e-4,
                    weight_decay=1e-2,
                    seed=run_seed,
                ),
                arm="S",
                device=device,
            )
            eval_logits_map[("ecg_jepa_L4_arm_S_fixed", rep)] = l4_fix_out.eval_logits
            rows.append(
                _eval_macro_row(
                    cohort=cohort_name,
                    model_family="ecg_jepa",
                    source_seed=42,
                    method="ecg_jepa_L4_arm_S_fixed",
                    budget="pool",
                    replicate=rep,
                    bundle=eval_b,
                    logits=l4_fix_out.eval_logits,
                    n_labels_spent=l4_fix_out.n_labels_spent,
                    n_trainable_params=l4_fix_out.n_trainable_params,
                    extra={"merge_max_abs_diff": l4_fix_out.merge_max_abs_diff},
                )
            )
            torch.cuda.empty_cache()

            # 3. L4 Arm S with internal 85/15 ES + BCTS (exact same budget N=pool)
            l4_fair_led = LabelBudgetLedger(target_site=cohort_name, budget_n=pool_n)
            l4_fair = adapt_ecg_jepa_lora_with_internal_bcts(
                jepa_ft_cpu,
                bundle,
                draw,
                l4_fair_led,
                AdaptationTrainConfig(
                    epochs=10,
                    batch_size=jepa_batch_size,
                    grad_accum_steps=jepa_grad_accum,
                    lr=3e-4,
                    weight_decay=1e-2,
                    seed=run_seed,
                ),
                arm="S",
                device=device,
            )
            assert l4_fair.n_labels_spent == pool_n
            for tag, lg in [
                ("ecg_jepa_L4_arm_S_es", l4_fair.eval_logits_raw),
                ("ecg_jepa_L4_arm_S_es_bcts", l4_fair.eval_logits_bcts),
            ]:
                eval_logits_map[(tag, rep)] = lg
                rows.append(
                    _eval_macro_row(
                        cohort=cohort_name,
                        model_family="ecg_jepa",
                        source_seed=42,
                        method=tag,
                        budget="pool",
                        replicate=rep,
                        bundle=eval_b,
                        logits=lg,
                        n_labels_spent=l4_fair.n_labels_spent,
                        n_trainable_params=l4_fair.n_trainable_params,
                        extra={
                            "best_epoch": l4_fair.best_epoch,
                            "best_lr": l4_fair.best_lr,
                            "best_wd": l4_fair.best_weight_decay,
                            "bcts_temp": round(l4_fair.bcts_temperature, 4),
                            "merge_max_abs_diff": l4_fair.merge_max_abs_diff,
                        },
                    )
                )
            torch.cuda.empty_cache()

            # 4. L5 ECG-JEPA fixed (8 ep reference)
            l5_fix_led = LabelBudgetLedger(target_site=cohort_name, budget_n=pool_n)
            l5_fix_out = adapt_full_finetune(
                jepa_ft_cpu,
                bundle,
                draw,
                l5_fix_led,
                AdaptationTrainConfig(
                    epochs=8,
                    batch_size=jepa_batch_size,
                    grad_accum_steps=jepa_grad_accum,
                    lr=3e-4,
                    encoder_lr=3e-5,
                    weight_decay=1e-2,
                    seed=run_seed,
                ),
                device=device,
            )
            eval_logits_map[("ecg_jepa_L5_fixed_8ep", rep)] = l5_fix_out.eval_logits
            rows.append(
                _eval_macro_row(
                    cohort=cohort_name,
                    model_family="ecg_jepa",
                    source_seed=42,
                    method="ecg_jepa_L5_fixed_8ep",
                    budget="pool",
                    replicate=rep,
                    bundle=eval_b,
                    logits=l5_fix_out.eval_logits,
                    n_labels_spent=l5_fix_out.n_labels_spent,
                    n_trainable_params=l5_fix_out.n_trainable_params,
                )
            )
            torch.cuda.empty_cache()

            # 5. L5 ECG-JEPA FAIR: internal 85/15 ES + 3-config LR/WD grid + BCTS
            cands_jepa = [
                AdaptationTrainConfig(
                    epochs=c.epochs,
                    batch_size=c.batch_size,
                    grad_accum_steps=c.grad_accum_steps,
                    lr=c.lr,
                    encoder_lr=c.encoder_lr,
                    weight_decay=c.weight_decay,
                    seed=run_seed,
                )
                for c in jepa_l5_grid
            ]
            l5_fair_led = LabelBudgetLedger(target_site=cohort_name, budget_n=pool_n)
            l5_fair = adapt_full_finetune_with_internal_val(
                jepa_ft_cpu,
                bundle,
                draw,
                l5_fair_led,
                cands_jepa,
                device=device,
            )
            assert l5_fair.n_labels_spent == pool_n
            for tag, lg in [
                ("ecg_jepa_L5_fair_es", l5_fair.eval_logits_raw),
                ("ecg_jepa_L5_fair_es_bcts", l5_fair.eval_logits_bcts),
            ]:
                eval_logits_map[(tag, rep)] = lg
                rows.append(
                    _eval_macro_row(
                        cohort=cohort_name,
                        model_family="ecg_jepa",
                        source_seed=42,
                        method=tag,
                        budget="pool",
                        replicate=rep,
                        bundle=eval_b,
                        logits=lg,
                        n_labels_spent=l5_fair.n_labels_spent,
                        n_trainable_params=l5_fair.n_trainable_params,
                        extra={
                            "best_epoch": l5_fair.best_epoch,
                            "best_lr": l5_fair.best_lr,
                            "best_encoder_lr": l5_fair.best_encoder_lr,
                            "best_wd": l5_fair.best_weight_decay,
                            "bcts_temp": round(l5_fair.bcts_temperature, 4),
                        },
                    )
                )
            torch.cuda.empty_cache()

            # 6. L5 XResNet1D101 FAIR: internal 85/15 ES + 3-config LR/WD grid + BCTS
            cands_xr = [
                AdaptationTrainConfig(
                    epochs=c.epochs,
                    batch_size=c.batch_size,
                    grad_accum_steps=c.grad_accum_steps,
                    lr=c.lr,
                    weight_decay=c.weight_decay,
                    seed=run_seed,
                )
                for c in xr_l5_grid
            ]
            xr_fair_led = LabelBudgetLedger(target_site=cohort_name, budget_n=pool_n)
            xr_fair = adapt_full_finetune_with_internal_val(
                xresnet_cpu,
                bundle,
                draw,
                xr_fair_led,
                cands_xr,
                device=device,
            )
            assert xr_fair.n_labels_spent == pool_n
            for tag, lg in [
                ("xresnet_L5_fair_es", xr_fair.eval_logits_raw),
                ("xresnet_L5_fair_es_bcts", xr_fair.eval_logits_bcts),
            ]:
                eval_logits_map[(tag, rep)] = lg
                rows.append(
                    _eval_macro_row(
                        cohort=cohort_name,
                        model_family="xresnet1d101",
                        source_seed=42,
                        method=tag,
                        budget="pool",
                        replicate=rep,
                        bundle=eval_b,
                        logits=lg,
                        n_labels_spent=xr_fair.n_labels_spent,
                        n_trainable_params=xr_fair.n_trainable_params,
                        extra={
                            "best_epoch": xr_fair.best_epoch,
                            "best_lr": xr_fair.best_lr,
                            "best_wd": xr_fair.best_weight_decay,
                            "bcts_temp": round(xr_fair.bcts_temperature, 4),
                        },
                    )
                )
            torch.cuda.empty_cache()
            print(
                f"[Exp 5A] {cohort_name} rep={rep} done "
                f"(L5 fair best ep={l5_fair.best_epoch} enc_lr={l5_fair.best_encoder_lr} "
                f"T={l5_fair.bcts_temperature:.2f}).",
                flush=True,
            )
            _save_table(pd.DataFrame(rows), out_tables, "phase5a_fair_l5_replicates")

        # Paired bootstrap comparisons across shared replicates
        pairs = [
            (
                "L5_fair_es_bcts_vs_L5_fixed_auroc",
                "ecg_jepa_L5_fixed_8ep",
                "ecg_jepa_L5_fair_es_bcts",
                "macro_auroc",
            ),
            (
                "L5_fair_es_bcts_vs_L5_fixed_citl",
                "ecg_jepa_L5_fixed_8ep",
                "ecg_jepa_L5_fair_es_bcts",
                "macro_abs_cal_intercept_citl",
            ),
            (
                "L4_fixed_vs_L5_fair_es_bcts_auroc",
                "ecg_jepa_L5_fair_es_bcts",
                "ecg_jepa_L4_arm_S_fixed",
                "macro_auroc",
            ),
            (
                "L4_es_bcts_vs_L5_fair_es_bcts_auroc",
                "ecg_jepa_L5_fair_es_bcts",
                "ecg_jepa_L4_arm_S_es_bcts",
                "macro_auroc",
            ),
            (
                "L4_es_bcts_vs_L5_fair_es_bcts_citl",
                "ecg_jepa_L5_fair_es_bcts",
                "ecg_jepa_L4_arm_S_es_bcts",
                "macro_abs_cal_intercept_citl",
            ),
            (
                "L3_linear_vs_L5_fair_es_bcts_auroc",
                "ecg_jepa_L5_fair_es_bcts",
                "ecg_jepa_L3_linear",
                "macro_auroc",
            ),
        ]
        cohort_boot: list[dict[str, object]] = []
        for cname, ma, mb, metric in pairs:
            rep_evals = [
                (eval_ids_by_rep[r], eval_logits_map[(ma, r)], eval_logits_map[(mb, r)])
                for r in sorted(eval_ids_by_rep)
            ]
            res = paired_bootstrap_across_replicates(
                bundle.record_ids,
                bundle.labels,
                bundle.masks > 0.5,
                rep_evals,
                metric=metric,
                full_groups=bundle.patient_ids,
                n_boot=1000,
                seed=42,
            )
            cohort_boot.append(
                {
                    "eval_cohort": cohort_name,
                    "comparison": cname,
                    "method_a": ma,
                    "method_b": mb,
                    "n_replicates": len(rep_evals),
                    **asdict(res),
                }
            )
        cb_df = pd.DataFrame(cohort_boot)
        cb_df["p_holm"] = holm_bonferroni_adjust(cb_df["p_value"].tolist())
        boot_rows.extend(cb_df.to_dict("records"))
        gc.collect()

    rep_df = pd.DataFrame(rows)
    _save_table(rep_df, out_tables, "phase5a_fair_l5_replicates")
    sum_df = (
        rep_df.groupby(["eval_cohort", "method", "budget"], as_index=False)
        .agg(
            n_replicates=("replicate", "count"),
            n_trainable_params=("n_trainable_params", "first"),
            macro_auroc_mean=("macro_auroc", "mean"),
            macro_auroc_sd=("macro_auroc", "std"),
            macro_auprc_mean=("macro_auprc", "mean"),
            macro_brier_mean=("macro_brier", "mean"),
            macro_ece_mean=("macro_ece", "mean"),
            macro_abs_citl_mean=("macro_abs_citl", "mean"),
            macro_abs_slope_err_mean=("macro_abs_slope_err", "mean"),
        )
        .round(4)
    )
    _save_table(sum_df, out_tables, "phase5a_fair_l5_summary")
    _save_table(pd.DataFrame(boot_rows), out_tables, "phase5a_fair_l5_bootstrap")
    print(sum_df.to_string(index=False), flush=True)
    print(f"[Exp 5A] Finished in {time.perf_counter() - t0:.1f}s.", flush=True)
    return sum_df


def run_experiment_5b_multiseed_and_3rd_arch(
    ptb_train: CohortTensorBundle,
    ptb_val: CohortTensorBundle,
    ptb_test: CohortTensorBundle,
    chap_bundle: CohortTensorBundle,
    ningbo_bundle: CohortTensorBundle,
    ckpt_dir: Path,
    jepa_ssl_path: Path,
    out_tables: Path,
    *,
    device: torch.device,
    seeds: tuple[int, ...] = (42, 137, 2026),
    jepa_batch_size: int = 32,
    jepa_grad_accum: int = 1,
) -> pd.DataFrame:
    """Multi-seed PTB-XL training (3 seeds) across 3 architectures (incl. InceptionTime1D)."""
    print(
        f"\n[Exp 5B] Multi-seed PTB-XL source training (seeds={seeds}) across "
        "3 architectures: InceptionTime1D (MIT, SSL-unseen), XResNet1D101 (SSL-unseen), "
        "and ECG-JEPA FT...",
        flush=True,
    )
    t0 = time.perf_counter()
    ptb_priors = np.sum(ptb_train.labels * ptb_train.masks, axis=0) / np.maximum(
        np.sum(ptb_train.masks, axis=0), 1.0
    )
    chap_draws = {
        d.budget: d
        for d in generate_paired_target_draws(
            chap_bundle.record_ids,
            budgets=(256, 1024, "pool"),
            k_by_budget={256: 1, 1024: 1, "pool": 1},
            pool_fraction=0.5,
            seed=42,
        )
    }
    ningbo_draws = {
        d.budget: d
        for d in generate_paired_target_draws(
            ningbo_bundle.record_ids,
            budgets=(256, "pool"),
            k_by_budget={256: 1, "pool": 1},
            pool_fraction=0.5,
            seed=42,
        )
    }

    ckpt_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []

    def _evaluate_source_model(
        family: str,
        seed_val: int,
        model_cpu: torch.nn.Module,
        *,
        is_cnn: bool,
        is_jepa: bool,
    ) -> None:
        model_gpu = model_cpu.to(device).eval()

        # 1. PTB-XL internal test (fold 10)
        ptb_lg, _ = predict_logits_and_embeddings(
            model_gpu, ptb_test.signals_f16, batch_size=64, device=device, use_amp=True
        )
        run_rows.append(
            _eval_macro_row(
                cohort="PTB-XL (test)",
                model_family=family,
                source_seed=seed_val,
                method=f"{family}_L0",
                budget=0,
                replicate=0,
                bundle=ptb_test,
                logits=ptb_lg,
                n_labels_spent=0,
            )
        )

        # 2. Chapman-Shaoxing (L0, L1, L2@256, L3@256/1024/pool, L4@256/1024/pool)
        chap_lg_all, chap_emb_all = predict_logits_and_embeddings(
            model_gpu,
            chap_bundle.signals_f16,
            batch_size=64,
            device=device,
            use_amp=True,
            extract_embeddings=True,
        )
        assert chap_emb_all is not None
        model_cpu.to("cpu")
        torch.cuda.empty_cache()

        idx_map_c = {r: i for i, r in enumerate(chap_bundle.record_ids)}
        d_pool_c = chap_draws["pool"]
        pool_idx_c = np.asarray(
            [idx_map_c[r] for r in d_pool_c.adapt_ids], dtype=np.int64
        )
        eval_idx_c = np.asarray(
            [idx_map_c[r] for r in d_pool_c.eval_ids], dtype=np.int64
        )
        eval_b_c = subset_bundle_by_record_ids(chap_bundle, d_pool_c.eval_ids)

        run_rows.append(
            _eval_macro_row(
                cohort="Chapman-Shaoxing",
                model_family=family,
                source_seed=seed_val,
                method=f"{family}_L0",
                budget=0,
                replicate=0,
                bundle=eval_b_c,
                logits=chap_lg_all[eval_idx_c],
                n_labels_spent=0,
            )
        )
        em_c = saerens_em_prior_shift(
            chap_lg_all[pool_idx_c], ptb_priors, is_logits=True
        )
        run_rows.append(
            _eval_macro_row(
                cohort="Chapman-Shaoxing",
                model_family=family,
                source_seed=seed_val,
                method=f"{family}_L1_em",
                budget=0,
                replicate=0,
                bundle=eval_b_c,
                logits=apply_saerens_prior_shift(chap_lg_all[eval_idx_c], em_c),
                n_labels_spent=0,
            )
        )
        if is_cnn:
            pool_b_c = subset_bundle_by_record_ids(chap_bundle, d_pool_c.adapt_ids)
            adabn_m = apply_adabn(
                model_cpu,
                pool_b_c.signals_f16,
                batch_size=128,
                device=device,
                use_amp=True,
            )
            adabn_eval, _ = predict_logits_and_embeddings(
                adabn_m,
                eval_b_c.signals_f16,
                batch_size=64,
                device=device,
                use_amp=True,
            )
            del adabn_m
            torch.cuda.empty_cache()
            run_rows.append(
                _eval_macro_row(
                    cohort="Chapman-Shaoxing",
                    model_family=family,
                    source_seed=seed_val,
                    method=f"{family}_L1_adabn",
                    budget=0,
                    replicate=0,
                    bundle=eval_b_c,
                    logits=adabn_eval,
                    n_labels_spent=0,
                )
            )

        for b_key, b_ep_l3, b_ep_l4 in [(256, 25, 15), (1024, 25, 12), ("pool", 15, 8)]:
            dr = chap_draws[b_key]
            b_lim = len(dr.adapt_ids)
            if b_key == 256:
                led_b = LabelBudgetLedger(
                    target_site="Chapman-Shaoxing", budget_n=b_lim
                )
                out_b, _ = run_l2_bcts_adaptation(chap_bundle, chap_lg_all, dr, led_b)
                run_rows.append(
                    _eval_macro_row(
                        cohort="Chapman-Shaoxing",
                        model_family=family,
                        source_seed=seed_val,
                        method=f"{family}_L2_bcts",
                        budget=b_key,
                        replicate=0,
                        bundle=eval_b_c,
                        logits=out_b.eval_logits,
                        n_labels_spent=out_b.n_labels_spent,
                        n_trainable_params=out_b.n_trainable_params,
                    )
                )
            led_l3 = LabelBudgetLedger(target_site="Chapman-Shaoxing", budget_n=b_lim)
            out_l3 = adapt_linear_head_on_features(
                model_cpu.head,
                chap_emb_all,
                chap_bundle,
                dr,
                led_l3,
                AdaptationTrainConfig(
                    epochs=b_ep_l3,
                    batch_size=64,
                    grad_accum_steps=1,
                    lr=3e-3,
                    weight_decay=1e-4,
                    seed=seed_val + 100,
                ),
                device=device,
            )
            run_rows.append(
                _eval_macro_row(
                    cohort="Chapman-Shaoxing",
                    model_family=family,
                    source_seed=seed_val,
                    method=f"{family}_L3_linear",
                    budget=b_key,
                    replicate=0,
                    bundle=eval_b_c,
                    logits=out_l3.eval_logits,
                    n_labels_spent=out_l3.n_labels_spent,
                    n_trainable_params=out_l3.n_trainable_params,
                )
            )
            if is_jepa:
                led_l4 = LabelBudgetLedger(
                    target_site="Chapman-Shaoxing", budget_n=b_lim
                )
                out_l4 = adapt_ecg_jepa_lora(
                    model_cpu,
                    chap_bundle,
                    dr,
                    led_l4,
                    AdaptationTrainConfig(
                        epochs=b_ep_l4,
                        batch_size=jepa_batch_size,
                        grad_accum_steps=jepa_grad_accum,
                        lr=3e-4,
                        weight_decay=1e-2,
                        seed=seed_val + 200,
                    ),
                    arm="S",
                    device=device,
                )
                run_rows.append(
                    _eval_macro_row(
                        cohort="Chapman-Shaoxing",
                        model_family=family,
                        source_seed=seed_val,
                        method=f"{family}_L4_arm_S",
                        budget=b_key,
                        replicate=0,
                        bundle=eval_b_c,
                        logits=out_l4.eval_logits,
                        n_labels_spent=out_l4.n_labels_spent,
                        n_trainable_params=out_l4.n_trainable_params,
                    )
                )
                torch.cuda.empty_cache()

        # 3. Ningbo diagnostic (L0, L2@256, L3@pool, L4@pool + af_or_afl)
        model_gpu = model_cpu.to(device).eval()
        ning_lg_all, ning_emb_all = predict_logits_and_embeddings(
            model_gpu,
            ningbo_bundle.signals_f16,
            batch_size=64,
            device=device,
            use_amp=True,
            extract_embeddings=True,
        )
        assert ning_emb_all is not None
        model_cpu.to("cpu")
        torch.cuda.empty_cache()

        idx_map_n = {r: i for i, r in enumerate(ningbo_bundle.record_ids)}
        d_pool_n = ningbo_draws["pool"]
        eval_idx_n = np.asarray(
            [idx_map_n[r] for r in d_pool_n.eval_ids], dtype=np.int64
        )
        eval_b_n = subset_bundle_by_record_ids(ningbo_bundle, d_pool_n.eval_ids)
        run_rows.append(
            _eval_macro_row(
                cohort="Ningbo",
                model_family=family,
                source_seed=seed_val,
                method=f"{family}_L0",
                budget=0,
                replicate=0,
                bundle=eval_b_n,
                logits=ning_lg_all[eval_idx_n],
                n_labels_spent=0,
            )
        )
        d256_n = ningbo_draws[256]
        led_nb = LabelBudgetLedger(target_site="Ningbo", budget_n=256)
        out_nb, _ = run_l2_bcts_adaptation(ningbo_bundle, ning_lg_all, d256_n, led_nb)
        run_rows.append(
            _eval_macro_row(
                cohort="Ningbo",
                model_family=family,
                source_seed=seed_val,
                method=f"{family}_L2_bcts",
                budget=256,
                replicate=0,
                bundle=eval_b_n,
                logits=out_nb.eval_logits,
                n_labels_spent=out_nb.n_labels_spent,
                n_trainable_params=out_nb.n_trainable_params,
            )
        )
        led_nl3 = LabelBudgetLedger(
            target_site="Ningbo", budget_n=len(d_pool_n.adapt_ids)
        )
        out_nl3 = adapt_linear_head_on_features(
            model_cpu.head,
            ning_emb_all,
            ningbo_bundle,
            d_pool_n,
            led_nl3,
            AdaptationTrainConfig(
                epochs=15,
                batch_size=64,
                grad_accum_steps=1,
                lr=3e-3,
                weight_decay=1e-4,
                seed=seed_val + 300,
            ),
            device=device,
        )
        run_rows.append(
            _eval_macro_row(
                cohort="Ningbo",
                model_family=family,
                source_seed=seed_val,
                method=f"{family}_L3_linear",
                budget="pool",
                replicate=0,
                bundle=eval_b_n,
                logits=out_nl3.eval_logits,
                n_labels_spent=out_nl3.n_labels_spent,
                n_trainable_params=out_nl3.n_trainable_params,
            )
        )
        if is_jepa:
            led_nl4 = LabelBudgetLedger(
                target_site="Ningbo", budget_n=len(d_pool_n.adapt_ids)
            )
            out_nl4 = adapt_ecg_jepa_lora(
                model_cpu,
                ningbo_bundle,
                d_pool_n,
                led_nl4,
                AdaptationTrainConfig(
                    epochs=8,
                    batch_size=jepa_batch_size,
                    grad_accum_steps=jepa_grad_accum,
                    lr=3e-4,
                    weight_decay=1e-2,
                    seed=seed_val + 400,
                ),
                arm="S",
                device=device,
            )
            run_rows.append(
                _eval_macro_row(
                    cohort="Ningbo",
                    model_family=family,
                    source_seed=seed_val,
                    method=f"{family}_L4_arm_S",
                    budget="pool",
                    replicate=0,
                    bundle=eval_b_n,
                    logits=out_nl4.eval_logits,
                    n_labels_spent=out_nl4.n_labels_spent,
                    n_trainable_params=out_nl4.n_trainable_params,
                )
            )
            torch.cuda.empty_cache()

        _save_table(pd.DataFrame(run_rows), out_tables, "phase5b_multiseed_runs")

    # Train / load all 3 families x 3 seeds
    for seed_val in seeds:
        # 1. InceptionTime1D (3rd clean-room architecture, 100% MIT, 100% SSL-unseen)
        inc_ckpt = ckpt_dir / f"inceptiontime1d_ptbxl_seed{seed_val}.safetensors"
        inc_model = InceptionTime1D(
            in_channels=8, num_classes=len(PRIMARY_CLASSES), dropout=0.1
        )
        if inc_ckpt.is_file():
            inc_model.load_state_dict(load_file(str(inc_ckpt)), strict=True)
            best_ep, best_val = -1, float("nan")
        else:
            res_inc = train_source_classifier(
                inc_model,
                ptb_train,
                ptb_val,
                SourceTrainConfig(
                    epochs=25,
                    batch_size=64,
                    grad_accum_steps=1,
                    lr=1e-3,
                    weight_decay=1e-2,
                    seed=seed_val,
                ),
                device=device,
            )
            save_checkpoint_safetensors(inc_model, inc_ckpt)
            best_ep = int(res_inc["best_epoch"])
            best_val = float(res_inc["best_val_auroc"])
        ckpt_rows.append(
            {
                "model_family": "inceptiontime1d",
                "source_seed": seed_val,
                "best_epoch": best_ep,
                "ptbxl_val_auroc": round(best_val, 4)
                if np.isfinite(best_val)
                else np.nan,
                "n_params": sum(p.numel() for p in inc_model.parameters()),
                "sha256": compute_file_sha256(inc_ckpt),
            }
        )
        print(
            f"[Exp 5B] InceptionTime1D seed={seed_val} ready (val={best_val:.4f}).",
            flush=True,
        )
        _evaluate_source_model(
            "inceptiontime1d", seed_val, inc_model.cpu(), is_cnn=True, is_jepa=False
        )
        del inc_model
        torch.cuda.empty_cache()

        # 2. XResNet1D101 (reuse verified seed=42; train seeds 137, 2026)
        xr_ckpt = (
            ckpt_dir / "xresnet1d101_ptbxl.safetensors"
            if seed_val == 42
            else ckpt_dir / f"xresnet1d101_ptbxl_seed{seed_val}.safetensors"
        )
        xr_model = XResNet1D101(
            in_channels=8, num_classes=len(PRIMARY_CLASSES), dropout=0.1
        )
        if xr_ckpt.is_file():
            xr_model.load_state_dict(load_file(str(xr_ckpt)), strict=True)
            best_ep, best_val = (9, 0.9874) if seed_val == 42 else (-1, float("nan"))
        else:
            res_xr = train_source_classifier(
                xr_model,
                ptb_train,
                ptb_val,
                SourceTrainConfig(
                    epochs=25,
                    batch_size=64,
                    grad_accum_steps=1,
                    lr=1e-3,
                    weight_decay=1e-2,
                    seed=seed_val,
                ),
                device=device,
            )
            save_checkpoint_safetensors(xr_model, xr_ckpt)
            best_ep = int(res_xr["best_epoch"])
            best_val = float(res_xr["best_val_auroc"])
        ckpt_rows.append(
            {
                "model_family": "xresnet1d101",
                "source_seed": seed_val,
                "best_epoch": best_ep,
                "ptbxl_val_auroc": round(best_val, 4)
                if np.isfinite(best_val)
                else np.nan,
                "n_params": sum(p.numel() for p in xr_model.parameters()),
                "sha256": compute_file_sha256(xr_ckpt),
            }
        )
        print(
            f"[Exp 5B] XResNet1D101 seed={seed_val} ready (val={best_val:.4f}).",
            flush=True,
        )
        _evaluate_source_model(
            "xresnet1d101", seed_val, xr_model.cpu(), is_cnn=True, is_jepa=False
        )
        del xr_model
        torch.cuda.empty_cache()

        # 3. ECG-JEPA FT (reuse verified seed=42; train seeds 137, 2026)
        ft_ckpt = (
            ckpt_dir / "ecg_jepa_ft_ptbxl.safetensors"
            if seed_val == 42
            else ckpt_dir / f"ecg_jepa_ft_ptbxl_seed{seed_val}.safetensors"
        )
        if ft_ckpt.is_file():
            ft_model = ECGJEPAForClassification(
                ECGJEPAEncoder(), num_classes=len(PRIMARY_CLASSES)
            )
            ft_model.load_state_dict(load_file(str(ft_ckpt)), strict=True)
            best_ep, best_val = (3, 0.9872) if seed_val == 42 else (-1, float("nan"))
        else:
            enc = load_ecg_jepa_encoder(
                jepa_ssl_path,
                map_location="cpu",
                expected_sha256=ECG_JEPA_MULTIBLOCK_SHA256,
            )
            ft_model = ECGJEPAForClassification(enc, num_classes=len(PRIMARY_CLASSES))
            res_ft = train_source_classifier(
                ft_model,
                ptb_train,
                ptb_val,
                SourceTrainConfig(
                    epochs=10,
                    batch_size=jepa_batch_size,
                    grad_accum_steps=jepa_grad_accum,
                    lr=3e-4,
                    encoder_lr=3e-5,
                    weight_decay=1e-2,
                    seed=seed_val,
                ),
                device=device,
            )
            save_checkpoint_safetensors(ft_model, ft_ckpt)
            best_ep = int(res_ft["best_epoch"])
            best_val = float(res_ft["best_val_auroc"])
        ckpt_rows.append(
            {
                "model_family": "ecg_jepa",
                "source_seed": seed_val,
                "best_epoch": best_ep,
                "ptbxl_val_auroc": round(best_val, 4)
                if np.isfinite(best_val)
                else np.nan,
                "n_params": sum(p.numel() for p in ft_model.parameters()),
                "sha256": compute_file_sha256(ft_ckpt),
            }
        )
        print(
            f"[Exp 5B] ECG-JEPA FT seed={seed_val} ready (val={best_val:.4f}).",
            flush=True,
        )
        _evaluate_source_model(
            "ecg_jepa", seed_val, ft_model.cpu(), is_cnn=False, is_jepa=True
        )
        del ft_model
        torch.cuda.empty_cache()
        gc.collect()

    runs_df = pd.DataFrame(run_rows)
    _save_table(pd.DataFrame(ckpt_rows), out_tables, "phase5b_multiseed_checkpoints")
    _save_table(runs_df, out_tables, "phase5b_multiseed_runs")

    agg_cols = {
        "n_seeds": ("source_seed", "nunique"),
        "macro_auroc_mean": ("macro_auroc", "mean"),
        "macro_auroc_sd": ("macro_auroc", "std"),
        "macro_auprc_mean": ("macro_auprc", "mean"),
        "macro_brier_mean": ("macro_brier", "mean"),
        "macro_ece_mean": ("macro_ece", "mean"),
        "macro_abs_citl_mean": ("macro_abs_citl", "mean"),
        "macro_abs_citl_sd": ("macro_abs_citl", "std"),
        "macro_abs_slope_err_mean": ("macro_abs_slope_err", "mean"),
    }
    if "ningbo_af_or_afl_auroc" in runs_df.columns:
        agg_cols["ningbo_af_or_afl_auroc_mean"] = ("ningbo_af_or_afl_auroc", "mean")
    sum_df = (
        runs_df.groupby(
            ["eval_cohort", "model_family", "method", "budget"], as_index=False
        )
        .agg(**agg_cols)
        .round(4)
    )
    _save_table(sum_df, out_tables, "phase5b_multiseed_summary")
    print(sum_df.to_string(index=False), flush=True)
    print(f"[Exp 5B] Finished in {time.perf_counter() - t0:.1f}s.", flush=True)
    return sum_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage-root", type=Path, default=Path("/content/ecg_shift_stage")
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("/content/ecg_shift_phase5")
    )
    parser.add_argument("--n-codec-per-dataset", type=int, default=1000)
    parser.add_argument("--jepa-batch-size", type=int, default=32)
    parser.add_argument("--jepa-grad-accum", type=int, default=1)
    parser.add_argument("--skip-5c", action="store_true")
    parser.add_argument("--skip-5a", action="store_true")
    parser.add_argument("--skip-5b", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Phase 5] Device: {device} ({gpu_name})", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_tables = args.out_dir / "tables"
    out_preds = args.out_dir / "predictions"
    ckpt_dir = args.stage_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifests_dir, shards_dir = ensure_stage_and_shards(args.stage_root)
    jepa_ssl_path = ensure_ecg_jepa_checkpoint(args.stage_root)

    if not args.skip_5c:
        run_experiment_5c_track_b_codecs(
            args.stage_root,
            manifests_dir,
            out_tables,
            out_preds,
            n_per_dataset=args.n_codec_per_dataset,
        )

    if args.skip_5a and args.skip_5b:
        print(
            f"\n[Phase 5] Exp 5C ONLY completed in {time.perf_counter() - t_all:.1f}s!",
            flush=True,
        )
        return

    print("[Phase 5] Loading 250 Hz 8-lead cohorts into RAM...", flush=True)
    ptb_train = load_cohort_shards_in_memory(
        shards_dir / "ptbxl",
        manifests_dir / "ptbxl_shard_index.parquet",
        manifests_dir / "ptbxl_manifest.parquet",
        split="train",
    )
    ptb_val = load_cohort_shards_in_memory(
        shards_dir / "ptbxl",
        manifests_dir / "ptbxl_shard_index.parquet",
        manifests_dir / "ptbxl_manifest.parquet",
        split="val",
    )
    ptb_test = load_cohort_shards_in_memory(
        shards_dir / "ptbxl",
        manifests_dir / "ptbxl_shard_index.parquet",
        manifests_dir / "ptbxl_manifest.parquet",
        split="test",
    )
    chap_bundle = load_cohort_shards_in_memory(
        shards_dir / "chapman_shaoxing",
        manifests_dir / "chapman_shaoxing_shard_index.parquet",
        manifests_dir / "chapman_shaoxing_manifest.parquet",
    )
    ningbo_bundle = load_cohort_shards_in_memory(
        shards_dir / "ningbo",
        manifests_dir / "ningbo_shard_index.parquet",
        manifests_dir / "ningbo_manifest.parquet",
    )

    if not args.skip_5a:
        xr_path = ckpt_dir / "xresnet1d101_ptbxl.safetensors"
        ft_path = ckpt_dir / "ecg_jepa_ft_ptbxl.safetensors"
        if not xr_path.is_file() or not ft_path.is_file():
            raise FileNotFoundError(
                f"Expected seed=42 checkpoints in {ckpt_dir} before running Exp 5A"
            )
        xresnet_cpu = XResNet1D101(
            in_channels=8, num_classes=len(PRIMARY_CLASSES), dropout=0.1
        )
        xresnet_cpu.load_state_dict(load_file(str(xr_path)), strict=True)
        xresnet_cpu.eval()
        jepa_ft_cpu = ECGJEPAForClassification(
            ECGJEPAEncoder(), num_classes=len(PRIMARY_CLASSES)
        )
        jepa_ft_cpu.load_state_dict(load_file(str(ft_path)), strict=True)
        jepa_ft_cpu.eval()
        run_experiment_5a_fair_l5_ablation(
            chap_bundle,
            ningbo_bundle,
            xresnet_cpu,
            jepa_ft_cpu,
            out_tables,
            out_preds,
            device=device,
            jepa_batch_size=args.jepa_batch_size,
            jepa_grad_accum=args.jepa_grad_accum,
        )
        del xresnet_cpu, jepa_ft_cpu
        gc.collect()

    if not args.skip_5b:
        run_experiment_5b_multiseed_and_3rd_arch(
            ptb_train,
            ptb_val,
            ptb_test,
            chap_bundle,
            ningbo_bundle,
            ckpt_dir,
            jepa_ssl_path,
            out_tables,
            device=device,
            seeds=(42, 137, 2026),
            jepa_batch_size=args.jepa_batch_size,
            jepa_grad_accum=args.jepa_grad_accum,
        )

    print(
        f"\n[Phase 5] ALL EXPERIMENTS COMPLETED in {time.perf_counter() - t_all:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
