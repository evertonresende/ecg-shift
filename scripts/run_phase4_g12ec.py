#!/usr/bin/env python3
"""Phase 4 single-pass locked external evaluation on G12EC (strictly Gate 2 gated).

Refuses to touch any G12EC file, checkpoint, or GPU until ``verify_g12ec_unlock_gate``
confirms that PROTOCOL.md and configs/frozen_g12ec.yaml are FROZEN with zero TBD
fields and match their committed SHA-256 lockfile digests in
configs/frozen_g12ec_lock.json.

All source checkpoint SHA-256 digests, PTB-XL training priors, paired draw rules,
adaptation schedules, and inference parameters are read exclusively from the frozen
YAML config.
"""

from __future__ import annotations

import os

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
import concurrent.futures
import gc
import json
import math
import multiprocessing
import shutil
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ecg_shift.cohort import build_snomed_manifest_from_headers
from ecg_shift.constants import (
    DEFAULT_SAMPLING_RATE_HZ,
    INDEPENDENT_8_LEADS,
    PRIMARY_CLASSES,
)
from ecg_shift.data import pack_wfdb_records_to_shards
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
from ecg_shift.models import verify_checkpoint_sha256
from ecg_shift.protocol import Gate2VerificationResult, verify_g12ec_unlock_gate
from ecg_shift.training import (
    AdaptationTrainConfig,
    CohortTensorBundle,
    LabelBudgetLedger,
    apply_saerens_prior_shift,
    generate_paired_target_draws,
    load_cohort_shards_in_memory,
    run_l2_bcts_adaptation,
    saerens_em_prior_shift,
    subset_bundle_by_record_ids,
    summarize_ladder_replicates,
)

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)


def evaluate_h4_non_inferiority(ci_low: float, margin_auroc: float) -> bool:
    """Return True iff the 95% CI lower bound exceeds ``-margin_auroc``."""
    if not math.isfinite(ci_low) or not math.isfinite(margin_auroc):
        return False
    if margin_auroc <= 0.0:
        raise ValueError(f"margin_auroc must be > 0, got {margin_auroc}")
    return bool(ci_low > -margin_auroc)


def build_phase4_adapt_config(
    frozen_cfg: dict[str, Any],
    *,
    budget: int | str,
    rung: str,
    model_family: str,
    seed: int,
    jepa_batch_size: int = 16,
    jepa_grad_accum: int = 2,
) -> AdaptationTrainConfig:
    """Build deterministic AdaptationTrainConfig exclusively from frozen YAML."""
    if model_family not in ("xresnet", "ecg_jepa"):
        raise ValueError(
            f"Unsupported model_family: {model_family!r} (expected xresnet/ecg_jepa)"
        )
    if jepa_batch_size < 1 or jepa_grad_accum < 1:
        raise ValueError("jepa_batch_size and jepa_grad_accum must be >= 1")
    hp = frozen_cfg["frozen_adaptation_hyperparameters"]
    if hp.get("L1_inductive_unlabeled_pool") is not True:
        raise ValueError("Frozen config must enforce L1_inductive_unlabeled_pool=true")
    if hp.get("L5_full_ft_pool_only") is not True:
        raise ValueError("Frozen config must enforce L5_full_ft_pool_only=true")

    if rung == "L3":
        ep_key = f"L3_linear_epochs_{budget}"
        return AdaptationTrainConfig(
            epochs=int(hp[ep_key]),
            batch_size=64 if budget != "pool" else 256,
            grad_accum_steps=1,
            lr=float(hp["L3_linear_lr"]),
            weight_decay=float(hp["L3_linear_weight_decay"]),
            seed=seed,
        )
    if rung == "L4":
        raw_mods = hp["L4_lora_target_modules"]
        if not isinstance(raw_mods, list) or not all(
            isinstance(m, str) and m.strip() for m in raw_mods
        ):
            raise ValueError(
                "L4_lora_target_modules must be a non-empty list of strings"
            )
        ep_key = f"L4_lora_epochs_{budget}"
        return AdaptationTrainConfig(
            epochs=int(hp[ep_key]),
            batch_size=jepa_batch_size,
            grad_accum_steps=jepa_grad_accum,
            lr=float(hp["L4_lora_lr"]),
            weight_decay=float(hp["L4_lora_weight_decay"]),
            lora_r=int(hp["L4_lora_r"]),
            lora_alpha=int(hp["L4_lora_alpha"]),
            lora_dropout=float(hp["L4_lora_dropout"]),
            target_modules=tuple(raw_mods),
            seed=seed,
        )
    if rung == "L5":
        if budget != "pool":
            raise ValueError(f"L5 full fine-tuning is restricted to pool, got {budget}")
        if model_family == "ecg_jepa":
            return AdaptationTrainConfig(
                epochs=int(hp["L5_jepa_epochs"]),
                batch_size=jepa_batch_size,
                grad_accum_steps=jepa_grad_accum,
                lr=float(hp["L5_jepa_lr"]),
                encoder_lr=float(hp["L5_jepa_encoder_lr"]),
                weight_decay=float(hp["L5_jepa_weight_decay"]),
                seed=seed,
            )
        return AdaptationTrainConfig(
            epochs=int(hp["L5_xresnet_epochs"]),
            batch_size=64,
            grad_accum_steps=1,
            lr=float(hp["L5_xresnet_lr"]),
            weight_decay=float(hp["L5_xresnet_weight_decay"]),
            seed=seed,
        )
    raise ValueError(f"Unsupported adaptation rung: {rung!r}")


def prevalidate_phase4_schedules(
    frozen_cfg: dict[str, Any],
    *,
    jepa_batch_size: int,
    jepa_grad_accum: int,
) -> None:
    """Validate every AdaptationTrainConfig upfront before touching G12EC."""
    budgets = [
        int(b) if str(b).isdigit() else str(b)
        for b in frozen_cfg["paired_draws"]["budgets"]
    ]
    for b in budgets:
        build_phase4_adapt_config(
            frozen_cfg,
            budget=b,
            rung="L3",
            model_family="ecg_jepa",
            seed=0,
            jepa_batch_size=jepa_batch_size,
            jepa_grad_accum=jepa_grad_accum,
        )
        build_phase4_adapt_config(
            frozen_cfg,
            budget=b,
            rung="L4",
            model_family="ecg_jepa",
            seed=0,
            jepa_batch_size=jepa_batch_size,
            jepa_grad_accum=jepa_grad_accum,
        )
    for fam in ("xresnet", "ecg_jepa"):
        build_phase4_adapt_config(
            frozen_cfg,
            budget="pool",
            rung="L5",
            model_family=fam,
            seed=0,
            jepa_batch_size=jepa_batch_size,
            jepa_grad_accum=jepa_grad_accum,
        )


def _copy_if_persist(src: Path, persist_dir: Path | None, subdir: str) -> None:
    """Copy a file to persist_dir/subdir when Drive persistence is enabled."""
    if persist_dir is None or not src.is_file():
        return
    dst_dir = persist_dir / subdir
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / src.name)


def _stage_and_pack_g12ec(
    stage_root: Path,
    *,
    physionet_project: str,
    expected_records: int,
    target_fs: int = DEFAULT_SAMPLING_RATE_HZ,
    expected_samples: int = DEFAULT_SAMPLING_RATE_HZ * 10,
    max_workers: int = 12,
    persist_dir: Path | None = None,
) -> tuple[Path, Path, Path, dict[str, int]]:
    """Download all G12EC .hea + .mat files via verified g1..g11 indexes and pack."""
    from run_phase1_colab import (
        _download_with_retry,
        _fetch_text_with_retry,
        _parse_g12ec_index_html,
    )

    base_url = f"https://physionet.org/files/{physionet_project.strip('/')}"
    manifests_dir = stage_root / "manifests"
    shards_dir = stage_root / "shards" / "g12ec"
    manifest_path = manifests_dir / "g12ec_locked_manifest.parquet"
    shard_index_path = manifests_dir / "g12ec_shard_index.parquet"
    if (
        manifest_path.is_file()
        and shard_index_path.is_file()
        and shards_dir.is_dir()
        and any(shards_dir.glob("g12ec_shard_*.npz"))
    ):
        idx_df = pd.read_parquet(shard_index_path)
        n_total = len(idx_df)
        n_valid = int(idx_df["signal_valid"].sum()) if n_total > 0 else 0
        print("[G12EC] Reusing existing local NVMe manifest and shards.", flush=True)
        return (
            manifest_path,
            shard_index_path,
            shards_dir,
            {"n_total": n_total, "n_valid": n_valid, "n_failed": n_total - n_valid},
        )

    g12_raw = stage_root / "raw" / "g12ec"
    g12_raw.mkdir(parents=True, exist_ok=True)
    rec_list_path = g12_raw / "all_records_verified.txt"
    if rec_list_path.is_file():
        all_stems = [
            ln.strip() for ln in rec_list_path.read_text().splitlines() if ln.strip()
        ]
    else:
        all_stems = []
        for g in range(1, 12):
            html = _fetch_text_with_retry(f"{base_url}/g{g}/")
            all_stems.extend(_parse_g12ec_index_html(f"g{g}", html))
        all_stems.sort()
        rec_list_path.write_text("\n".join(all_stems) + "\n", encoding="utf-8")

    if len(all_stems) != expected_records:
        raise RuntimeError(
            f"G12EC discovered {len(all_stems)} records, expected {expected_records}"
        )

    print(
        f"[G12EC] Downloading {len(all_stems):,} .hea + .mat pairs ({max_workers} "
        "threads)...",
        flush=True,
    )
    t0 = time.perf_counter()

    def _fetch_pair(stem: str) -> tuple[str, str]:
        hea_dest = g12_raw / f"{stem}.hea"
        mat_dest = g12_raw / f"{stem}.mat"
        _download_with_retry(f"{base_url}/{stem}.hea", hea_dest, timeout=60)
        _download_with_retry(f"{base_url}/{stem}.mat", mat_dest, timeout=60)
        return stem, hea_dest.read_text(encoding="utf-8", errors="replace")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        hea_pairs = list(pool.map(_fetch_pair, all_stems))
    print(f"[G12EC] Downloaded in {time.perf_counter() - t0:.1f}s.", flush=True)

    corrupt: list[dict[str, str]] = []
    manifest_df = build_snomed_manifest_from_headers(
        hea_pairs,
        cohort_subset="g12ec",
        corrupt_out=corrupt,
    )
    if corrupt:
        print(f"[G12EC] Excluded {len(corrupt)} corrupt headers.", flush=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_df.to_parquet(manifest_path, index=False)

    print(
        f"[G12EC] Packing {len(manifest_df):,} records to 250 Hz shards...", flush=True
    )
    t_pk = time.perf_counter()
    rec_pairs = [
        (str(r.record_id), g12_raw / str(r.rel_path))
        for r in manifest_df.itertuples(index=False)
    ]
    shards_meta, idx_rows = pack_wfdb_records_to_shards(
        rec_pairs,
        shards_dir,
        prefix="g12ec",
        shard_size=2048,
        target_fs=target_fs,
        expected_samples=expected_samples,
        dtype="float16",
        compressed=True,
    )
    idx_df = pd.DataFrame(idx_rows)
    idx_df.to_parquet(shard_index_path, index=False)
    _copy_if_persist(manifest_path, persist_dir, "phase4_manifests")
    _copy_if_persist(shard_index_path, persist_dir, "phase4_manifests")

    n_total = len(idx_df)
    n_valid = int(idx_df["signal_valid"].sum()) if n_total > 0 else 0
    n_failed = n_total - n_valid
    print(
        f"[G12EC] Packed {n_valid}/{n_total} QA-valid records "
        f"into {len(shards_meta)} shards in {time.perf_counter() - t_pk:.1f}s "
        f"(excluded={n_failed}).",
        flush=True,
    )
    return (
        manifest_path,
        shard_index_path,
        shards_dir,
        {"n_total": n_total, "n_valid": n_valid, "n_failed": n_failed},
    )


def _xqrs_worker(sig_f16: np.ndarray) -> float:
    res = estimate_hr_xqrs(
        np.asarray(sig_f16, dtype=np.float64),
        INDEPENDENT_8_LEADS,
        float(DEFAULT_SAMPLING_RATE_HZ),
    )
    return float(res.hr_bpm) if res.hr_bpm is not None else float("nan")


def _compute_eval_xqrs_hr(
    eval_bundle: CohortTensorBundle,
    cache_path: Path,
    persist_dir: Path | None = None,
) -> np.ndarray:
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
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers, mp_context=ctx
    ) as pool:
        hrs = list(pool.map(_xqrs_worker, signals, chunksize=64))
    arr = np.asarray(hrs, dtype=np.float64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"record_id": list(eval_bundle.record_ids), "xqrs_hr_bpm": arr}
    ).to_parquet(cache_path, index=False)
    _copy_if_persist(cache_path, persist_dir, "phase4_manifests")
    return arr


def _evaluate_slice(
    eval_bundle: CohortTensorBundle,
    eval_logits: np.ndarray,
    row_mask: np.ndarray,
) -> dict[str, float]:
    sub_y = eval_bundle.labels[row_mask]
    sub_m = eval_bundle.masks[row_mask] > 0.5
    sub_l = eval_logits[row_mask]
    _, macro = compute_multilabel_metrics(
        sub_y, sub_l, class_names=PRIMARY_CLASSES, mask=sub_m
    )
    return macro


def run_g12ec_single_pass(
    gate: Gate2VerificationResult,
    *,
    stage_root: Path,
    repo_root: Path,
    ckpt_dir: Path,
    persist_dir: Path | None,
    jepa_batch_size: int,
    jepa_grad_accum: int,
) -> None:
    """Execute single-pass locked G12EC evaluation strictly from frozen Gate 2 spec."""
    import torch
    from run_phase2_colab import ensure_ecg_jepa_checkpoint
    from run_phase3_colab import _persist_eval_logits, _record_eval
    from safetensors.torch import load_file

    from ecg_shift.models import (
        ECGJEPAEncoder,
        ECGJEPAForClassification,
        XResNet1D101,
        load_ecg_jepa_encoder,
    )
    from ecg_shift.training import (
        adapt_ecg_jepa_lora,
        adapt_full_finetune,
        adapt_linear_head_on_features,
        apply_adabn,
        predict_logits_and_embeddings,
    )

    t_start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 4 G12EC execution requires a CUDA GPU runtime.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cfg = gate.config
    hp = cfg["frozen_adaptation_hyperparameters"]
    sc = cfg["source_checkpoints"]
    sig_cfg = cfg["signal"]
    pd_cfg = cfg["paired_draws"]
    inf_cfg = cfg["inference"]

    prevalidate_phase4_schedules(
        cfg, jepa_batch_size=jepa_batch_size, jepa_grad_accum=jepa_grad_accum
    )
    print(
        f"[Phase 4 G12EC] GPU={gpu_name} | "
        f"PROTOCOL={gate.protocol_sha256[:12]} | CONFIG={gate.config_sha256[:12]}",
        flush=True,
    )

    # Verify all three frozen source checkpoint SHA-256 digests before touching weights.
    xr_path = ckpt_dir / "xresnet1d101_ptbxl.safetensors"
    ft_path = ckpt_dir / "ecg_jepa_ft_ptbxl.safetensors"
    ssl_path = ensure_ecg_jepa_checkpoint(stage_root)
    verify_checkpoint_sha256(xr_path, str(sc["xresnet1d101_sha256"]))
    verify_checkpoint_sha256(ft_path, str(sc["ecg_jepa_ft_sha256"]))
    verify_checkpoint_sha256(ssl_path, str(sc["ecg_jepa_ssl_sha256"]))
    print("[Phase 4 G12EC] Verified SHA-256 of all 3 source checkpoints.", flush=True)

    # Load frozen QA-valid PTB-XL source priors directly from Gate 2 config.
    priors_dict = sc["source_priors_ptbxl_train"]
    source_priors = np.asarray(
        [float(priors_dict[c]) for c in PRIMARY_CLASSES], dtype=np.float64
    )

    manifests_dir = stage_root / "manifests"
    g12_manifest_p, g12_idx_p, g12_shards_dir, qa_stats = _stage_and_pack_g12ec(
        stage_root,
        physionet_project=str(cfg["dataset"]["physionet_project"]),
        expected_records=int(cfg["dataset"]["expected_records"]),
        target_fs=int(sig_cfg["sampling_rate_hz"]),
        expected_samples=int(sig_cfg["expected_samples"]),
        persist_dir=persist_dir,
    )
    g12_manifest_df = pd.read_parquet(g12_manifest_p)
    rhythm_map: dict[str, int] = dict(
        zip(
            g12_manifest_df["record_id"].astype(str),
            g12_manifest_df["has_rhythm_label"].astype(int),
            strict=True,
        )
    )
    g12_bundle = load_cohort_shards_in_memory(
        g12_shards_dir,
        g12_idx_p,
        g12_manifest_p,
        allow_locked_g12ec=True,
    )
    missing_rhy = set(g12_bundle.record_ids) - set(rhythm_map)
    if missing_rhy:
        raise RuntimeError(
            f"G12EC bundle has {len(missing_rhy)} record_ids missing from manifest"
        )
    print(
        f"[Phase 4 G12EC] Loaded QA-valid bundle: n={len(g12_bundle.record_ids)}",
        flush=True,
    )

    # Load source models on CPU to preserve VRAM.
    xresnet_cpu = XResNet1D101(
        in_channels=8, num_classes=len(PRIMARY_CLASSES), dropout=0.1
    )
    xresnet_cpu.load_state_dict(load_file(str(xr_path)), strict=True)
    xresnet_cpu.eval()

    arm_b_cpu = ECGJEPAForClassification(
        load_ecg_jepa_encoder(
            ssl_path, map_location="cpu", expected_sha256=str(sc["ecg_jepa_ssl_sha256"])
        ),
        num_classes=len(PRIMARY_CLASSES),
    ).eval()

    arm_s_cpu = ECGJEPAForClassification(
        ECGJEPAEncoder(), num_classes=len(PRIMARY_CLASSES)
    )
    arm_s_cpu.load_state_dict(load_file(str(ft_path)), strict=True)
    arm_s_cpu.eval()

    xr_total_p = sum(p.numel() for p in xresnet_cpu.parameters())
    jepa_total_p = sum(p.numel() for p in arm_s_cpu.parameters())

    # Extract full-cohort L0 logits and frozen features once.
    xr_full_l0, xr_full_feats = predict_logits_and_embeddings(
        xresnet_cpu.to(device),
        g12_bundle.signals_f16,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    xresnet_cpu.to("cpu")
    torch.cuda.empty_cache()

    jepa_full_l0, jepa_full_feats = predict_logits_and_embeddings(
        arm_s_cpu.to(device),
        g12_bundle.signals_f16,
        batch_size=64,
        device=device,
        extract_embeddings=True,
    )
    arm_s_cpu.to("cpu")
    torch.cuda.empty_cache()
    if xr_full_feats is None or jepa_full_feats is None:
        raise RuntimeError("Expected frozen feature embeddings from both source models")

    # Build paired draws strictly from frozen YAML.
    seed = int(pd_cfg["seed"])
    budgets = tuple(int(b) if str(b).isdigit() else str(b) for b in pd_cfg["budgets"])
    k_by_budget = {
        (int(k) if str(k).isdigit() else str(k)): int(v)
        for k, v in pd_cfg["replicates"].items()
    }
    draws = generate_paired_target_draws(
        g12_bundle.record_ids,
        budgets=budgets,
        k_by_budget=k_by_budget,
        pool_fraction=float(pd_cfg["pool_fraction"]),
        seed=seed,
    )

    eval_by_rep: dict[int, tuple[str, ...]] = {}
    for d in draws:
        eval_by_rep.setdefault(d.replicate, d.eval_ids)

    idx_map = {rid: i for i, rid in enumerate(g12_bundle.record_ids)}
    all_rids = list(g12_bundle.record_ids)
    rep_rows: list[dict[str, object]] = []
    pc_rows: list[dict[str, object]] = []
    eval_logits_map: dict[tuple[str, str, int], np.ndarray] = {}
    tables_dir = repo_root / "reports" / "tables"
    figures_dir = repo_root / "reports" / "figures"
    preds_dir = stage_root / "phase4_predictions"
    for d in (tables_dir, figures_dir, preds_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Inductive L0 and L1
    adabn_bs = int(hp["L1_adabn_batch_size"])
    for rep, eval_ids in sorted(eval_by_rep.items()):
        eval_set = set(eval_ids)
        pool_ids = tuple(r for r in all_rids if r not in eval_set)
        pool_idx = np.asarray([idx_map[r] for r in pool_ids], dtype=np.int64)
        eval_idx = np.asarray([idx_map[r] for r in eval_ids], dtype=np.int64)
        pool_b = subset_bundle_by_record_ids(g12_bundle, pool_ids)
        eval_b = subset_bundle_by_record_ids(g12_bundle, eval_ids)

        xr_l0 = xr_full_l0[eval_idx]
        jp_l0 = jepa_full_l0[eval_idx]
        xr_em = apply_saerens_prior_shift(
            xr_l0, saerens_em_prior_shift(xr_full_l0[pool_idx], source_priors)
        ).astype(np.float32)
        jp_em = apply_saerens_prior_shift(
            jp_l0, saerens_em_prior_shift(jepa_full_l0[pool_idx], source_priors)
        ).astype(np.float32)

        xr_ab_m = apply_adabn(
            xresnet_cpu,
            pool_b.signals_f16,
            batch_size=adabn_bs,
            device=device,
            seed=seed + rep,
        )
        xr_ab_pool, _ = predict_logits_and_embeddings(
            xr_ab_m, pool_b.signals_f16, batch_size=128, device=device
        )
        xr_ab_eval, _ = predict_logits_and_embeddings(
            xr_ab_m, eval_b.signals_f16, batch_size=128, device=device
        )
        del xr_ab_m, pool_b
        torch.cuda.empty_cache()

        xr_ab_em = apply_saerens_prior_shift(
            xr_ab_eval, saerens_em_prior_shift(xr_ab_pool, source_priors)
        ).astype(np.float32)

        for m_tag, lg in [
            ("xresnet_L0", xr_l0),
            ("ecg_jepa_L0", jp_l0),
            ("xresnet_L1_em", xr_em),
            ("xresnet_L1_adabn", xr_ab_eval),
            ("xresnet_L1_adabn_em", xr_ab_em),
            ("ecg_jepa_L1_em", jp_em),
        ]:
            eval_logits_map[(m_tag, "0", rep)] = lg
            _record_eval(
                rep_rows,
                pc_rows,
                eval_cohort="G12EC",
                method=m_tag,
                budget=0,
                replicate=rep,
                eval_bundle=eval_b,
                eval_logits=lg,
                n_labels_spent=0,
            )

    pd.DataFrame(rep_rows).to_csv(
        preds_dir / "g12ec_replicates_checkpoint.csv", index=False
    )

    # Supervised rungs L2 to L5 strictly under LabelBudgetLedger(allow_locked_g12ec=True)
    bcts_l2 = float(hp["L2_bcts_l2_reg"])
    merge_tol = float(hp["L4_merge_fp32_tol"])
    for draw in draws:
        b_str = str(draw.budget)
        b_limit = None if draw.budget == "pool" else int(draw.budget)
        eval_b = subset_bundle_by_record_ids(g12_bundle, draw.eval_ids)
        run_seed = seed + 100 * draw.replicate + (0 if b_limit is None else b_limit)
        print(
            f"[G12EC] Budget={b_str} rep={draw.replicate} "
            f"(adapt={len(draw.adapt_ids)}, eval={len(draw.eval_ids)})",
            flush=True,
        )

        for m_tag, full_lg in [
            ("xresnet_L2_bcts", xr_full_l0),
            ("ecg_jepa_L2_bcts", jepa_full_l0),
        ]:
            ledger = LabelBudgetLedger(
                target_site="G12EC", budget_n=b_limit, allow_locked_g12ec=True
            )
            out, _ = run_l2_bcts_adaptation(
                g12_bundle, full_lg, draw, ledger, l2_reg=bcts_l2
            )
            eval_logits_map[(m_tag, b_str, draw.replicate)] = out.eval_logits
            _record_eval(
                rep_rows,
                pc_rows,
                eval_cohort="G12EC",
                method=m_tag,
                budget=b_str,
                replicate=draw.replicate,
                eval_bundle=eval_b,
                eval_logits=out.eval_logits,
                n_labels_spent=out.n_labels_spent,
                n_trainable_params=out.n_trainable_params,
            )

        l3_cfg = build_phase4_adapt_config(
            cfg,
            budget=draw.budget,
            rung="L3",
            model_family="ecg_jepa",
            seed=run_seed,
            jepa_batch_size=jepa_batch_size,
            jepa_grad_accum=jepa_grad_accum,
        )
        for m_tag, head_mod, feats, tot_p in [
            ("xresnet_L3_linear", xresnet_cpu.head, xr_full_feats, xr_total_p),
            ("ecg_jepa_L3_linear", arm_s_cpu.head, jepa_full_feats, jepa_total_p),
        ]:
            ledger = LabelBudgetLedger(
                target_site="G12EC", budget_n=b_limit, allow_locked_g12ec=True
            )
            out = adapt_linear_head_on_features(
                head_mod,
                feats,
                g12_bundle,
                draw,
                ledger,
                l3_cfg,
                n_total_params=tot_p,
                device=device,
            )
            eval_logits_map[(m_tag, b_str, draw.replicate)] = out.eval_logits
            _record_eval(
                rep_rows,
                pc_rows,
                eval_cohort="G12EC",
                method=m_tag,
                budget=b_str,
                replicate=draw.replicate,
                eval_bundle=eval_b,
                eval_logits=out.eval_logits,
                n_labels_spent=out.n_labels_spent,
                n_trainable_params=out.n_trainable_params,
            )

        l4_cfg = build_phase4_adapt_config(
            cfg,
            budget=draw.budget,
            rung="L4",
            model_family="ecg_jepa",
            seed=run_seed,
            jepa_batch_size=jepa_batch_size,
            jepa_grad_accum=jepa_grad_accum,
        )
        for arm, m_tag, base_m, reinit in [
            ("S", "ecg_jepa_L4_arm_S", arm_s_cpu, False),
            ("B", "ecg_jepa_L4_arm_B", arm_b_cpu, True),
        ]:
            ledger = LabelBudgetLedger(
                target_site="G12EC", budget_n=b_limit, allow_locked_g12ec=True
            )
            out = adapt_ecg_jepa_lora(
                base_m,
                g12_bundle,
                draw,
                ledger,
                l4_cfg,
                arm=arm,
                device=device,
                reinit_head=reinit,
                merge_parity_tol=merge_tol,
            )
            eval_logits_map[(m_tag, b_str, draw.replicate)] = out.eval_logits
            _record_eval(
                rep_rows,
                pc_rows,
                eval_cohort="G12EC",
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

        if draw.budget == "pool":
            for m_tag, fam, base_m in [
                ("xresnet_L5_full_ft", "xresnet", xresnet_cpu),
                ("ecg_jepa_L5_full_ft", "ecg_jepa", arm_s_cpu),
            ]:
                l5_cfg = build_phase4_adapt_config(
                    cfg,
                    budget="pool",
                    rung="L5",
                    model_family=fam,
                    seed=run_seed,
                    jepa_batch_size=jepa_batch_size,
                    jepa_grad_accum=jepa_grad_accum,
                )
                ledger = LabelBudgetLedger(
                    target_site="G12EC",
                    budget_n=len(draw.adapt_ids),
                    allow_locked_g12ec=True,
                )
                out = adapt_full_finetune(
                    base_m, g12_bundle, draw, ledger, l5_cfg, device=device
                )
                eval_logits_map[(m_tag, "pool", draw.replicate)] = out.eval_logits
                _record_eval(
                    rep_rows,
                    pc_rows,
                    eval_cohort="G12EC",
                    method=m_tag,
                    budget="pool",
                    replicate=draw.replicate,
                    eval_bundle=eval_b,
                    eval_logits=out.eval_logits,
                    n_labels_spent=out.n_labels_spent,
                    n_trainable_params=out.n_trainable_params,
                )
                torch.cuda.empty_cache()

        pd.DataFrame(rep_rows).to_csv(
            preds_dir / "g12ec_replicates_checkpoint.csv", index=False
        )
        gc.collect()

    _persist_eval_logits(
        preds_dir,
        persist_dir,
        "g12ec",
        g12_bundle,
        eval_logits_map,
        eval_by_rep,
        persist_subdir="phase4_predictions",
        extra_record_maps={"has_rhythm_label": rhythm_map},
    )

    rep_df = pd.DataFrame(rep_rows)
    pc_df = pd.DataFrame(pc_rows)
    summary_df = summarize_ladder_replicates(rep_df)

    # Pre-registered H1 to H4 paired bootstrap across all shared replicates.
    # Holm-Bonferroni FWER adjusts the 7 superiority tests; H4 is evaluated by its
    # pre-registered 95% CI lower bound against -h4_non_inferiority_margin_auroc.
    n_boot = int(inf_cfg["bootstrap_replicates"])
    boot_seed = int(inf_cfg["bootstrap_seed"])
    h4_margin = float(inf_cfg["h4_non_inferiority_margin_auroc"])
    boot_pairs = [
        (
            "H1_em",
            "superiority",
            "ecg_jepa_L0",
            "0",
            "ecg_jepa_L1_em",
            "0",
            "macro_abs_cal_intercept_citl",
        ),
        (
            "H1_adabn",
            "superiority",
            "xresnet_L0",
            "0",
            "xresnet_L1_adabn_em",
            "0",
            "macro_abs_cal_intercept_citl",
        ),
        (
            "H2_bcts",
            "superiority",
            "ecg_jepa_L0",
            "0",
            "ecg_jepa_L2_bcts",
            "256",
            "macro_abs_cal_intercept_citl",
        ),
        (
            "H3_256",
            "superiority",
            "ecg_jepa_L4_arm_B",
            "256",
            "ecg_jepa_L4_arm_S",
            "256",
            "macro_auroc",
        ),
        (
            "H3_1024",
            "superiority",
            "ecg_jepa_L4_arm_B",
            "1024",
            "ecg_jepa_L4_arm_S",
            "1024",
            "macro_auroc",
        ),
        (
            "L4_vs_L3",
            "superiority",
            "ecg_jepa_L3_linear",
            "1024",
            "ecg_jepa_L4_arm_S",
            "1024",
            "macro_auroc",
        ),
        (
            "H4_pool",
            "non_inferiority",
            "ecg_jepa_L5_full_ft",
            "pool",
            "ecg_jepa_L4_arm_S",
            "pool",
            "macro_auroc",
        ),
        (
            "Jepa_vs_XR",
            "superiority",
            "xresnet_L5_full_ft",
            "pool",
            "ecg_jepa_L4_arm_S",
            "pool",
            "macro_auroc",
        ),
    ]
    boot_rows: list[dict[str, object]] = []
    for hyp, test_type, ma, ba, mb, bb, metric_name in boot_pairs:
        shared_reps = sorted(
            r
            for r in eval_by_rep
            if (ma, ba, r) in eval_logits_map and (mb, bb, r) in eval_logits_map
        )
        if not shared_reps:
            continue
        rep_evals = [
            (eval_by_rep[r], eval_logits_map[(ma, ba, r)], eval_logits_map[(mb, bb, r)])
            for r in shared_reps
        ]
        res = paired_bootstrap_across_replicates(
            g12_bundle.record_ids,
            g12_bundle.labels,
            g12_bundle.masks > 0.5,
            rep_evals,
            metric=metric_name,
            class_names=PRIMARY_CLASSES,
            full_groups=g12_bundle.patient_ids,
            n_boot=n_boot,
            seed=boot_seed,
        )
        boot_rows.append(
            {
                "hypothesis": hyp,
                "test_type": test_type,
                "eval_cohort": "G12EC",
                "n_replicates": len(shared_reps),
                "method_a": f"{ma}@{ba}",
                "method_b": f"{mb}@{bb}",
                **asdict(res),
                "ni_margin": h4_margin if test_type == "non_inferiority" else np.nan,
                "h4_non_inferior": (
                    evaluate_h4_non_inferiority(res.ci_low, h4_margin)
                    if test_type == "non_inferiority"
                    else None
                ),
            }
        )
    boot_df = pd.DataFrame(boot_rows)
    if not boot_df.empty:
        sup_p = [
            float(row["p_value"]) if row["test_type"] == "superiority" else float("nan")
            for row in boot_rows
        ]
        boot_df["p_holm"] = holm_bonferroni_adjust(sup_p)

    # Pre-specified sensitivity slices across ALL evaluated (method, budget) pairs
    age_rows: list[dict[str, object]] = []
    rhythm_rows: list[dict[str, object]] = []
    all_mb_pairs = sorted({(m, b) for m, b, _ in eval_logits_map})
    for method, budget in all_mb_pairs:
        reps = sorted(r for r in eval_by_rep if (method, budget, r) in eval_logits_map)
        if not reps:
            continue
        all_aucs, adult_aucs, rhy_aucs = [], [], []
        all_citls, adult_citls, rhy_citls = [], [], []
        n_all_list, n_adult_list, n_rhy_list = [], [], []
        for r in reps:
            eb = subset_bundle_by_record_ids(g12_bundle, eval_by_rep[r])
            lg = eval_logits_map[(method, budget, r)]
            n_all = len(eb.record_ids)
            full_m = _evaluate_slice(eb, lg, np.ones(n_all, dtype=bool))
            adult_mask = np.isfinite(eb.age_years) & (eb.age_years >= 18.0)
            rhy_mask = np.asarray(
                [rhythm_map[rid] == 1 for rid in eb.record_ids], dtype=bool
            )
            ad_m = _evaluate_slice(eb, lg, adult_mask)
            rh_m = _evaluate_slice(eb, lg, rhy_mask)
            n_all_list.append(n_all)
            n_adult_list.append(int(adult_mask.sum()))
            n_rhy_list.append(int(rhy_mask.sum()))
            all_aucs.append(full_m["macro_auroc"])
            adult_aucs.append(ad_m["macro_auroc"])
            rhy_aucs.append(rh_m["macro_auroc"])
            all_citls.append(full_m["macro_abs_cal_intercept_citl"])
            adult_citls.append(ad_m["macro_abs_cal_intercept_citl"])
            rhy_citls.append(rh_m["macro_abs_cal_intercept_citl"])
        age_rows.append(
            {
                "method": method,
                "budget": budget,
                "n_replicates": len(reps),
                "n_eval_all_mean": round(float(np.mean(n_all_list)), 1),
                "n_eval_adult18_mean": round(float(np.mean(n_adult_list)), 1),
                "macro_auroc_all": round(float(np.mean(all_aucs)), 4),
                "macro_auroc_adult18": round(float(np.mean(adult_aucs)), 4),
                "delta_auroc": round(float(np.mean(adult_aucs) - np.mean(all_aucs)), 4),
                "macro_abs_citl_all": round(float(np.mean(all_citls)), 4),
                "macro_abs_citl_adult18": round(float(np.mean(adult_citls)), 4),
            }
        )
        rhythm_rows.append(
            {
                "method": method,
                "budget": budget,
                "n_replicates": len(reps),
                "n_eval_all_mean": round(float(np.mean(n_all_list)), 1),
                "n_eval_has_rhythm_mean": round(float(np.mean(n_rhy_list)), 1),
                "macro_auroc_all": round(float(np.mean(all_aucs)), 4),
                "macro_auroc_has_rhythm": round(float(np.mean(rhy_aucs)), 4),
                "delta_auroc": round(float(np.mean(rhy_aucs) - np.mean(all_aucs)), 4),
                "macro_abs_citl_all": round(float(np.mean(all_citls)), 4),
                "macro_abs_citl_has_rhythm": round(float(np.mean(rhy_citls)), 4),
            }
        )

    # SB physiological HR-zone error decomposition on G12EC rep 0
    eval0 = subset_bundle_by_record_ids(g12_bundle, eval_by_rep[0])
    hr0 = _compute_eval_xqrs_hr(
        eval0, manifests_dir / "g12ec_rep0_xqrs_hr.parquet", persist_dir=persist_dir
    )
    sb_idx = PRIMARY_CLASSES.index("SB")
    sb_frames: list[pd.DataFrame] = []
    for lbl, key in [
        ("JEPA L0", ("ecg_jepa_L0", "0", 0)),
        ("JEPA L1 EM", ("ecg_jepa_L1_em", "0", 0)),
        ("JEPA L2 BCTS (256)", ("ecg_jepa_L2_bcts", "256", 0)),
        ("JEPA L3 Lin (1024)", ("ecg_jepa_L3_linear", "1024", 0)),
        ("JEPA L4 Arm S (1024)", ("ecg_jepa_L4_arm_S", "1024", 0)),
        ("JEPA L5 FT (pool)", ("ecg_jepa_L5_full_ft", "pool", 0)),
        ("XR L0", ("xresnet_L0", "0", 0)),
        ("XR L2 BCTS (256)", ("xresnet_L2_bcts", "256", 0)),
        ("XR L5 FT (pool)", ("xresnet_L5_full_ft", "pool", 0)),
    ]:
        if key not in eval_logits_map:
            continue
        df_z = decompose_sb_error_by_hr_zone(
            hr0, eval0.labels[:, sb_idx], eval_logits_map[key][:, sb_idx]
        )
        df_z.insert(0, "method", lbl)
        df_z.insert(0, "eval_cohort", "G12EC")
        sb_frames.append(df_z)
    sb_df = pd.concat(sb_frames, ignore_index=True) if sb_frames else pd.DataFrame()

    outputs = {
        "phase4_g12ec_replicates": rep_df,
        "phase4_g12ec_per_class": pc_df,
        "phase4_g12ec_ladder_summary": summary_df,
        "phase4_g12ec_hypotheses_holm": boot_df,
        "phase4_g12ec_age18_sensitivity": pd.DataFrame(age_rows),
        "phase4_g12ec_rhythm_slice_sensitivity": pd.DataFrame(rhythm_rows),
        "phase4_g12ec_sb_hr_zone": sb_df,
    }
    for stem, df in outputs.items():
        csv_p = tables_dir / f"{stem}.csv"
        md_p = tables_dir / f"{stem}.md"
        df.to_csv(csv_p, index=False)
        md_p.write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
        _copy_if_persist(csv_p, persist_dir, "tables")
        _copy_if_persist(md_p, persist_dir, "tables")

    # Write cryptographic single-pass audit receipt.
    receipt = {
        "completed_utc": datetime.now(UTC).isoformat(),
        "gpu_name": gpu_name,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "protocol_sha256": gate.protocol_sha256,
        "config_sha256": gate.config_sha256,
        "verified_checkpoints_sha256": {
            "xresnet1d101": str(sc["xresnet1d101_sha256"]),
            "ecg_jepa_ft": str(sc["ecg_jepa_ft_sha256"]),
            "ecg_jepa_ssl": str(sc["ecg_jepa_ssl_sha256"]),
        },
        "g12ec_qa_stats": qa_stats,
        "n_replicates_evaluated": len(rep_df),
    }
    receipt_p = tables_dir / "phase4_g12ec_audit_receipt.json"
    receipt_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    _copy_if_persist(receipt_p, persist_dir, "tables")

    fig_lad = plot_adaptation_ladder(
        summary_df,
        figures_dir / "phase4_g12ec_ladder.png",
        title="Phase 4 Locked G12EC External Evaluation (L0 to L5)",
    )
    _copy_if_persist(fig_lad, persist_dir, "figures")

    rel_map = {
        lbl: eval_logits_map[key]
        for lbl, key in [
            ("L0 (Source)", ("ecg_jepa_L0", "0", 0)),
            ("L1 (Saerens EM)", ("ecg_jepa_L1_em", "0", 0)),
            ("L2 (BCTS N=256)", ("ecg_jepa_L2_bcts", "256", 0)),
            ("L4 (Arm S N=1024)", ("ecg_jepa_L4_arm_S", "1024", 0)),
        ]
        if key in eval_logits_map
    }
    if rel_map:
        fig_rel = plot_reliability_grid(
            eval0.labels,
            rel_map,
            PRIMARY_CLASSES,
            figures_dir / "phase4_g12ec_reliability.png",
            mask=(eval0.masks > 0.5),
            title="Locked G12EC Reliability Diagrams (ECG-JEPA, Rep 0)",
        )
        _copy_if_persist(fig_rel, persist_dir, "figures")

    if not sb_df.empty:
        jepa_sb = sb_df[sb_df["method"].str.startswith("JEPA")]
        if not jepa_sb.empty:
            fig_sb = plot_sb_hr_zone_decomposition(
                jepa_sb,
                figures_dir / "phase4_g12ec_sb_hr_zone.png",
                title="Locked G12EC SB Error Decomposition by xqrs HR Zone (Rep 0)",
            )
            _copy_if_persist(fig_sb, persist_dir, "figures")

    print("\n=== PHASE 4 LOCKED G12EC LADDER SUMMARY ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print("\n=== PHASE 4 HYPOTHESES (HOLM-BONFERRONI) ===", flush=True)
    print(boot_df.to_string(index=False), flush=True)
    print(
        f"\n[Phase 4 G12EC] ALL DONE in {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Single-pass locked external evaluation on G12EC (Gate 2 gated)."
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--stage-root", type=Path, default=Path("/content/ecg_shift_stage")
    )
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--persist-dir", type=Path, default=None)
    parser.add_argument("--jepa-batch-size", type=int, default=16)
    parser.add_argument("--jepa-grad-accum", type=int, default=2)
    parser.add_argument(
        "--check-gate-only",
        action="store_true",
        help="Verify Gate 2 cryptographic lock status and exit without running GPU.",
    )
    args = parser.parse_args(argv)

    # Gate 2 cryptographic lock MUST pass before any network, shard, or GPU access.
    gate = verify_g12ec_unlock_gate(
        protocol_path=args.repo_root / "PROTOCOL.md",
        config_path=args.repo_root / "configs" / "frozen_g12ec.yaml",
        lockfile_path=args.repo_root / "configs" / "frozen_g12ec_lock.json",
    )
    prevalidate_phase4_schedules(
        gate.config,
        jepa_batch_size=args.jepa_batch_size,
        jepa_grad_accum=args.jepa_grad_accum,
    )
    print(
        "[Gate 2 VERIFIED] "
        f"PROTOCOL.md={gate.protocol_sha256[:12]}... "
        f"frozen_g12ec.yaml={gate.config_sha256[:12]}..."
    )
    if args.check_gate_only:
        return

    ckpt_dir = (
        args.ckpt_dir
        if args.ckpt_dir is not None
        else (args.stage_root / "phase2_checkpoints")
    )
    run_g12ec_single_pass(
        gate,
        stage_root=args.stage_root,
        repo_root=args.repo_root,
        ckpt_dir=ckpt_dir,
        persist_dir=args.persist_dir,
        jepa_batch_size=args.jepa_batch_size,
        jepa_grad_accum=args.jepa_grad_accum,
    )


if __name__ == "__main__":
    main()
