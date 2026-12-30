#!/usr/bin/env python3
"""Phase 2 source-baseline training, L0/L1 evaluation, and 4-site probe on Colab GPU.

Follows PROTOCOL.md and AGENTS.md strictly:
- Trains source baselines exclusively on PTB-XL folds 1 to 8 (CC BY 4.0),
  selecting checkpoints solely on PTB-XL fold 9 macro-AUROC.
- Evaluates in-domain on PTB-XL fold 10, zero-shot (L0) and label-free (L1:
  Saerens EM and AdaBN) on Chapman-Shaoxing (6 primary classes) and Ningbo
  (5 valid classes with AF masked + af_or_afl composite sensitivity).
- Runs a 4-hospital linear site probe on frozen embeddings across PTB-XL fold 10
  (1 record per unique patient), Chapman-Shaoxing, Ningbo, and a deterministic
  MIMIC-IV-ECG diagnostic slice (zero training of clinical weights on MIMIC).
- Never touches locked G12EC data.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import http.client
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ecg_shift.cohort import (
    build_ptbxl_manifest,
    build_snomed_manifest_from_headers,
    select_mimic_5000_subjects,
)
from ecg_shift.constants import INDEPENDENT_8_LEADS, PRIMARY_CLASSES
from ecg_shift.data import (
    check_signal_quality,
    pack_wfdb_records_to_shards,
    read_ecg_record,
    to_independent_8_leads,
)
from ecg_shift.evaluation import (
    compute_multilabel_metrics,
    evaluate_site_probe,
    paired_bootstrap_delta,
    plot_phase2_calibration_and_site_probe,
    plot_phase2_l0_shift,
)
from ecg_shift.models import (
    ECG_JEPA_MULTIBLOCK_FILENAME,
    ECG_JEPA_MULTIBLOCK_GDRIVE_ID,
    ECG_JEPA_MULTIBLOCK_SHA256,
    ECGJEPAForClassification,
    XResNet1D101,
    load_ecg_jepa_encoder,
    verify_checkpoint_sha256,
)
from ecg_shift.training import (
    CohortTensorBundle,
    LabelBudgetLedger,
    SourceTrainConfig,
    apply_adabn,
    load_cohort_shards_in_memory,
    predict_logits_and_embeddings,
    saerens_em_prior_shift,
    save_checkpoint_safetensors,
    train_source_classifier,
)

# Reuse verified PhysioNet archive staging helpers from Phase 1.
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from run_phase1_colab import (
    MIMIC_BASE_URL,
    _download_with_retry,
    _get_http_session,
    _retry_delay_seconds,
    stage_ecg_arrhythmia,
    stage_ptbxl,
)


def _download_ranged_file(url: str, dest: Path, *, n_parts: int = 12) -> Path:
    """Download a large file via parallel HTTP Range chunks with safe fallback."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = _get_http_session()

    total: int | None = None
    supports_ranges = False
    for attempt in range(4):
        try:
            head = session.head(url, timeout=30, allow_redirects=True)
            if head.status_code == 429 or head.status_code >= 500:
                time.sleep(
                    _retry_delay_seconds(attempt, head.headers.get("Retry-After"))
                )
                continue
            head.raise_for_status()
            total_raw = head.headers.get("Content-Length")
            if (
                total_raw
                and total_raw.isdigit()
                and "bytes" in head.headers.get("Accept-Ranges", "").lower()
            ):
                total = int(total_raw)
                supports_ranges = total > 0
            break
        except (requests.RequestException, http.client.HTTPException, OSError):
            if attempt == 3:
                return _download_with_retry(url, dest, timeout=180)
            time.sleep(_retry_delay_seconds(attempt, None))

    if not supports_ranges or total is None:
        return _download_with_retry(url, dest, timeout=180)

    chunk = (total + n_parts - 1) // n_parts
    ranges = [
        (i, i * chunk, min(total - 1, (i + 1) * chunk - 1))
        for i in range(n_parts)
        if i * chunk < total
    ]
    part_paths = [dest.parent / f".{dest.name}.part_{i:02d}" for i, _, _ in ranges]

    def _fetch(item: tuple[int, int, int]) -> tuple[int, Path]:
        idx, start, end = item
        expected = end - start + 1
        part = dest.parent / f".{dest.name}.part_{idx:02d}"
        local_sess = _get_http_session()
        for attempt in range(6):
            try:
                with local_sess.get(
                    url,
                    headers={"Range": f"bytes={start}-{end}"},
                    stream=True,
                    timeout=60,
                ) as resp:
                    if resp.status_code == 429 or resp.status_code >= 500:
                        if attempt == 5:
                            resp.raise_for_status()
                        time.sleep(
                            _retry_delay_seconds(
                                attempt, resp.headers.get("Retry-After")
                            )
                        )
                        continue
                    resp.raise_for_status()
                    if resp.status_code != 206:
                        raise RuntimeError(
                            f"Server ignored Range header (HTTP {resp.status_code})"
                        )
                    written = 0
                    with part.open("wb") as handle:
                        for buf in resp.iter_content(chunk_size=1024 * 1024):
                            if buf:
                                handle.write(buf)
                                written += len(buf)
                if written == expected:
                    return idx, part
                raise OSError(f"Short range read: {written} != {expected}")
            except (requests.RequestException, http.client.HTTPException, OSError) as e:
                if part.exists():
                    part.unlink()
                status = getattr(getattr(e, "response", None), "status_code", None)
                retryable = status is None or status == 429 or status >= 500
                if not retryable or attempt == 5:
                    raise
                time.sleep(_retry_delay_seconds(attempt, None))
        raise RuntimeError(f"Exhausted retries on range {idx}")

    tmp = dest.parent / f".{dest.name}.assembling"
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_parts) as pool:
            parts = sorted(pool.map(_fetch, ranges), key=lambda x: x[0])

        written_total = 0
        with tmp.open("wb") as out:
            for _, p in parts:
                with p.open("rb") as src:
                    while True:
                        buf = src.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
                        written_total += len(buf)
                p.unlink()
        if written_total != total:
            raise RuntimeError(f"Assembled size mismatch: {written_total} != {total}")
        os.replace(tmp, dest)
        return dest
    except RuntimeError:
        for p in [*part_paths, tmp]:
            if p.exists():
                p.unlink()
        return _download_with_retry(url, dest, timeout=180)
    except Exception:
        for p in [*part_paths, tmp]:
            if p.exists():
                p.unlink()
        raise


def ensure_stage_and_shards(stage_root: Path) -> tuple[Path, Path]:
    """Ensure PTB-XL, Chapman-Shaoxing, and Ningbo manifests and 250 Hz shards exist."""
    manifests_dir = stage_root / "manifests"
    shards_dir = stage_root / "shards"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    needed = [
        manifests_dir / "ptbxl_manifest.parquet",
        manifests_dir / "ptbxl_shard_index.parquet",
        manifests_dir / "chapman_shaoxing_manifest.parquet",
        manifests_dir / "chapman_shaoxing_shard_index.parquet",
        manifests_dir / "ningbo_manifest.parquet",
        manifests_dir / "ningbo_shard_index.parquet",
    ]
    if all(p.is_file() for p in needed):
        print("[Stage] Reusing existing local NVMe manifests and shards.", flush=True)
        return manifests_dir, shards_dir

    print(
        "[Stage] Downloading PTB-XL and ecg-arrhythmia archives to NVMe...", flush=True
    )
    ptbxl_root = stage_ptbxl(stage_root)
    arrh_root = stage_ecg_arrhythmia(stage_root)

    ptbxl_manifest = build_ptbxl_manifest(ptbxl_root / "ptbxl_database.csv")
    arrh_hea_paths = sorted((arrh_root / "WFDBRecords").rglob("*.hea"))
    arrh_items = [
        (
            str(p.relative_to(arrh_root).with_suffix("")),
            p.read_text(encoding="utf-8", errors="replace"),
        )
        for p in arrh_hea_paths
    ]
    corrupt: list[dict[str, str]] = []
    arrh_manifest = build_snomed_manifest_from_headers(arrh_items, corrupt_out=corrupt)
    if corrupt:
        print(
            f"[Stage] Excluded {len(corrupt)} corrupt upstream ecg-arrhythmia headers.",
            flush=True,
        )
    chap_manifest = arrh_manifest[
        arrh_manifest["cohort_subset"] == "chapman_shaoxing"
    ].reset_index(drop=True)
    ningbo_manifest = arrh_manifest[
        arrh_manifest["cohort_subset"] == "ningbo"
    ].reset_index(drop=True)

    ptbxl_manifest.to_parquet(manifests_dir / "ptbxl_manifest.parquet", index=False)
    chap_manifest.to_parquet(
        manifests_dir / "chapman_shaoxing_manifest.parquet", index=False
    )
    ningbo_manifest.to_parquet(manifests_dir / "ningbo_manifest.parquet", index=False)

    for prefix, df, root in [
        ("ptbxl", ptbxl_manifest, ptbxl_root),
        ("chapman_shaoxing", chap_manifest, arrh_root),
        ("ningbo", ningbo_manifest, arrh_root),
    ]:
        t0 = time.perf_counter()
        print(f"[Stage] Packing {prefix} ({len(df):,} records)...", flush=True)
        rec_pairs = [
            (str(r.record_id), root / str(r.rel_path))
            for r in df.itertuples(index=False)
        ]
        metas, idx_rows = pack_wfdb_records_to_shards(
            rec_pairs,
            shards_dir / prefix,
            prefix=prefix,
            shard_size=2048,
            dtype="float16",
            compressed=True,
        )
        pd.DataFrame(idx_rows).to_parquet(
            manifests_dir / f"{prefix}_shard_index.parquet", index=False
        )
        print(
            f"[Stage] Packed {prefix}: {len(metas)} shards in "
            f"{time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return manifests_dir, shards_dir


def stage_mimic_site_probe_signals(
    stage_root: Path,
    *,
    n_probe: int = 1000,
    seed: int = 42,
    max_workers: int = 12,
) -> np.ndarray:
    """Download deterministic MIMIC diagnostic slice for frozen 4-site probe only."""
    cache_path = stage_root / "shards" / f"mimic_probe_{n_probe}_seed{seed}.npy"
    if cache_path.is_file():
        cached = np.load(cache_path)
        if cached.shape == (n_probe, 8, 2500) and np.isfinite(cached).all():
            return cached

    # Reuse Phase 1 MIMIC-5000 directory if already staged on NVMe.
    phase1_mimic = stage_root / "raw" / "mimic_5000"
    mimic_dir = (
        phase1_mimic
        if (phase1_mimic / "record_list.csv").is_file()
        else (stage_root / "raw" / "mimic_probe")
    )
    mimic_dir.mkdir(parents=True, exist_ok=True)
    print(
        "[MIMIC Probe] Fetching record_list.csv for diagnostic site probe...",
        flush=True,
    )
    rl_path = _download_ranged_file(
        f"{MIMIC_BASE_URL}/record_list.csv", mimic_dir / "record_list.csv", n_parts=12
    )
    rl_df = pd.read_csv(rl_path)
    selected = select_mimic_5000_subjects(rl_df, n_subjects=5000, seed=seed)
    # Permute deterministically so we sample across all subject_id prefixes.
    rng = np.random.default_rng(seed + 100)
    perm_paths = selected["path"].astype(str).to_numpy()[rng.permutation(len(selected))]

    def _get_pair(rel_path: str) -> Path | None:
        hea_dst = mimic_dir / f"{rel_path}.hea"
        dat_dst = mimic_dir / f"{rel_path}.dat"
        try:
            _download_with_retry(f"{MIMIC_BASE_URL}/{rel_path}.hea", hea_dst)
            _download_with_retry(f"{MIMIC_BASE_URL}/{rel_path}.dat", dat_dst)
            return mimic_dir / rel_path
        except (RuntimeError, OSError, http.client.HTTPException):
            return None

    valid_sigs: list[np.ndarray] = []
    cursor = 0
    chunk_size = max(250, int(n_probe * 1.15))
    t0 = time.perf_counter()
    while len(valid_sigs) < n_probe and cursor < len(perm_paths):
        batch = perm_paths[cursor : cursor + chunk_size].tolist()
        cursor += len(batch)
        print(
            f"[MIMIC Probe] Fetching {len(batch)} records "
            f"(have {len(valid_sigs)}/{n_probe} QA-valid)...",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            wf_paths = list(pool.map(_get_pair, batch))
        for p in wf_paths:
            if p is None:
                continue
            try:
                rec = read_ecg_record(p, target_leads=INDEPENDENT_8_LEADS)
                qa = check_signal_quality(rec.signal, rec.lead_names)
                if not qa.is_valid:
                    continue
                rec_8 = to_independent_8_leads(rec, target_fs=250)
                if rec_8.signal.shape != (8, 2500):
                    continue
                sig_f16 = rec_8.signal.astype(np.float16)
                if np.isfinite(sig_f16).all():
                    valid_sigs.append(sig_f16)
            except (ValueError, OSError, RuntimeError):
                continue
            if len(valid_sigs) >= n_probe:
                break
        chunk_size = 250

    if len(valid_sigs) < n_probe:
        raise RuntimeError(
            f"Only {len(valid_sigs)} QA-valid MIMIC records available, needed {n_probe}"
        )
    arr = np.stack(valid_sigs[:n_probe], axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=cache_path.parent,
            prefix=f".{cache_path.stem}.",
            suffix=".tmp.npy",
            delete=False,
        ) as handle:
            tmp_npy = Path(handle.name)
            np.save(handle, arr)
        os.replace(tmp_npy, cache_path)
        tmp_npy = None
    finally:
        if tmp_npy is not None and tmp_npy.exists():
            tmp_npy.unlink()
    print(
        f"[MIMIC Probe] Cached {arr.shape} diagnostic signals in "
        f"{time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return arr


def ensure_ecg_jepa_checkpoint(stage_root: Path) -> Path:
    """Locate or download multiblock_epoch100.pth and verify SHA-256 upfront."""
    weights_dir = stage_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    target_path = weights_dir / ECG_JEPA_MULTIBLOCK_FILENAME

    # Check standard local NVMe and Drive cache locations before downloading.
    candidates = [
        target_path,
        stage_root / "checkpoints" / ECG_JEPA_MULTIBLOCK_FILENAME,
        Path("/content/drive/MyDrive/ecg-shift/weights") / ECG_JEPA_MULTIBLOCK_FILENAME,
    ]
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            try:
                verify_checkpoint_sha256(cand, ECG_JEPA_MULTIBLOCK_SHA256)
                print(f"[ECG-JEPA] Verified existing checkpoint at {cand}.", flush=True)
                return cand
            except ValueError as exc:
                print(
                    f"[ECG-JEPA] Discarding corrupt checkpoint at {cand}: {exc}",
                    flush=True,
                )
                if cand == target_path:
                    cand.unlink()

    url = f"https://drive.google.com/uc?id={ECG_JEPA_MULTIBLOCK_GDRIVE_ID}"
    tmp_path = weights_dir / f".{ECG_JEPA_MULTIBLOCK_FILENAME}.part"
    if tmp_path.exists():
        tmp_path.unlink()
    print(f"[ECG-JEPA] Downloading {ECG_JEPA_MULTIBLOCK_FILENAME}...", flush=True)
    try:
        subprocess.run(
            [sys.executable, "-m", "gdown", url, "-O", str(tmp_path)],
            check=True,
        )
        verify_checkpoint_sha256(tmp_path, ECG_JEPA_MULTIBLOCK_SHA256)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    print(f"[ECG-JEPA] Verified SHA-256 for {target_path}.", flush=True)
    return target_path


def train_linear_head_on_features(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    train_masks: np.ndarray,
    val_feats: np.ndarray,
    val_labels: np.ndarray,
    val_masks: np.ndarray,
    *,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: torch.device,
) -> tuple[nn.Linear, int, float]:
    """Train a linear classification head on frozen 768-d SSL features (PTB-XL 1-8)."""
    torch.manual_seed(seed)
    head = nn.Linear(train_feats.shape[1], len(PRIMARY_CLASSES)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ds = TensorDataset(
        torch.from_numpy(train_feats.astype(np.float32)),
        torch.from_numpy(train_labels.astype(np.float32)),
        torch.from_numpy(train_masks.astype(np.float32)),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)
    val_x = torch.from_numpy(val_feats.astype(np.float32)).to(device)

    best_auroc = -1.0
    best_ep = 0
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, epochs + 1):
        head.train()
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = (
                nn.functional.binary_cross_entropy_with_logits(
                    head(xb), yb, reduction="none"
                )
                * mb
            ).sum() / torch.clamp(mb.sum(), min=1.0)
            loss.backward()
            opt.step()
        sched.step()

        head.eval()
        with torch.inference_mode():
            val_logits = head(val_x).cpu().numpy()
        _, macro = compute_multilabel_metrics(
            val_labels, val_logits, class_names=PRIMARY_CLASSES, mask=(val_masks > 0.5)
        )
        auroc = float(macro["macro_auroc"])
        if math.isfinite(auroc) and auroc > best_auroc:
            best_auroc = auroc
            best_ep = ep
            best_state = {
                k: v.detach().cpu().clone() for k, v in head.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Linear probe training produced no finite validation AUROC")
    head.load_state_dict(best_state, strict=True)
    return head, best_ep, best_auroc


def _eval_and_record(
    *,
    model_name: str,
    rung: str,
    eval_cohort: str,
    bundle: CohortTensorBundle,
    logits: np.ndarray,
    summary_rows: list[dict[str, object]],
    per_class_rows: list[dict[str, object]],
) -> dict[str, float]:
    pc_df, macro = compute_multilabel_metrics(
        bundle.labels,
        logits,
        class_names=PRIMARY_CLASSES,
        mask=(bundle.masks > 0.5),
    )
    summary_rows.append(
        {
            "model": model_name,
            "rung": rung,
            "eval_cohort": eval_cohort,
            "n_records": len(bundle.record_ids),
            "n_active_classes": int(macro["n_active_classes"]),
            "macro_auroc": round(macro["macro_auroc"], 4),
            "macro_auprc": round(macro["macro_auprc"], 4),
            "macro_brier": round(macro["macro_brier"], 4),
            "macro_ece": round(macro["macro_ece"], 4),
            "macro_ace": round(macro["macro_ace"], 4),
            "macro_cal_intercept_citl": round(macro["macro_cal_intercept_citl"], 4),
            "macro_abs_cal_intercept_citl": round(
                macro["macro_abs_cal_intercept_citl"], 4
            ),
            "macro_cal_slope": round(macro["macro_cal_slope"], 4),
            "macro_abs_cal_slope_err": round(macro["macro_abs_cal_slope_err"], 4),
        }
    )
    for row in pc_df.to_dict(orient="records"):
        per_class_rows.append(
            {
                "model": model_name,
                "rung": rung,
                "eval_cohort": eval_cohort,
                **row,
            }
        )
    return macro


def _save_logits_parquet(
    out_path: Path,
    bundle: CohortTensorBundle,
    logits_by_tag: dict[str, np.ndarray],
) -> None:
    data: dict[str, object] = {
        "record_id": list(bundle.record_ids),
        "patient_id": list(bundle.patient_ids),
        "age_years": bundle.age_years,
        "af_or_afl": bundle.af_or_afl,
    }
    for c_idx, cls in enumerate(PRIMARY_CLASSES):
        data[f"y_{cls}"] = bundle.labels[:, c_idx]
        data[f"mask_{cls}"] = bundle.masks[:, c_idx]
    for tag, arr in logits_by_tag.items():
        for c_idx, cls in enumerate(PRIMARY_CLASSES):
            data[f"{tag}_logit_{cls}"] = arr[:, c_idx].astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_parquet(out_path, index=False)


def _select_unique_patient_probe_indices(
    patient_ids: tuple[str, ...],
    n_probe: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pick at most 1 record per unique patient so CV folds never leak patients."""
    first_idx_by_patient: dict[str, int] = {}
    for idx, pid in enumerate(patient_ids):
        first_idx_by_patient.setdefault(pid, idx)
    unique_indices = np.asarray(sorted(first_idx_by_patient.values()), dtype=np.int64)
    if unique_indices.size < n_probe:
        raise ValueError(
            f"Requested {n_probe} unique patients for site probe, "
            f"only {unique_indices.size} available"
        )
    return np.sort(rng.choice(unique_indices, size=n_probe, replace=False))


def _record_saerens_priors(
    em_rows: list[dict[str, object]],
    *,
    model_name: str,
    rung: str,
    eval_cohort: str,
    em_res: object,
) -> None:
    for c_idx, cls in enumerate(PRIMARY_CLASSES):
        em_rows.append(
            {
                "model": model_name,
                "rung": rung,
                "eval_cohort": eval_cohort,
                "class": cls,
                "source_prior": round(float(em_res.source_priors[c_idx]), 4),
                "est_target_prior": round(
                    float(em_res.estimated_target_priors[c_idx]), 4
                ),
                "n_iters": int(em_res.n_iters[c_idx]),
                "converged": bool(em_res.converged[c_idx]),
            }
        )


def _copy_if_persist(src: Path, persist_dir: Path | None, subdir: str) -> None:
    if persist_dir is None:
        return
    dst_dir = persist_dir / subdir
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / src.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ecg-shift Phase 2 on Colab GPU.")
    parser.add_argument(
        "--stage-root", type=Path, default=Path("/content/ecg_shift_stage")
    )
    parser.add_argument("--repo-root", type=Path, default=Path("/content/ecg-shift"))
    parser.add_argument("--persist-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--xresnet-epochs", type=int, default=25)
    parser.add_argument("--jepa-ft-epochs", type=int, default=10)
    parser.add_argument("--jepa-ft-batch-size", type=int, default=16)
    parser.add_argument("--jepa-ft-grad-accum", type=int, default=2)
    parser.add_argument("--probe-per-site", type=int, default=1000)
    args = parser.parse_args()

    t_start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 2 requires a CUDA GPU runtime (Colab T4/L4/H100).")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[GPU] {gpu_name} ({vram_gb:.1f} GiB VRAM)", flush=True)

    # Formal zero-budget ledgers ensuring L0/L1 read zero target labels.
    chap_ledger = LabelBudgetLedger(target_site="Chapman-Shaoxing", budget_n=0)
    ningbo_ledger = LabelBudgetLedger(target_site="Ningbo", budget_n=0)

    tables_dir = args.repo_root / "reports" / "tables"
    figures_dir = args.repo_root / "reports" / "figures"
    ckpt_out_dir = args.stage_root / "phase2_checkpoints"
    preds_out_dir = args.stage_root / "phase2_predictions"
    for d in (tables_dir, figures_dir, ckpt_out_dir, preds_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Verify ECG-JEPA checkpoint SHA-256 upfront before investing GPU training time.
    jepa_ckpt = ensure_ecg_jepa_checkpoint(args.stage_root)
    manifests_dir, shards_dir = ensure_stage_and_shards(args.stage_root)
    mimic_probe_sigs = stage_mimic_site_probe_signals(
        args.stage_root, n_probe=args.probe_per_site, seed=args.seed
    )

    print(
        "[Data] Loading packed 250 Hz 8-lead cohorts into RAM (float16)...", flush=True
    )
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
    chap_all = load_cohort_shards_in_memory(
        shards_dir / "chapman_shaoxing",
        manifests_dir / "chapman_shaoxing_shard_index.parquet",
        manifests_dir / "chapman_shaoxing_manifest.parquet",
    )
    ningbo_all = load_cohort_shards_in_memory(
        shards_dir / "ningbo",
        manifests_dir / "ningbo_shard_index.parquet",
        manifests_dir / "ningbo_manifest.parquet",
    )
    source_priors = (ptb_train.labels * ptb_train.masks).sum(axis=0) / np.maximum(
        ptb_train.masks.sum(axis=0), 1.0
    )
    print(
        f"[Data] PTB-XL train={len(ptb_train.record_ids)}, val={len(ptb_val.record_ids)}, "
        f"test={len(ptb_test.record_ids)} | Chapman={len(chap_all.record_ids)} | "
        f"Ningbo={len(ningbo_all.record_ids)}",
        flush=True,
    )
    print(
        "[Data] Source priors (PTB-XL folds 1-8):",
        {
            c: round(float(p), 4)
            for c, p in zip(PRIMARY_CLASSES, source_priors, strict=True)
        },
        flush=True,
    )

    # Balanced deterministic unique-patient indices for the 4-hospital site probe.
    rng = np.random.default_rng(args.seed)
    n_p = args.probe_per_site
    probe_idx_ptb = _select_unique_patient_probe_indices(ptb_test.patient_ids, n_p, rng)
    probe_idx_chap = _select_unique_patient_probe_indices(
        chap_all.patient_ids, n_p, rng
    )
    probe_idx_ning = _select_unique_patient_probe_indices(
        ningbo_all.patient_ids, n_p, rng
    )
    probe_site_labels = (
        ["PTB-XL"] * n_p
        + ["Chapman-Shaoxing"] * n_p
        + ["Ningbo"] * n_p
        + ["MIMIC-IV-ECG"] * n_p
    )

    summary_rows: list[dict[str, object]] = []
    per_class_rows: list[dict[str, object]] = []
    ckpt_rows: list[dict[str, object]] = []
    site_probe_rows: list[dict[str, object]] = []
    em_prior_rows: list[dict[str, object]] = []
    logits_store: dict[str, dict[str, np.ndarray]] = {
        "ptb_test": {},
        "chapman": {},
        "ningbo": {},
    }

    # ------------------------------------------------------------------
    # Model 1: Clean-room XResNet1D101 trained from scratch on PTB-XL
    # ------------------------------------------------------------------
    print(
        "\n=== [1/3] Training clean-room XResNet1D101 on PTB-XL folds 1-8 ===",
        flush=True,
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    xresnet = XResNet1D101(in_channels=8, num_classes=len(PRIMARY_CLASSES), dropout=0.1)
    xr_cfg = SourceTrainConfig(
        epochs=args.xresnet_epochs,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-2,
        warmup_epochs=1,
        seed=args.seed,
        num_workers=0,
    )
    t0 = time.perf_counter()
    xr_res = train_source_classifier(xresnet, ptb_train, ptb_val, xr_cfg, device=device)
    xr_secs = time.perf_counter() - t0
    xr_ckpt_file = ckpt_out_dir / "xresnet1d101_ptbxl.safetensors"
    xr_sha = save_checkpoint_safetensors(
        xresnet,
        xr_ckpt_file,
        metadata={"model": "xresnet1d101", "best_epoch": xr_res["best_epoch"]},
    )
    _copy_if_persist(xr_ckpt_file, args.persist_dir, "checkpoints")
    ckpt_rows.append(
        {
            "model": "xresnet1d101",
            "best_epoch": xr_res["best_epoch"],
            "val_macro_auroc": round(xr_res["best_val_auroc"], 4),
            "train_seconds": round(xr_secs, 1),
            "sha256": xr_sha,
        }
    )

    xr_ptb_logits, xr_ptb_emb = predict_logits_and_embeddings(
        xresnet, ptb_test.signals_f16, device=device, extract_embeddings=True
    )
    xr_chap_logits, xr_chap_emb = predict_logits_and_embeddings(
        xresnet, chap_all.signals_f16, device=device, extract_embeddings=True
    )
    xr_ning_logits, xr_ning_emb = predict_logits_and_embeddings(
        xresnet, ningbo_all.signals_f16, device=device, extract_embeddings=True
    )
    _, xr_mimic_emb = predict_logits_and_embeddings(
        xresnet, mimic_probe_sigs, device=device, extract_embeddings=True
    )
    assert xr_ptb_emb is not None and xr_chap_emb is not None
    assert xr_ning_emb is not None and xr_mimic_emb is not None

    xr_probe_emb = np.concatenate(
        [
            xr_ptb_emb[probe_idx_ptb],
            xr_chap_emb[probe_idx_chap],
            xr_ning_emb[probe_idx_ning],
            xr_mimic_emb,
        ],
        axis=0,
    )
    del xr_ptb_emb, xr_chap_emb, xr_ning_emb, xr_mimic_emb
    gc.collect()

    xr_probe = evaluate_site_probe(
        xr_probe_emb,
        probe_site_labels,
        representation="XResNet1D101 (PTB-XL)",
        seed=args.seed,
    )
    del xr_probe_emb
    site_probe_rows.append(
        {
            "representation": xr_probe.representation,
            "n_samples": xr_probe.n_samples,
            "accuracy": round(xr_probe.accuracy, 4),
            "macro_f1": round(xr_probe.macro_f1, 4),
            "macro_ovr_auroc": round(xr_probe.macro_ovr_auroc, 4),
            **{f"auroc_{k}": round(v, 4) for k, v in xr_probe.per_site_auroc.items()},
        }
    )

    logits_store["ptb_test"]["xresnet1d101_L0"] = xr_ptb_logits
    logits_store["chapman"]["xresnet1d101_L0"] = xr_chap_logits
    logits_store["ningbo"]["xresnet1d101_L0"] = xr_ning_logits

    _eval_and_record(
        model_name="xresnet1d101",
        rung="L0",
        eval_cohort="PTB-XL (test)",
        bundle=ptb_test,
        logits=xr_ptb_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )
    _eval_and_record(
        model_name="xresnet1d101",
        rung="L0",
        eval_cohort="Chapman-Shaoxing",
        bundle=chap_all,
        logits=xr_chap_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )
    _eval_and_record(
        model_name="xresnet1d101",
        rung="L0",
        eval_cohort="Ningbo (5-class)",
        bundle=ningbo_all,
        logits=xr_ning_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )

    # L1 for XResNet1D101: Saerens EM, AdaBN, and AdaBN + Saerens EM (zero target labels)
    xr_chap_em_res = saerens_em_prior_shift(xr_chap_logits, source_priors)
    xr_ning_em_res = saerens_em_prior_shift(xr_ning_logits, source_priors)
    _record_saerens_priors(
        em_prior_rows,
        model_name="xresnet1d101",
        rung="L1_saerens_em",
        eval_cohort="Chapman-Shaoxing",
        em_res=xr_chap_em_res,
    )
    _record_saerens_priors(
        em_prior_rows,
        model_name="xresnet1d101",
        rung="L1_saerens_em",
        eval_cohort="Ningbo (5-class)",
        em_res=xr_ning_em_res,
    )
    logits_store["chapman"]["xresnet1d101_L1_em"] = xr_chap_em_res.adjusted_logits
    logits_store["ningbo"]["xresnet1d101_L1_em"] = xr_ning_em_res.adjusted_logits
    _eval_and_record(
        model_name="xresnet1d101",
        rung="L1_saerens_em",
        eval_cohort="Chapman-Shaoxing",
        bundle=chap_all,
        logits=xr_chap_em_res.adjusted_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )
    _eval_and_record(
        model_name="xresnet1d101",
        rung="L1_saerens_em",
        eval_cohort="Ningbo (5-class)",
        bundle=ningbo_all,
        logits=xr_ning_em_res.adjusted_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )

    xr_adabn_chap = apply_adabn(
        xresnet, chap_all.signals_f16, device=device, seed=args.seed
    )
    xr_chap_adabn_logits, _ = predict_logits_and_embeddings(
        xr_adabn_chap, chap_all.signals_f16, device=device
    )
    xr_chap_adabn_em_res = saerens_em_prior_shift(xr_chap_adabn_logits, source_priors)
    _record_saerens_priors(
        em_prior_rows,
        model_name="xresnet1d101",
        rung="L1_adabn_em",
        eval_cohort="Chapman-Shaoxing",
        em_res=xr_chap_adabn_em_res,
    )
    logits_store["chapman"]["xresnet1d101_L1_adabn"] = xr_chap_adabn_logits
    logits_store["chapman"]["xresnet1d101_L1_adabn_em"] = (
        xr_chap_adabn_em_res.adjusted_logits
    )
    _eval_and_record(
        model_name="xresnet1d101",
        rung="L1_adabn",
        eval_cohort="Chapman-Shaoxing",
        bundle=chap_all,
        logits=xr_chap_adabn_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )
    _eval_and_record(
        model_name="xresnet1d101",
        rung="L1_adabn_em",
        eval_cohort="Chapman-Shaoxing",
        bundle=chap_all,
        logits=xr_chap_adabn_em_res.adjusted_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )

    xr_adabn_ning = apply_adabn(
        xresnet, ningbo_all.signals_f16, device=device, seed=args.seed
    )
    xr_ning_adabn_logits, _ = predict_logits_and_embeddings(
        xr_adabn_ning, ningbo_all.signals_f16, device=device
    )
    xr_ning_adabn_em_res = saerens_em_prior_shift(xr_ning_adabn_logits, source_priors)
    _record_saerens_priors(
        em_prior_rows,
        model_name="xresnet1d101",
        rung="L1_adabn_em",
        eval_cohort="Ningbo (5-class)",
        em_res=xr_ning_adabn_em_res,
    )
    logits_store["ningbo"]["xresnet1d101_L1_adabn"] = xr_ning_adabn_logits
    logits_store["ningbo"]["xresnet1d101_L1_adabn_em"] = (
        xr_ning_adabn_em_res.adjusted_logits
    )
    _eval_and_record(
        model_name="xresnet1d101",
        rung="L1_adabn",
        eval_cohort="Ningbo (5-class)",
        bundle=ningbo_all,
        logits=xr_ning_adabn_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )
    _eval_and_record(
        model_name="xresnet1d101",
        rung="L1_adabn_em",
        eval_cohort="Ningbo (5-class)",
        bundle=ningbo_all,
        logits=xr_ning_adabn_em_res.adjusted_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )

    del xresnet, xr_adabn_chap, xr_adabn_ning
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Model 2: ECG-JEPA Frozen SSL Feature Extraction + Linear Probe
    # ------------------------------------------------------------------
    print(
        "\n=== [2/3] Extracting frozen ECG-JEPA SSL features + Linear Probe ===",
        flush=True,
    )
    t0 = time.perf_counter()
    ssl_encoder = load_ecg_jepa_encoder(
        jepa_ckpt,
        map_location=device,
        expected_sha256=ECG_JEPA_MULTIBLOCK_SHA256,
    )
    ssl_model = ECGJEPAForClassification(
        ssl_encoder, num_classes=len(PRIMARY_CLASSES)
    ).to(device)

    _, ssl_tr_emb = predict_logits_and_embeddings(
        ssl_model,
        ptb_train.signals_f16,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    _, ssl_va_emb = predict_logits_and_embeddings(
        ssl_model,
        ptb_val.signals_f16,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    _, ssl_te_emb = predict_logits_and_embeddings(
        ssl_model,
        ptb_test.signals_f16,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    _, ssl_ch_emb = predict_logits_and_embeddings(
        ssl_model,
        chap_all.signals_f16,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    _, ssl_ni_emb = predict_logits_and_embeddings(
        ssl_model,
        ningbo_all.signals_f16,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    _, ssl_mi_emb = predict_logits_and_embeddings(
        ssl_model,
        mimic_probe_sigs,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    assert (
        ssl_tr_emb is not None
        and ssl_va_emb is not None
        and ssl_te_emb is not None
        and ssl_ch_emb is not None
        and ssl_ni_emb is not None
        and ssl_mi_emb is not None
    )

    lp_head, lp_ep, lp_val_auroc = train_linear_head_on_features(
        ssl_tr_emb,
        ptb_train.labels,
        ptb_train.masks,
        ssl_va_emb,
        ptb_val.labels,
        ptb_val.masks,
        epochs=30,
        seed=args.seed,
        device=device,
    )
    ssl_model.head.load_state_dict(lp_head.state_dict(), strict=True)
    lp_secs = time.perf_counter() - t0
    lp_ckpt_file = ckpt_out_dir / "ecg_jepa_lp_head_ptbxl.safetensors"
    lp_sha = save_checkpoint_safetensors(
        ssl_model.head,
        lp_ckpt_file,
        metadata={"model": "ecg_jepa_lp_head", "best_epoch": lp_ep},
    )
    _copy_if_persist(lp_ckpt_file, args.persist_dir, "checkpoints")
    ckpt_rows.append(
        {
            "model": "ecg_jepa_lp",
            "best_epoch": lp_ep,
            "val_macro_auroc": round(lp_val_auroc, 4),
            "train_seconds": round(lp_secs, 1),
            "sha256": lp_sha,
        }
    )

    lp_head.eval()
    with torch.inference_mode():
        lp_ptb_logits = lp_head(torch.from_numpy(ssl_te_emb).to(device)).cpu().numpy()
        lp_chap_logits = lp_head(torch.from_numpy(ssl_ch_emb).to(device)).cpu().numpy()
        lp_ning_logits = lp_head(torch.from_numpy(ssl_ni_emb).to(device)).cpu().numpy()

    ssl_probe_emb = np.concatenate(
        [
            ssl_te_emb[probe_idx_ptb],
            ssl_ch_emb[probe_idx_chap],
            ssl_ni_emb[probe_idx_ning],
            ssl_mi_emb,
        ],
        axis=0,
    )
    del ssl_tr_emb, ssl_va_emb, ssl_te_emb, ssl_ch_emb, ssl_ni_emb, ssl_mi_emb
    gc.collect()

    ssl_probe = evaluate_site_probe(
        ssl_probe_emb,
        probe_site_labels,
        representation="ECG-JEPA (SSL)",
        seed=args.seed,
    )
    del ssl_probe_emb
    site_probe_rows.append(
        {
            "representation": ssl_probe.representation,
            "n_samples": ssl_probe.n_samples,
            "accuracy": round(ssl_probe.accuracy, 4),
            "macro_f1": round(ssl_probe.macro_f1, 4),
            "macro_ovr_auroc": round(ssl_probe.macro_ovr_auroc, 4),
            **{f"auroc_{k}": round(v, 4) for k, v in ssl_probe.per_site_auroc.items()},
        }
    )

    logits_store["ptb_test"]["ecg_jepa_lp_L0"] = lp_ptb_logits
    logits_store["chapman"]["ecg_jepa_lp_L0"] = lp_chap_logits
    logits_store["ningbo"]["ecg_jepa_lp_L0"] = lp_ning_logits

    _eval_and_record(
        model_name="ecg_jepa_lp",
        rung="L0",
        eval_cohort="PTB-XL (test)",
        bundle=ptb_test,
        logits=lp_ptb_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )
    _eval_and_record(
        model_name="ecg_jepa_lp",
        rung="L0",
        eval_cohort="Chapman-Shaoxing",
        bundle=chap_all,
        logits=lp_chap_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )
    _eval_and_record(
        model_name="ecg_jepa_lp",
        rung="L0",
        eval_cohort="Ningbo (5-class)",
        bundle=ningbo_all,
        logits=lp_ning_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )

    lp_chap_em_res = saerens_em_prior_shift(lp_chap_logits, source_priors)
    lp_ning_em_res = saerens_em_prior_shift(lp_ning_logits, source_priors)
    _record_saerens_priors(
        em_prior_rows,
        model_name="ecg_jepa_lp",
        rung="L1_saerens_em",
        eval_cohort="Chapman-Shaoxing",
        em_res=lp_chap_em_res,
    )
    _record_saerens_priors(
        em_prior_rows,
        model_name="ecg_jepa_lp",
        rung="L1_saerens_em",
        eval_cohort="Ningbo (5-class)",
        em_res=lp_ning_em_res,
    )
    logits_store["chapman"]["ecg_jepa_lp_L1_em"] = lp_chap_em_res.adjusted_logits
    logits_store["ningbo"]["ecg_jepa_lp_L1_em"] = lp_ning_em_res.adjusted_logits
    _eval_and_record(
        model_name="ecg_jepa_lp",
        rung="L1_saerens_em",
        eval_cohort="Chapman-Shaoxing",
        bundle=chap_all,
        logits=lp_chap_em_res.adjusted_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )
    _eval_and_record(
        model_name="ecg_jepa_lp",
        rung="L1_saerens_em",
        eval_cohort="Ningbo (5-class)",
        bundle=ningbo_all,
        logits=lp_ning_em_res.adjusted_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )

    # ------------------------------------------------------------------
    # Model 3: ECG-JEPA Source Fine-Tuned on PTB-XL (also Arm S base)
    # ------------------------------------------------------------------
    print(
        "\n=== [3/3] Fine-tuning ECG-JEPA on PTB-XL folds 1-8 (Arm S base) ===",
        flush=True,
    )
    ft_cfg = SourceTrainConfig(
        epochs=args.jepa_ft_epochs,
        batch_size=args.jepa_ft_batch_size,
        grad_accum_steps=args.jepa_ft_grad_accum,
        lr=5e-4,
        encoder_lr=5e-5,
        weight_decay=1e-2,
        warmup_epochs=1,
        seed=args.seed,
        num_workers=0,
    )
    t0 = time.perf_counter()
    ft_res = train_source_classifier(
        ssl_model, ptb_train, ptb_val, ft_cfg, device=device
    )
    ft_secs = time.perf_counter() - t0
    ft_ckpt_file = ckpt_out_dir / "ecg_jepa_ft_ptbxl.safetensors"
    ft_sha = save_checkpoint_safetensors(
        ssl_model,
        ft_ckpt_file,
        metadata={"model": "ecg_jepa_ft", "best_epoch": ft_res["best_epoch"]},
    )
    _copy_if_persist(ft_ckpt_file, args.persist_dir, "checkpoints")
    ckpt_rows.append(
        {
            "model": "ecg_jepa_ft",
            "best_epoch": ft_res["best_epoch"],
            "val_macro_auroc": round(ft_res["best_val_auroc"], 4),
            "train_seconds": round(ft_secs, 1),
            "sha256": ft_sha,
        }
    )

    ft_ptb_logits, ft_ptb_emb = predict_logits_and_embeddings(
        ssl_model,
        ptb_test.signals_f16,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    ft_chap_logits, ft_chap_emb = predict_logits_and_embeddings(
        ssl_model,
        chap_all.signals_f16,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    ft_ning_logits, ft_ning_emb = predict_logits_and_embeddings(
        ssl_model,
        ningbo_all.signals_f16,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    _, ft_mimic_emb = predict_logits_and_embeddings(
        ssl_model,
        mimic_probe_sigs,
        batch_size=128,
        device=device,
        extract_embeddings=True,
    )
    assert ft_ptb_emb is not None and ft_chap_emb is not None
    assert ft_ning_emb is not None and ft_mimic_emb is not None

    ft_probe_emb = np.concatenate(
        [
            ft_ptb_emb[probe_idx_ptb],
            ft_chap_emb[probe_idx_chap],
            ft_ning_emb[probe_idx_ning],
            ft_mimic_emb,
        ],
        axis=0,
    )
    del ft_ptb_emb, ft_chap_emb, ft_ning_emb, ft_mimic_emb
    gc.collect()

    ft_probe = evaluate_site_probe(
        ft_probe_emb,
        probe_site_labels,
        representation="ECG-JEPA (PTB-XL FT)",
        seed=args.seed,
    )
    del ft_probe_emb
    site_probe_rows.append(
        {
            "representation": ft_probe.representation,
            "n_samples": ft_probe.n_samples,
            "accuracy": round(ft_probe.accuracy, 4),
            "macro_f1": round(ft_probe.macro_f1, 4),
            "macro_ovr_auroc": round(ft_probe.macro_ovr_auroc, 4),
            **{f"auroc_{k}": round(v, 4) for k, v in ft_probe.per_site_auroc.items()},
        }
    )

    logits_store["ptb_test"]["ecg_jepa_ft_L0"] = ft_ptb_logits
    logits_store["chapman"]["ecg_jepa_ft_L0"] = ft_chap_logits
    logits_store["ningbo"]["ecg_jepa_ft_L0"] = ft_ning_logits

    _eval_and_record(
        model_name="ecg_jepa_ft",
        rung="L0",
        eval_cohort="PTB-XL (test)",
        bundle=ptb_test,
        logits=ft_ptb_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )
    _eval_and_record(
        model_name="ecg_jepa_ft",
        rung="L0",
        eval_cohort="Chapman-Shaoxing",
        bundle=chap_all,
        logits=ft_chap_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )
    _eval_and_record(
        model_name="ecg_jepa_ft",
        rung="L0",
        eval_cohort="Ningbo (5-class)",
        bundle=ningbo_all,
        logits=ft_ning_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )

    ft_chap_em_res = saerens_em_prior_shift(ft_chap_logits, source_priors)
    ft_ning_em_res = saerens_em_prior_shift(ft_ning_logits, source_priors)
    _record_saerens_priors(
        em_prior_rows,
        model_name="ecg_jepa_ft",
        rung="L1_saerens_em",
        eval_cohort="Chapman-Shaoxing",
        em_res=ft_chap_em_res,
    )
    _record_saerens_priors(
        em_prior_rows,
        model_name="ecg_jepa_ft",
        rung="L1_saerens_em",
        eval_cohort="Ningbo (5-class)",
        em_res=ft_ning_em_res,
    )
    logits_store["chapman"]["ecg_jepa_ft_L1_em"] = ft_chap_em_res.adjusted_logits
    logits_store["ningbo"]["ecg_jepa_ft_L1_em"] = ft_ning_em_res.adjusted_logits
    _eval_and_record(
        model_name="ecg_jepa_ft",
        rung="L1_saerens_em",
        eval_cohort="Chapman-Shaoxing",
        bundle=chap_all,
        logits=ft_chap_em_res.adjusted_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )
    _eval_and_record(
        model_name="ecg_jepa_ft",
        rung="L1_saerens_em",
        eval_cohort="Ningbo (5-class)",
        bundle=ningbo_all,
        logits=ft_ning_em_res.adjusted_logits,
        summary_rows=summary_rows,
        per_class_rows=per_class_rows,
    )

    # ------------------------------------------------------------------
    # Sensitivity 1: Ningbo AF_or_AFL composite endpoint (AF logit vs AFL label)
    # ------------------------------------------------------------------
    af_idx = PRIMARY_CLASSES.index("AF")
    ningbo_af_afl_rows: list[dict[str, object]] = []
    for m_name, key in [
        ("xresnet1d101", "xresnet1d101_L0"),
        ("ecg_jepa_lp", "ecg_jepa_lp_L0"),
        ("ecg_jepa_ft", "ecg_jepa_ft_L0"),
    ]:
        y_comp = ningbo_all.af_or_afl[:, None]
        z_af = logits_store["ningbo"][key][:, af_idx : af_idx + 1]
        pc_comp, _ = compute_multilabel_metrics(
            y_comp, z_af, class_names=("af_or_afl",)
        )
        r = pc_comp.iloc[0].to_dict()
        ningbo_af_afl_rows.append(
            {
                "model": m_name,
                "n_valid": int(r["n_valid"]),
                "n_pos": int(r["n_pos"]),
                "auroc": round(float(r["auroc"]), 4),
                "auprc": round(float(r["auprc"]), 4),
                "brier": round(float(r["brier"]), 4),
                "ece": round(float(r["ece"]), 4),
                "cal_intercept_citl": round(float(r["cal_intercept_citl"]), 4),
                "cal_slope": round(float(r["cal_slope"]), 4),
            }
        )

    # ------------------------------------------------------------------
    # Sensitivity 2: Adult-only (age >= 18) on Chapman-Shaoxing and Ningbo
    # ------------------------------------------------------------------
    age18_rows: list[dict[str, object]] = []
    for cohort_label, store_key, bundle in [
        ("Chapman-Shaoxing", "chapman", chap_all),
        ("Ningbo (5-class)", "ningbo", ningbo_all),
    ]:
        adult_mask = np.isfinite(bundle.age_years) & (bundle.age_years >= 18.0)
        for m_name, key in [
            ("xresnet1d101", "xresnet1d101_L0"),
            ("ecg_jepa_lp", "ecg_jepa_lp_L0"),
            ("ecg_jepa_ft", "ecg_jepa_ft_L0"),
        ]:
            _, m_all = compute_multilabel_metrics(
                bundle.labels,
                logits_store[store_key][key],
                class_names=PRIMARY_CLASSES,
                mask=(bundle.masks > 0.5),
            )
            _, m_adult = compute_multilabel_metrics(
                bundle.labels[adult_mask],
                logits_store[store_key][key][adult_mask],
                class_names=PRIMARY_CLASSES,
                mask=(bundle.masks[adult_mask] > 0.5),
            )
            age18_rows.append(
                {
                    "eval_cohort": cohort_label,
                    "model": m_name,
                    "n_all": len(bundle.record_ids),
                    "n_adult": int(np.sum(adult_mask)),
                    "macro_auroc_all": round(m_all["macro_auroc"], 4),
                    "macro_auroc_adult18": round(m_adult["macro_auroc"], 4),
                    "delta_auroc": round(
                        m_adult["macro_auroc"] - m_all["macro_auroc"], 4
                    ),
                }
            )

    # ------------------------------------------------------------------
    # Paired Bootstrap Deltas (B = 1000, patient-clustered on PTB-XL)
    # ------------------------------------------------------------------
    print("\n=== Running paired bootstrap comparisons (B=1000) ===", flush=True)
    boot_rows: list[dict[str, object]] = []
    boot_specs = [
        (
            "PTB-XL (test)",
            ptb_test,
            "ptb_test",
            "xresnet1d101_L0",
            "ecg_jepa_ft_L0",
            "macro_auroc",
            ptb_test.patient_ids,
        ),
        (
            "Chapman-Shaoxing",
            chap_all,
            "chapman",
            "xresnet1d101_L0",
            "ecg_jepa_ft_L0",
            "macro_auroc",
            None,
        ),
        (
            "Chapman-Shaoxing",
            chap_all,
            "chapman",
            "ecg_jepa_lp_L0",
            "ecg_jepa_ft_L0",
            "macro_auroc",
            None,
        ),
        (
            "Chapman-Shaoxing",
            chap_all,
            "chapman",
            "xresnet1d101_L0",
            "xresnet1d101_L1_adabn",
            "macro_auroc",
            None,
        ),
        (
            "Chapman-Shaoxing",
            chap_all,
            "chapman",
            "ecg_jepa_ft_L0",
            "ecg_jepa_ft_L1_em",
            "macro_brier",
            None,
        ),
        (
            "Chapman-Shaoxing",
            chap_all,
            "chapman",
            "xresnet1d101_L0",
            "xresnet1d101_L1_adabn_em",
            "macro_brier",
            None,
        ),
        (
            "Ningbo (5-class)",
            ningbo_all,
            "ningbo",
            "xresnet1d101_L0",
            "ecg_jepa_ft_L0",
            "macro_auroc",
            None,
        ),
    ]
    for cohort_name, bundle, skey, a_key, b_key, metric_name, grp in boot_specs:
        res = paired_bootstrap_delta(
            bundle.labels,
            logits_store[skey][a_key],
            logits_store[skey][b_key],
            metric=metric_name,
            class_names=PRIMARY_CLASSES,
            mask=(bundle.masks > 0.5),
            groups=grp,
            n_boot=1000,
            seed=args.seed,
        )
        boot_rows.append(
            {
                "eval_cohort": cohort_name,
                "model_a": a_key,
                "model_b": b_key,
                **asdict(res),
            }
        )

    # Save per-record logits for offline Phase 3/5 analysis
    for fname, bundle, skey in [
        ("ptbxl_test_logits.parquet", ptb_test, "ptb_test"),
        ("chapman_logits.parquet", chap_all, "chapman"),
        ("ningbo_logits.parquet", ningbo_all, "ningbo"),
    ]:
        p_out = preds_out_dir / fname
        _save_logits_parquet(p_out, bundle, logits_store[skey])
        _copy_if_persist(p_out, args.persist_dir, "predictions")

    # Enforce zero target labels spent during Phase 2 L0/L1.
    if chap_ledger.n_spent != 0 or ningbo_ledger.n_spent != 0:
        raise RuntimeError("Non-zero target label expenditure detected in L0/L1 run")

    # Write all tables & figures
    outputs = {
        "phase2_summary": pd.DataFrame(summary_rows),
        "phase2_per_class": pd.DataFrame(per_class_rows),
        "phase2_checkpoints": pd.DataFrame(ckpt_rows),
        "phase2_site_probe": pd.DataFrame(site_probe_rows),
        "phase2_saerens_em_priors": pd.DataFrame(em_prior_rows),
        "phase2_ningbo_af_or_afl": pd.DataFrame(ningbo_af_afl_rows),
        "phase2_age18_sensitivity": pd.DataFrame(age18_rows),
        "phase2_bootstrap_deltas": pd.DataFrame(boot_rows),
    }
    for stem, df in outputs.items():
        csv_p = tables_dir / f"{stem}.csv"
        md_p = tables_dir / f"{stem}.md"
        df.to_csv(csv_p, index=False)
        md_p.write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
        _copy_if_persist(csv_p, args.persist_dir, "tables")
        _copy_if_persist(md_p, args.persist_dir, "tables")

    fig1 = plot_phase2_l0_shift(
        outputs["phase2_summary"],
        outputs["phase2_per_class"],
        figures_dir / "phase2_l0_shift.png",
    )
    fig2 = plot_phase2_calibration_and_site_probe(
        outputs["phase2_summary"],
        outputs["phase2_site_probe"],
        figures_dir / "phase2_calibration_and_site_probe.png",
    )
    _copy_if_persist(fig1, args.persist_dir, "figures")
    _copy_if_persist(fig2, args.persist_dir, "figures")

    print("\n=== PHASE 2 SUMMARY ===", flush=True)
    print(outputs["phase2_summary"].to_string(index=False), flush=True)
    print("\n=== SITE PROBE (4 HOSPITALS) ===", flush=True)
    print(outputs["phase2_site_probe"].to_string(index=False), flush=True)
    print("\n=== NINGBO AF_OR_AFL SENSITIVITY ===", flush=True)
    print(outputs["phase2_ningbo_af_or_afl"].to_string(index=False), flush=True)
    print("\n=== BOOTSTRAP DELTAS (B=1000) ===", flush=True)
    print(outputs["phase2_bootstrap_deltas"].to_string(index=False), flush=True)
    print(f"\n[Phase 2] ALL DONE in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
