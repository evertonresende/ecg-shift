"""Source-domain training, inference, AdaBN (L1), and safetensors persistence.

All PyTorch imports are lazy so the local CPU VPS environment remains light
without installing torch or CUDA.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ecg_shift.constants import (
    DEFAULT_SAMPLING_RATE_HZ,
    INDEPENDENT_8_LEADS,
    PRIMARY_CLASSES,
)
from ecg_shift.data.shards import read_packed_shard
from ecg_shift.evaluation.metrics import compute_multilabel_metrics
from ecg_shift.training.calibration import LockedCohortAccessError

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment,misc]
    _TORCH_AVAILABLE = False


@dataclass(frozen=True)
class SourceTrainConfig:
    """Hyperparameters for source-domain PTB-XL multi-label training."""

    epochs: int = 20
    batch_size: int = 64
    grad_accum_steps: int = 1
    lr: float = 1e-3
    encoder_lr: float | None = None
    weight_decay: float = 1e-2
    warmup_epochs: int = 1
    grad_clip_norm: float = 1.0
    seed: int = 42
    use_amp: bool = True
    num_workers: int = 0
    freeze_encoder: bool = False

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(
                f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}"
            )
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.encoder_lr is not None and self.encoder_lr <= 0.0:
            raise ValueError(f"encoder_lr must be > 0, got {self.encoder_lr}")
        if self.warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {self.warmup_epochs}")


@dataclass(frozen=True)
class CohortTensorBundle:
    """Aligned 250 Hz 8-lead physical mV signals and canonical multi-label targets."""

    site: str
    split: str
    record_ids: tuple[str, ...]
    patient_ids: tuple[str, ...]
    signals_f16: np.ndarray
    labels: np.ndarray
    masks: np.ndarray
    age_years: np.ndarray
    af_or_afl: np.ndarray


def _require_torch(symbol: str) -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError(
            f"PyTorch is required for {symbol}. "
            "Install the ml extra on a GPU machine: uv pip install -e '.[ml]'"
        )


def load_cohort_shards_in_memory(
    shards_dir: str | Path,
    shard_index_path: str | Path,
    manifest_path: str | Path,
    *,
    split: str | None = None,
    min_age: float | None = None,
    allow_locked_g12ec: bool = False,
    shard_hashes: Mapping[str, str] | None = None,
) -> CohortTensorBundle:
    """Load QA-valid packed shards aligned strictly by record_id with manifest."""
    sdir = Path(shards_dir)
    idx_df = pd.read_parquet(shard_index_path)
    man_df = pd.read_parquet(manifest_path)

    if not allow_locked_g12ec:
        sites_lc = {str(s).casefold() for s in man_df["site"].dropna().unique()}
        splits_lc = {str(s).casefold() for s in man_df["split"].dropna().unique()}
        if any("g12ec" in s or "georgia" in s for s in sites_lc) or (
            "locked_test" in splits_lc
        ):
            raise LockedCohortAccessError(
                "Refusing to load locked G12EC shards without allow_locked_g12ec=True."
            )

    if split is not None:
        man_df = man_df[man_df["split"] == split].copy()
    if min_age is not None:
        man_df = man_df[man_df["age_years"].notna() & (man_df["age_years"] >= min_age)]

    valid_idx = idx_df[idx_df["signal_valid"]].copy()
    idx_cols = ["record_id", "shard_file", "shard_row"]
    if "shard_sha256" in valid_idx.columns:
        idx_cols.append("shard_sha256")
    merged = man_df.merge(
        valid_idx[idx_cols],
        on="record_id",
        how="inner",
    )
    if merged.empty:
        raise ValueError(
            f"No aligned QA-valid records found for split={split!r}, min_age={min_age}"
        )

    merged = merged.sort_values(
        by=["shard_file", "shard_row"], kind="mergesort"
    ).reset_index(drop=True)

    signal_chunks: list[np.ndarray] = []
    aligned_rows: list[pd.DataFrame] = []
    for shard_file, group in merged.groupby("shard_file", sort=True):
        shard_key = str(shard_file)
        shard_path = sdir / shard_key
        expected_sha: str | None = None
        if shard_hashes is not None and shard_key in shard_hashes:
            expected_sha = str(shard_hashes[shard_key])
        elif "shard_sha256" in group.columns:
            sha_vals = group["shard_sha256"].dropna().astype(str).unique().tolist()
            if len(sha_vals) > 1:
                raise ValueError(f"Inconsistent shard_sha256 entries for {shard_key}")
            if len(sha_vals) == 1 and sha_vals[0]:
                expected_sha = sha_vals[0]
        sig_arr, shard_rids, meta = read_packed_shard(
            shard_path,
            as_float32=False,
            expected_leads=INDEPENDENT_8_LEADS,
            expected_sha256=expected_sha,
        )
        if int(meta["fs"]) != DEFAULT_SAMPLING_RATE_HZ:
            raise ValueError(
                f"Shard {shard_file} has fs={meta['fs']}, expected "
                f"{DEFAULT_SAMPLING_RATE_HZ} Hz"
            )
        rows = group["shard_row"].to_numpy(dtype=np.int64)
        expected_rids = group["record_id"].astype(str).tolist()
        actual_rids = [shard_rids[int(r)] for r in rows]
        if actual_rids != expected_rids:
            raise ValueError(f"Record ID alignment mismatch inside shard {shard_file}")
        signal_chunks.append(np.ascontiguousarray(sig_arr[rows], dtype=np.float16))
        aligned_rows.append(group)

    ordered_df = pd.concat(aligned_rows, ignore_index=True)
    signals_f16 = np.concatenate(signal_chunks, axis=0)

    n = len(ordered_df)
    n_classes = len(PRIMARY_CLASSES)
    labels = np.zeros((n, n_classes), dtype=np.float32)
    masks = np.zeros((n, n_classes), dtype=np.float32)
    for c_idx, cls in enumerate(PRIMARY_CLASSES):
        raw_vals = pd.to_numeric(ordered_df[cls], errors="coerce").to_numpy(
            dtype=np.float32
        )
        raw_mask = ordered_df[f"mask_{cls}"].to_numpy(dtype=np.float32)
        valid_c = np.isfinite(raw_vals) & (raw_mask > 0.5)
        labels[:, c_idx] = np.where(valid_c, raw_vals, 0.0)
        masks[:, c_idx] = valid_c.astype(np.float32)

    age_years = pd.to_numeric(ordered_df["age_years"], errors="coerce").to_numpy(
        dtype=np.float32
    )
    af_or_afl = ordered_df["af_or_afl"].to_numpy(dtype=np.float32)
    site_name = str(ordered_df["site"].iloc[0])
    split_name = split if split is not None else str(ordered_df["split"].iloc[0])
    record_ids = tuple(ordered_df["record_id"].astype(str).tolist())
    patient_ids = (
        tuple(ordered_df["patient_id"].astype(str).tolist())
        if "patient_id" in ordered_df.columns
        else record_ids
    )
    return CohortTensorBundle(
        site=site_name,
        split=split_name,
        record_ids=record_ids,
        patient_ids=patient_ids,
        signals_f16=signals_f16,
        labels=labels,
        masks=masks,
        age_years=age_years,
        af_or_afl=af_or_afl,
    )


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    if _TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


if _TORCH_AVAILABLE:

    class ArrayECGDataset(Dataset):
        """In-memory float16 ECG dataset yielding float32 physical mV tensors."""

        def __init__(
            self,
            signals_f16: np.ndarray,
            labels: np.ndarray | None = None,
            masks: np.ndarray | None = None,
        ) -> None:
            self.signals_f16 = signals_f16
            self.labels = labels
            self.masks = masks

        def __len__(self) -> int:
            return int(self.signals_f16.shape[0])

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
            x = torch.from_numpy(np.asarray(self.signals_f16[idx], dtype=np.float32))
            if self.labels is None:
                return (x,)
            y = torch.from_numpy(np.asarray(self.labels[idx], dtype=np.float32))
            m = (
                torch.from_numpy(np.asarray(self.masks[idx], dtype=np.float32))
                if self.masks is not None
                else torch.ones_like(y)
            )
            return x, y, m

    def _masked_bce_loss(
        logits: torch.Tensor,
        targets: torch.Tensor,
        masks: torch.Tensor,
    ) -> torch.Tensor:
        raw = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        denom = torch.clamp(masks.sum(), min=1.0)
        return (raw * masks).sum() / denom

    def _build_optimizer(
        model: nn.Module,
        config: SourceTrainConfig,
    ) -> torch.optim.Optimizer:
        has_enc_head = hasattr(model, "encoder") and hasattr(model, "head")
        if (
            config.freeze_encoder or config.encoder_lr is not None
        ) and not has_enc_head:
            raise ValueError(
                "freeze_encoder=True or encoder_lr requires a model exposing "
                "both .encoder and .head attributes"
            )

        if config.freeze_encoder:
            for p in model.encoder.parameters():
                p.requires_grad = False
            for p in model.head.parameters():
                p.requires_grad = True
            return torch.optim.AdamW(
                model.head.parameters(),
                lr=config.lr,
                weight_decay=config.weight_decay,
            )

        if config.encoder_lr is not None:
            enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
            head_params = [p for p in model.head.parameters() if p.requires_grad]
            groups = [
                {"params": enc_params, "lr": config.encoder_lr},
                {"params": head_params, "lr": config.lr},
            ]
            return torch.optim.AdamW(groups, weight_decay=config.weight_decay)

        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(
            params,
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

    @torch.inference_mode()
    def predict_logits_and_embeddings(
        model: nn.Module,
        signals_f16: np.ndarray,
        *,
        batch_size: int = 128,
        device: str | torch.device = "cuda",
        use_amp: bool = True,
        extract_embeddings: bool = False,
        num_workers: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Run batched inference returning float32 logits and optional embeddings."""
        dev = torch.device(device)
        amp_enabled = use_amp and dev.type == "cuda"
        model.eval()
        ds = ArrayECGDataset(signals_f16)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(dev.type == "cuda"),
        )
        logit_chunks: list[np.ndarray] = []
        emb_chunks: list[np.ndarray] = []
        for (x_batch,) in loader:
            x_dev = x_batch.to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
                if extract_embeddings:
                    feats = model.extract_features(x_dev)
                    logits = model.head(feats)
                    emb_chunks.append(feats.float().cpu().numpy())
                else:
                    logits = model(x_dev)
            logit_chunks.append(logits.float().cpu().numpy())

        all_logits = np.concatenate(logit_chunks, axis=0)
        all_embs = np.concatenate(emb_chunks, axis=0) if extract_embeddings else None
        return all_logits, all_embs

    def train_source_classifier(
        model: nn.Module,
        train_bundle: CohortTensorBundle,
        val_bundle: CohortTensorBundle,
        config: SourceTrainConfig,
        *,
        device: str | torch.device = "cuda",
    ) -> dict[str, Any]:
        """Train on source folds (PTB-XL 1-8) and select best checkpoint on fold 9."""
        _seed_everything(config.seed)
        dev = torch.device(device)
        amp_enabled = config.use_amp and dev.type == "cuda"
        model = model.to(dev)
        optimizer = _build_optimizer(model, config)

        train_ds = ArrayECGDataset(
            train_bundle.signals_f16, train_bundle.labels, train_bundle.masks
        )
        gen = torch.Generator().manual_seed(config.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=config.num_workers,
            pin_memory=(dev.type == "cuda"),
            generator=gen,
        )

        accum = config.grad_accum_steps
        opt_steps_per_epoch = max(1, math.ceil(len(train_loader) / accum))
        total_steps = max(1, config.epochs * opt_steps_per_epoch)
        warmup_steps = config.warmup_epochs * opt_steps_per_epoch
        scaler = torch.amp.GradScaler(dev.type, enabled=amp_enabled)
        base_lrs = [float(g["lr"]) for g in optimizer.param_groups]

        best_val_auroc = -1.0
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        history: list[dict[str, float]] = []
        global_step = 0

        for epoch in range(1, config.epochs + 1):
            model.train()
            if config.freeze_encoder and hasattr(model, "encoder"):
                model.encoder.eval()

            running_loss = 0.0
            n_batches = 0
            optimizer.zero_grad(set_to_none=True)
            n_loader = len(train_loader)
            for batch_idx, (x_batch, y_batch, m_batch) in enumerate(train_loader, 1):
                x_dev = x_batch.to(dev, non_blocking=True)
                y_dev = y_batch.to(dev, non_blocking=True)
                m_dev = m_batch.to(dev, non_blocking=True)

                with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
                    logits = model(x_dev)
                    loss = _masked_bce_loss(logits, y_dev, m_dev)

                step_now = (batch_idx % accum == 0) or (batch_idx == n_loader)
                win_start = ((batch_idx - 1) // accum) * accum + 1
                in_window = min(accum, n_loader - win_start + 1)
                scaled_loss = loss / float(in_window)
                scaler.scale(scaled_loss).backward()

                if step_now:
                    mult = _cosine_lr_multiplier(global_step, total_steps, warmup_steps)
                    for group, base_lr in zip(
                        optimizer.param_groups, base_lrs, strict=True
                    ):
                        group["lr"] = base_lr * mult
                    if config.grad_clip_norm > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad],
                            config.grad_clip_norm,
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                running_loss += float(loss.detach().cpu().item())
                n_batches += 1

            # Free gradient buffers before validation inference.
            optimizer.zero_grad(set_to_none=True)
            train_loss = running_loss / max(1, n_batches)
            val_logits, _ = predict_logits_and_embeddings(
                model,
                val_bundle.signals_f16,
                batch_size=max(64, config.batch_size),
                device=dev,
                use_amp=config.use_amp,
                num_workers=config.num_workers,
            )
            _, val_macro = compute_multilabel_metrics(
                val_bundle.labels,
                val_logits,
                class_names=PRIMARY_CLASSES,
                mask=(val_bundle.masks > 0.5),
            )
            val_auroc = float(val_macro["macro_auroc"])
            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": train_loss,
                    "val_macro_auroc": val_auroc,
                    "val_macro_auprc": float(val_macro["macro_auprc"]),
                    "val_macro_brier": float(val_macro["macro_brier"]),
                    "val_macro_ece": float(val_macro["macro_ece"]),
                }
            )
            if math.isfinite(val_auroc) and val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                best_epoch = epoch
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            print(
                f"  Epoch {epoch:02d}/{config.epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_auroc={val_auroc:.4f} "
                f"(best={best_val_auroc:.4f} @ ep {best_epoch})",
                flush=True,
            )

        if best_state is None:
            raise RuntimeError("Training did not produce a finite validation AUROC")
        model.load_state_dict(best_state, strict=True)
        return {
            "best_epoch": best_epoch,
            "best_val_auroc": best_val_auroc,
            "history": pd.DataFrame(history),
            "config": asdict(config),
        }

    @torch.no_grad()
    def apply_adabn(
        model: nn.Module,
        unlabeled_signals_f16: np.ndarray,
        *,
        batch_size: int = 128,
        device: str | torch.device = "cuda",
        use_amp: bool = True,
        num_workers: int = 0,
        seed: int = 42,
    ) -> nn.Module:
        """Apply label-free AdaBN (L1) by recomputing BatchNorm stats on target.

        Uses shuffled full batches (``drop_last=True`` when ``N >= batch_size``)
        under cumulative moving average (``momentum=None``) so short tail batches
        cannot distort BatchNorm statistics, while keeping Dropout in eval mode
        and restoring original BN momentum before returning.
        """
        dev = torch.device(device)
        amp_enabled = use_amp and dev.type == "cuda"
        adapted = copy.deepcopy(model).to(dev)
        adapted.eval()

        saved_momentum: list[tuple[nn.modules.batchnorm._BatchNorm, float | None]] = []
        for module in adapted.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                saved_momentum.append((module, module.momentum))
                module.reset_running_stats()
                module.momentum = None
                module.train()

        if not saved_momentum:
            raise ValueError("apply_adabn requires a model with BatchNorm layers")

        ds = ArrayECGDataset(unlabeled_signals_f16)
        if len(ds) < 2:
            raise ValueError(
                f"apply_adabn requires at least 2 unlabeled records, got {len(ds)}"
            )
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            ds,
            batch_size=min(batch_size, len(ds)),
            shuffle=True,
            drop_last=(len(ds) >= batch_size),
            num_workers=num_workers,
            pin_memory=(dev.type == "cuda"),
            generator=gen,
        )
        try:
            for (x_batch,) in loader:
                x_dev = x_batch.to(dev, non_blocking=True)
                with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
                    _ = adapted(x_dev)
        finally:
            for module, orig_mom in saved_momentum:
                module.momentum = orig_mom
            adapted.eval()
        return adapted

    def save_checkpoint_safetensors(
        model: nn.Module,
        output_path: str | Path,
        *,
        metadata: dict[str, object] | None = None,
    ) -> str:
        """Atomically save weights as safetensors and return its SHA-256 digest."""
        from safetensors.torch import save_file

        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
        }
        str_meta = (
            {
                k: json.dumps(v) if not isinstance(v, str) else v
                for k, v in metadata.items()
            }
            if metadata
            else {}
        )
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=dst.parent,
                prefix=f".{dst.stem}.",
                suffix=".tmp.safetensors",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
            save_file(tensors, str(tmp_path), metadata=str_meta)
            os.replace(tmp_path, dst)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()

        digest = hashlib.sha256()
        with dst.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

else:

    class ArrayECGDataset:  # type: ignore[no-redef]
        """CPU placeholder when PyTorch is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            _require_torch("ArrayECGDataset")

    def predict_logits_and_embeddings(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("predict_logits_and_embeddings")

    def train_source_classifier(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("train_source_classifier")

    def apply_adabn(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("apply_adabn")

    def save_checkpoint_safetensors(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("save_checkpoint_safetensors")


__all__ = [
    "ArrayECGDataset",
    "CohortTensorBundle",
    "SourceTrainConfig",
    "apply_adabn",
    "load_cohort_shards_in_memory",
    "predict_logits_and_embeddings",
    "save_checkpoint_safetensors",
    "train_source_classifier",
]
