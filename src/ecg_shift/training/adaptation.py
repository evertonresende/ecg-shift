"""Phase 3 label-budgeted target adaptation rungs (L2 BCTS, L3 Linear, L4 LoRA, L5 FT).

Enforces strict label accounting (AGENTS.md Rule 2): every target label read
during supervised adaptation or calibration is registered in a
``LabelBudgetLedger`` and strictly disjoint from evaluation records, with zero
hidden target validation splits for early stopping.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ecg_shift.models.ecg_jepa import (
    ECG_JEPA_LORA_ATTN_TARGETS,
    apply_ecg_jepa_lora,
    merge_lora_fp32,
)
from ecg_shift.training.calibration import (
    BCTSParameters,
    LabelBudgetLedger,
    PairedTargetDraw,
    apply_bcts,
    fit_bcts,
)
from ecg_shift.training.source_trainer import (
    ArrayECGDataset,
    CohortTensorBundle,
    _cosine_lr_multiplier,
    _seed_everything,
    predict_logits_and_embeddings,
)

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


LoRAArm = Literal["S", "B"]


@dataclass(frozen=True)
class AdaptationTrainConfig:
    """Fixed-schedule hyperparameters for label-budgeted target adaptation.

    No separate target validation split is read for early stopping so the
    reported budget ``N`` equals the exact number of target labels touched.
    """

    epochs: int = 15
    batch_size: int = 16
    grad_accum_steps: int = 2
    lr: float = 5e-4
    encoder_lr: float | None = None
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.1
    grad_clip_norm: float = 1.0
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ECG_JEPA_LORA_ATTN_TARGETS
    seed: int = 42
    use_amp: bool = True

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
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError(f"warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        if self.lora_r < 1 or self.lora_alpha < 1:
            raise ValueError("lora_r and lora_alpha must be >= 1")


@dataclass(frozen=True)
class AdaptationOutcome:
    """Auditable outputs and parameter/parity stats from one adaptation run."""

    rung: str
    budget: int | str
    replicate: int
    eval_logits: np.ndarray
    n_labels_spent: int
    n_trainable_params: int
    n_total_params: int
    merge_max_abs_diff: float | None = None
    final_train_loss: float | None = None


@dataclass(frozen=True)
class FairAdaptationOutcome:
    """Outcome for budget-accounted internal-val ES + optional post-hoc BCTS."""

    rung: str
    budget: int | str
    replicate: int
    eval_logits_raw: np.ndarray
    eval_logits_bcts: np.ndarray
    n_labels_spent: int
    n_inner_train: int
    n_inner_val: int
    n_trainable_params: int
    n_total_params: int
    best_epoch: int
    best_lr: float
    best_encoder_lr: float | None
    best_weight_decay: float
    best_val_auroc: float
    bcts_temperature: float
    bcts_converged: bool
    merge_max_abs_diff: float | None = None


def split_adapt_ids_for_internal_val(
    adapt_ids: Sequence[str],
    *,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Deterministically partition adaptation IDs into disjoint train/val subsets."""
    if not 0.05 <= val_fraction <= 0.40:
        raise ValueError(f"val_fraction must be in [0.05, 0.40], got {val_fraction}")
    n = len(adapt_ids)
    n_val = max(1, round(n * val_fraction))
    if n - n_val < 1:
        raise ValueError(f"Too few adaptation records ({n}) for internal split")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    val_ids = tuple(str(adapt_ids[int(i)]) for i in perm[:n_val])
    train_ids = tuple(str(adapt_ids[int(i)]) for i in perm[n_val:])
    return train_ids, val_ids


def _require_torch(symbol: str) -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError(
            f"PyTorch is required for {symbol}. "
            "Install the ml extra on a GPU machine: uv pip install -e '.[ml]'"
        )


def validate_draw_disjointness(draw: PairedTargetDraw) -> None:
    """Fail fast on empty sets, duplicates, budget mismatch, or adapt/eval overlap."""
    if not draw.adapt_ids:
        raise ValueError("draw.adapt_ids must be non-empty")
    if not draw.eval_ids:
        raise ValueError("draw.eval_ids must be non-empty")
    if (
        isinstance(draw.budget, int)
        and not isinstance(draw.budget, bool)
        and len(draw.adapt_ids) != draw.budget
    ):
        raise ValueError(
            f"len(draw.adapt_ids) ({len(draw.adapt_ids)}) != budget ({draw.budget})"
        )
    adapt_set = set(draw.adapt_ids)
    eval_set = set(draw.eval_ids)
    if len(adapt_set) != len(draw.adapt_ids):
        raise ValueError("Duplicate record_id detected inside draw.adapt_ids")
    if len(eval_set) != len(draw.eval_ids):
        raise ValueError("Duplicate record_id detected inside draw.eval_ids")
    overlap = adapt_set & eval_set
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(
            f"Target adaptation and evaluation sets overlap ({len(overlap)} IDs, "
            f"e.g. {sample})"
        )


def _check_ledger_disjoint_from_eval(
    ledger: LabelBudgetLedger,
    draw: PairedTargetDraw,
) -> None:
    leaked = ledger.spent_ids & set(draw.eval_ids)
    if leaked:
        raise ValueError(
            f"Ledger already recorded {len(leaked)} evaluation record IDs "
            f"(e.g. {sorted(leaked)[:5]})"
        )


def subset_bundle_by_record_ids(
    bundle: CohortTensorBundle,
    record_ids: Sequence[str],
) -> CohortTensorBundle:
    """Slice a CohortTensorBundle into the exact order specified by record_ids."""
    index_map = {rid: idx for idx, rid in enumerate(bundle.record_ids)}
    missing = [str(rid) for rid in record_ids if str(rid) not in index_map]
    if missing:
        raise KeyError(
            f"Requested {len(missing)} record_ids absent from {bundle.site}: "
            f"{missing[:5]}"
        )
    idx_arr = np.asarray([index_map[str(rid)] for rid in record_ids], dtype=np.int64)
    return CohortTensorBundle(
        site=bundle.site,
        split=bundle.split,
        record_ids=tuple(bundle.record_ids[int(i)] for i in idx_arr),
        patient_ids=tuple(bundle.patient_ids[int(i)] for i in idx_arr),
        signals_f16=np.ascontiguousarray(bundle.signals_f16[idx_arr]),
        labels=np.ascontiguousarray(bundle.labels[idx_arr]),
        masks=np.ascontiguousarray(bundle.masks[idx_arr]),
        age_years=np.ascontiguousarray(bundle.age_years[idx_arr]),
        af_or_afl=np.ascontiguousarray(bundle.af_or_afl[idx_arr]),
    )


def run_l2_bcts_adaptation(
    bundle: CohortTensorBundle,
    full_logits: np.ndarray,
    draw: PairedTargetDraw,
    ledger: LabelBudgetLedger,
    *,
    l2_reg: float = 1e-4,
) -> tuple[AdaptationOutcome, BCTSParameters]:
    """Run L2 Bias-Corrected Temperature Scaling (C+1 params) under strict ledger."""
    validate_draw_disjointness(draw)
    _check_ledger_disjoint_from_eval(ledger, draw)
    if full_logits.shape[0] != len(bundle.record_ids):
        raise ValueError("full_logits row count does not match bundle.record_ids")

    index_map = {rid: idx for idx, rid in enumerate(bundle.record_ids)}
    adapt_idx = np.asarray([index_map[rid] for rid in draw.adapt_ids], dtype=np.int64)
    eval_idx = np.asarray([index_map[rid] for rid in draw.eval_ids], dtype=np.int64)

    params = fit_bcts(
        full_logits[adapt_idx],
        bundle.labels[adapt_idx],
        mask=(bundle.masks[adapt_idx] > 0.5),
        l2_reg=l2_reg,
        ledger=ledger,
        record_ids=draw.adapt_ids,
    )
    eval_cal = apply_bcts(full_logits[eval_idx], params)
    outcome = AdaptationOutcome(
        rung="L2_bcts",
        budget=draw.budget,
        replicate=draw.replicate,
        eval_logits=eval_cal.astype(np.float32),
        n_labels_spent=ledger.n_spent,
        n_trainable_params=1 + params.n_classes,
        n_total_params=1 + params.n_classes,
    )
    return outcome, params


def summarize_ladder_replicates(replicate_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate paired replicate metrics (mean and SD) by cohort, method, budget."""
    required = {
        "eval_cohort",
        "method",
        "budget",
        "macro_auroc",
        "macro_auprc",
        "macro_brier",
        "macro_ece",
        "macro_abs_cal_intercept_citl",
        "macro_abs_cal_slope_err",
    }
    missing = required - set(replicate_df.columns)
    if missing:
        raise ValueError(f"replicate_df missing required columns: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    for (cohort, method, budget), g in replicate_df.groupby(
        ["eval_cohort", "method", "budget"], sort=True
    ):
        row: dict[str, object] = {
            "eval_cohort": str(cohort),
            "method": str(method),
            "budget": str(budget),
            "n_replicates": len(g),
        }
        for col, short in [
            ("macro_auroc", "macro_auroc"),
            ("macro_auprc", "macro_auprc"),
            ("macro_brier", "macro_brier"),
            ("macro_ece", "macro_ece"),
            ("macro_abs_cal_intercept_citl", "macro_abs_citl"),
            ("macro_abs_cal_slope_err", "macro_abs_slope_err"),
        ]:
            vals = g[col].dropna().to_numpy(dtype=np.float64)
            row[f"{short}_mean"] = (
                round(float(np.mean(vals)), 4) if vals.size > 0 else np.nan
            )
            row[f"{short}_sd"] = (
                round(float(np.std(vals, ddof=1)), 4) if vals.size > 1 else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


if _TORCH_AVAILABLE:

    def _run_fixed_schedule_training(
        model: nn.Module,
        adapt_bundle: CohortTensorBundle,
        optimizer: torch.optim.Optimizer,
        config: AdaptationTrainConfig,
        *,
        device: torch.device,
        keep_backbone_eval: bool = False,
    ) -> float:
        """Train model for a fixed schedule on adapt_bundle with zero val leakage."""
        _seed_everything(config.seed)
        amp_enabled = config.use_amp and device.type == "cuda"
        ds = ArrayECGDataset(
            adapt_bundle.signals_f16, adapt_bundle.labels, adapt_bundle.masks
        )
        gen = torch.Generator().manual_seed(config.seed)
        loader = DataLoader(
            ds,
            batch_size=min(config.batch_size, len(ds)),
            shuffle=True,
            drop_last=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            generator=gen,
        )

        accum = config.grad_accum_steps
        steps_per_ep = max(1, math.ceil(len(loader) / accum))
        total_steps = max(1, config.epochs * steps_per_ep)
        warmup_steps = round(config.warmup_ratio * total_steps)
        scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
        base_lrs = [float(g["lr"]) for g in optimizer.param_groups]

        global_step = 0
        last_epoch_loss = 0.0
        for _ in range(config.epochs):
            model.train()
            if keep_backbone_eval:
                # Freeze all non-head modules (BN/Dropout) during L3 linear probing.
                model.eval()
                if hasattr(model, "head"):
                    model.head.train()

            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            n_batches = 0
            n_loader = len(loader)
            for b_idx, (xb, yb, mb) in enumerate(loader, 1):
                x_dev = xb.to(device, non_blocking=True)
                y_dev = yb.to(device, non_blocking=True)
                m_dev = mb.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    logits = model(x_dev)
                    raw = nn.functional.binary_cross_entropy_with_logits(
                        logits, y_dev, reduction="none"
                    )
                    loss = (raw * m_dev).sum() / torch.clamp(m_dev.sum(), min=1.0)

                step_now = (b_idx % accum == 0) or (b_idx == n_loader)
                win_start = ((b_idx - 1) // accum) * accum + 1
                in_win = min(accum, n_loader - win_start + 1)
                scaler.scale(loss / float(in_win)).backward()

                if step_now:
                    mult = _cosine_lr_multiplier(global_step, total_steps, warmup_steps)
                    for grp, blr in zip(optimizer.param_groups, base_lrs, strict=True):
                        grp["lr"] = blr * mult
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
            last_epoch_loss = running_loss / max(1, n_batches)

        optimizer.zero_grad(set_to_none=True)
        model.eval()
        if not math.isfinite(last_epoch_loss):
            raise RuntimeError(
                f"Non-finite training loss ({last_epoch_loss}) in target adaptation"
            )
        return last_epoch_loss

    def adapt_linear_head_on_features(
        base_head: nn.Linear,
        full_features: np.ndarray,
        bundle: CohortTensorBundle,
        draw: PairedTargetDraw,
        ledger: LabelBudgetLedger,
        config: AdaptationTrainConfig,
        *,
        n_total_params: int | None = None,
        device: str | torch.device = "cuda",
        reinit_head: bool = False,
    ) -> AdaptationOutcome:
        """Fast L3 linear adaptation on pre-extracted frozen backbone features."""
        validate_draw_disjointness(draw)
        _check_ledger_disjoint_from_eval(ledger, draw)
        if full_features.shape[0] != len(bundle.record_ids):
            raise ValueError("full_features row count does not match bundle")
        ledger.record_read(draw.adapt_ids, purpose="train")

        idx_map = {rid: i for i, rid in enumerate(bundle.record_ids)}
        adapt_idx = np.asarray([idx_map[r] for r in draw.adapt_ids], dtype=np.int64)
        eval_idx = np.asarray([idx_map[r] for r in draw.eval_ids], dtype=np.int64)

        _seed_everything(config.seed)
        dev = torch.device(device)
        head = copy.deepcopy(base_head).to(dev)
        if reinit_head:
            head.reset_parameters()
        for p in head.parameters():
            p.requires_grad = True

        n_trainable = sum(p.numel() for p in head.parameters())
        total_p = n_total_params if n_total_params is not None else n_trainable
        opt = torch.optim.AdamW(
            head.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        ds = torch.utils.data.TensorDataset(
            torch.from_numpy(np.asarray(full_features[adapt_idx], dtype=np.float32)),
            torch.from_numpy(np.asarray(bundle.labels[adapt_idx], dtype=np.float32)),
            torch.from_numpy(np.asarray(bundle.masks[adapt_idx], dtype=np.float32)),
        )
        gen = torch.Generator().manual_seed(config.seed)
        loader = DataLoader(
            ds,
            batch_size=min(config.batch_size, len(ds)),
            shuffle=True,
            generator=gen,
        )
        total_steps = max(1, config.epochs * len(loader))
        warmup_steps = round(config.warmup_ratio * total_steps)
        g_step = 0
        last_loss = 0.0
        for _ in range(config.epochs):
            head.train()
            r_loss = 0.0
            for xb, yb, mb in loader:
                mult = _cosine_lr_multiplier(g_step, total_steps, warmup_steps)
                opt.param_groups[0]["lr"] = config.lr * mult
                xb, yb, mb = xb.to(dev), yb.to(dev), mb.to(dev)
                opt.zero_grad(set_to_none=True)
                raw = nn.functional.binary_cross_entropy_with_logits(
                    head(xb), yb, reduction="none"
                )
                loss = (raw * mb).sum() / torch.clamp(mb.sum(), min=1.0)
                loss.backward()
                opt.step()
                r_loss += float(loss.detach().cpu().item())
                g_step += 1
            last_loss = r_loss / max(1, len(loader))

        if not math.isfinite(last_loss):
            raise RuntimeError(f"Non-finite L3 linear head loss: {last_loss}")
        head.eval()
        with torch.inference_mode():
            eval_x = torch.from_numpy(
                np.asarray(full_features[eval_idx], dtype=np.float32)
            ).to(dev)
            eval_logits = head(eval_x).cpu().numpy().astype(np.float32)
        if not np.isfinite(eval_logits).all():
            raise RuntimeError("Non-finite eval logits after L3 feature adaptation")
        return AdaptationOutcome(
            rung="L3_linear",
            budget=draw.budget,
            replicate=draw.replicate,
            eval_logits=eval_logits,
            n_labels_spent=ledger.n_spent,
            n_trainable_params=n_trainable,
            n_total_params=total_p,
            final_train_loss=last_loss,
        )

    def adapt_linear_head(
        base_model: nn.Module,
        bundle: CohortTensorBundle,
        draw: PairedTargetDraw,
        ledger: LabelBudgetLedger,
        config: AdaptationTrainConfig,
        *,
        device: str | torch.device = "cuda",
        reinit_head: bool = False,
    ) -> AdaptationOutcome:
        """L3 adaptation: freeze backbone and train linear head strictly on budget N."""
        validate_draw_disjointness(draw)
        _check_ledger_disjoint_from_eval(ledger, draw)
        ledger.record_read(draw.adapt_ids, purpose="train")
        adapt_b = subset_bundle_by_record_ids(bundle, draw.adapt_ids)
        eval_b = subset_bundle_by_record_ids(bundle, draw.eval_ids)

        _seed_everything(config.seed)
        dev = torch.device(device)
        model = copy.deepcopy(base_model).to(dev)
        if not hasattr(model, "head") or not isinstance(model.head, nn.Linear):
            raise ValueError("adapt_linear_head requires a model with nn.Linear .head")

        for p in model.parameters():
            p.requires_grad = False
        if reinit_head:
            model.head.reset_parameters()
        for p in model.head.parameters():
            p.requires_grad = True

        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(
            model.head.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        final_loss = _run_fixed_schedule_training(
            model, adapt_b, opt, config, device=dev, keep_backbone_eval=True
        )
        del opt
        eval_logits, _ = predict_logits_and_embeddings(
            model,
            eval_b.signals_f16,
            batch_size=min(64, max(16, config.batch_size * 2)),
            device=dev,
            use_amp=config.use_amp,
        )
        if not np.isfinite(eval_logits).all():
            raise RuntimeError("Non-finite eval logits after L3 linear adaptation")
        return AdaptationOutcome(
            rung="L3_linear",
            budget=draw.budget,
            replicate=draw.replicate,
            eval_logits=eval_logits,
            n_labels_spent=ledger.n_spent,
            n_trainable_params=n_trainable,
            n_total_params=n_total,
            final_train_loss=final_loss,
        )

    def _merge_and_verify_lora_fp32(
        peft_model: Any,
        probe_signals_f16: np.ndarray,
        *,
        device: torch.device,
        merge_parity_tol: float,
        arm_label: str,
    ) -> tuple[nn.Module, float]:
        """Merge LoRA weights and verify exact IEEE-754 fp32 logit parity.

        Temporarily disables CUDA TF32 (10-bit mantissa) during the merge and
        8-record probe so fp32 parity is verified at true 23-bit precision
        even when TF32 is enabled for faster training.
        """
        peft_model.eval()
        probe_n = min(8, int(probe_signals_f16.shape[0]))
        probe_x = torch.from_numpy(
            np.asarray(probe_signals_f16[:probe_n], dtype=np.float32)
        ).to(device)
        is_cuda = device.type == "cuda"
        prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            with torch.inference_mode():
                pre_merge = peft_model.to(dtype=torch.float32)(probe_x)
            merged_model = merge_lora_fp32(peft_model).to(device).eval()
            with torch.inference_mode():
                post_merge = merged_model(probe_x)
        finally:
            if is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        max_diff = float((pre_merge - post_merge).abs().max().item())
        if not math.isfinite(max_diff) or max_diff > merge_parity_tol:
            raise RuntimeError(
                f"LoRA fp32 merge parity check failed for {arm_label}: "
                f"max_abs_diff={max_diff:.3e} > tol={merge_parity_tol:.3e}"
            )
        return merged_model, max_diff

    def adapt_ecg_jepa_lora(
        base_model: nn.Module,
        bundle: CohortTensorBundle,
        draw: PairedTargetDraw,
        ledger: LabelBudgetLedger,
        config: AdaptationTrainConfig,
        *,
        arm: LoRAArm,
        device: str | torch.device = "cuda",
        reinit_head: bool = False,
        merge_parity_tol: float = 1e-4,
    ) -> AdaptationOutcome:
        """L4 two-arm LoRA (Arm S source-init / Arm B backbone-direct) + fp32 merge."""
        if arm not in ("S", "B"):
            raise ValueError(f"arm must be 'S' or 'B', got {arm!r}")
        validate_draw_disjointness(draw)
        _check_ledger_disjoint_from_eval(ledger, draw)
        ledger.record_read(draw.adapt_ids, purpose="train")
        adapt_b = subset_bundle_by_record_ids(bundle, draw.adapt_ids)
        eval_b = subset_bundle_by_record_ids(bundle, draw.eval_ids)

        # Unconditional seed guarantees deterministic lora_A and head init for Arm S/B.
        _seed_everything(config.seed)
        dev = torch.device(device)
        model = copy.deepcopy(base_model).to(dev)
        if reinit_head:
            if not hasattr(model, "head") or not isinstance(model.head, nn.Linear):
                raise ValueError(
                    "reinit_head=True requires a model exposing an nn.Linear .head"
                )
            model.head.reset_parameters()

        peft_model = apply_ecg_jepa_lora(
            model,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.target_modules,
            modules_to_save=("head",),
        ).to(dev)

        n_trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in peft_model.parameters())
        opt = torch.optim.AdamW(
            [p for p in peft_model.parameters() if p.requires_grad],
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        final_loss = _run_fixed_schedule_training(
            peft_model, adapt_b, opt, config, device=dev, keep_backbone_eval=False
        )
        del opt

        # Verify true IEEE-754 fp32 pre-merge vs post-merge numerical parity on
        # adaptation waveforms (temporarily disabling TF32 10-bit matmul rounding).
        merged_model, max_diff = _merge_and_verify_lora_fp32(
            peft_model,
            adapt_b.signals_f16,
            device=dev,
            merge_parity_tol=merge_parity_tol,
            arm_label=f"Arm {arm}",
        )
        del peft_model

        eval_logits, _ = predict_logits_and_embeddings(
            merged_model,
            eval_b.signals_f16,
            batch_size=min(64, max(16, config.batch_size * 2)),
            device=dev,
            use_amp=config.use_amp,
        )
        if not np.isfinite(eval_logits).all():
            raise RuntimeError(f"Non-finite eval logits after L4 Arm {arm} adaptation")
        return AdaptationOutcome(
            rung=f"L4_lora_arm_{arm}",
            budget=draw.budget,
            replicate=draw.replicate,
            eval_logits=eval_logits,
            n_labels_spent=ledger.n_spent,
            n_trainable_params=n_trainable,
            n_total_params=n_total,
            merge_max_abs_diff=max_diff,
            final_train_loss=final_loss,
        )

    def adapt_full_finetune(
        base_model: nn.Module,
        bundle: CohortTensorBundle,
        draw: PairedTargetDraw,
        ledger: LabelBudgetLedger,
        config: AdaptationTrainConfig,
        *,
        device: str | torch.device = "cuda",
    ) -> AdaptationOutcome:
        """L5 full fine-tuning, permitted strictly at budget='pool' per PROTOCOL.md."""
        if draw.budget != "pool":
            raise ValueError(
                "L5 full fine-tuning is restricted to budget='pool' per PROTOCOL.md, "
                f"got budget={draw.budget!r}"
            )
        validate_draw_disjointness(draw)
        _check_ledger_disjoint_from_eval(ledger, draw)
        ledger.record_read(draw.adapt_ids, purpose="train")
        adapt_b = subset_bundle_by_record_ids(bundle, draw.adapt_ids)
        eval_b = subset_bundle_by_record_ids(bundle, draw.eval_ids)

        _seed_everything(config.seed)
        dev = torch.device(device)
        model = copy.deepcopy(base_model).to(dev)
        for p in model.parameters():
            p.requires_grad = True

        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        if config.encoder_lr is not None:
            if not (hasattr(model, "encoder") and hasattr(model, "head")):
                raise ValueError(
                    "encoder_lr requires a model exposing both .encoder and .head"
                )
            opt = torch.optim.AdamW(
                [
                    {"params": model.encoder.parameters(), "lr": config.encoder_lr},
                    {"params": model.head.parameters(), "lr": config.lr},
                ],
                weight_decay=config.weight_decay,
            )
        else:
            opt = torch.optim.AdamW(
                model.parameters(), lr=config.lr, weight_decay=config.weight_decay
            )

        final_loss = _run_fixed_schedule_training(
            model, adapt_b, opt, config, device=dev, keep_backbone_eval=False
        )
        del opt
        eval_logits, _ = predict_logits_and_embeddings(
            model,
            eval_b.signals_f16,
            batch_size=min(64, max(16, config.batch_size * 2)),
            device=dev,
            use_amp=config.use_amp,
        )
        if not np.isfinite(eval_logits).all():
            raise RuntimeError("Non-finite eval logits after L5 full fine-tuning")
        return AdaptationOutcome(
            rung="L5_full_ft",
            budget=draw.budget,
            replicate=draw.replicate,
            eval_logits=eval_logits,
            n_labels_spent=ledger.n_spent,
            n_trainable_params=n_trainable,
            n_total_params=n_total,
            final_train_loss=final_loss,
        )

    def _macro_auroc_masked(
        y_true: np.ndarray,
        logits: np.ndarray,
        masks: np.ndarray,
    ) -> float:
        from sklearn.metrics import roc_auc_score

        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        vals: list[float] = []
        for c in range(y_true.shape[1]):
            vm = (masks[:, c] > 0.5) & np.isfinite(y_true[:, c])
            if not np.any(vm):
                continue
            yc = y_true[vm, c]
            n_pos = int(np.sum(yc == 1.0))
            if 0 < n_pos < yc.size:
                vals.append(float(roc_auc_score(yc, probs[vm, c])))
        return float(np.mean(vals)) if vals else float("nan")

    def _train_with_internal_early_stopping(
        model: nn.Module,
        train_bundle: CohortTensorBundle,
        val_bundle: CohortTensorBundle,
        optimizer: torch.optim.Optimizer,
        config: AdaptationTrainConfig,
        *,
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], int, float, np.ndarray]:
        """Train on inner_train and pick best epoch on inner_val macro-AUROC."""
        _seed_everything(config.seed)
        amp_enabled = config.use_amp and device.type == "cuda"
        ds = ArrayECGDataset(
            train_bundle.signals_f16, train_bundle.labels, train_bundle.masks
        )
        gen = torch.Generator().manual_seed(config.seed)
        loader = DataLoader(
            ds,
            batch_size=min(config.batch_size, len(ds)),
            shuffle=True,
            drop_last=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            generator=gen,
        )
        accum = config.grad_accum_steps
        steps_per_ep = max(1, math.ceil(len(loader) / accum))
        total_steps = max(1, config.epochs * steps_per_ep)
        warmup_steps = round(config.warmup_ratio * total_steps)
        scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
        base_lrs = [float(g["lr"]) for g in optimizer.param_groups]

        best_val_auroc = -1.0
        best_epoch = 1
        best_state: dict[str, torch.Tensor] = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        best_val_logits = np.zeros(
            (len(val_bundle.record_ids), val_bundle.labels.shape[1]), dtype=np.float32
        )

        global_step = 0
        eval_bs = min(64, max(16, config.batch_size * 2))
        for ep in range(1, config.epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            n_loader = len(loader)
            for b_idx, (xb, yb, mb) in enumerate(loader, 1):
                x_dev = xb.to(device, non_blocking=True)
                y_dev = yb.to(device, non_blocking=True)
                m_dev = mb.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    logits = model(x_dev)
                    raw = nn.functional.binary_cross_entropy_with_logits(
                        logits, y_dev, reduction="none"
                    )
                    loss = (raw * m_dev).sum() / torch.clamp(m_dev.sum(), min=1.0)
                step_now = (b_idx % accum == 0) or (b_idx == n_loader)
                win_start = ((b_idx - 1) // accum) * accum + 1
                in_win = min(accum, n_loader - win_start + 1)
                scaler.scale(loss / float(in_win)).backward()
                if step_now:
                    mult = _cosine_lr_multiplier(global_step, total_steps, warmup_steps)
                    for grp, blr in zip(optimizer.param_groups, base_lrs, strict=True):
                        grp["lr"] = blr * mult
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

            val_logits, _ = predict_logits_and_embeddings(
                model,
                val_bundle.signals_f16,
                batch_size=eval_bs,
                device=device,
                use_amp=config.use_amp,
            )
            val_auc = _macro_auroc_masked(
                val_bundle.labels, val_logits, val_bundle.masks
            )
            if math.isfinite(val_auc) and val_auc > best_val_auroc:
                best_val_auroc = val_auc
                best_epoch = ep
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                best_val_logits = val_logits.copy()

        return best_state, best_epoch, best_val_auroc, best_val_logits

    def adapt_full_finetune_with_internal_val(
        base_model: nn.Module,
        bundle: CohortTensorBundle,
        draw: PairedTargetDraw,
        ledger: LabelBudgetLedger,
        config_candidates: Sequence[AdaptationTrainConfig],
        *,
        val_fraction: float = 0.15,
        bcts_l2_reg: float = 1e-4,
        device: str | torch.device = "cuda",
    ) -> FairAdaptationOutcome:
        """Budget-accounted L5 full FT with internal 85/15 ES + LR/WD grid + BCTS."""
        if draw.budget != "pool":
            raise ValueError(
                f"Fair L5 ablation requires budget='pool', got {draw.budget!r}"
            )
        if not config_candidates:
            raise ValueError("config_candidates must be non-empty")
        validate_draw_disjointness(draw)
        _check_ledger_disjoint_from_eval(ledger, draw)

        train_ids, val_ids = split_adapt_ids_for_internal_val(
            draw.adapt_ids,
            val_fraction=val_fraction,
            seed=config_candidates[0].seed,
        )
        ledger.record_read(train_ids, purpose="train")
        ledger.record_read(val_ids, purpose="val")

        train_b = subset_bundle_by_record_ids(bundle, train_ids)
        val_b = subset_bundle_by_record_ids(bundle, val_ids)
        eval_b = subset_bundle_by_record_ids(bundle, draw.eval_ids)
        dev = torch.device(device)

        best_overall_auc = -1.0
        best_cfg = config_candidates[0]
        best_ep = 1
        best_state: dict[str, torch.Tensor] | None = None
        best_val_logits: np.ndarray | None = None
        n_trainable = 0
        n_total = 0

        for cand in config_candidates:
            _seed_everything(cand.seed)
            model = copy.deepcopy(base_model).to(dev)
            for p in model.parameters():
                p.requires_grad = True
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            n_total = sum(p.numel() for p in model.parameters())
            if cand.encoder_lr is not None:
                if not (hasattr(model, "encoder") and hasattr(model, "head")):
                    raise ValueError(
                        "encoder_lr requires a model exposing .encoder and .head"
                    )
                opt = torch.optim.AdamW(
                    [
                        {"params": model.encoder.parameters(), "lr": cand.encoder_lr},
                        {"params": model.head.parameters(), "lr": cand.lr},
                    ],
                    weight_decay=cand.weight_decay,
                )
            else:
                opt = torch.optim.AdamW(
                    model.parameters(), lr=cand.lr, weight_decay=cand.weight_decay
                )
            st, ep, val_auc, v_logits = _train_with_internal_early_stopping(
                model, train_b, val_b, opt, cand, device=dev
            )
            del opt, model
            if device != "cpu" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if val_auc > best_overall_auc:
                best_overall_auc = val_auc
                best_cfg = cand
                best_ep = ep
                best_state = st
                best_val_logits = v_logits

        if best_state is None or best_val_logits is None:
            raise RuntimeError("No valid early-stopped L5 candidate succeeded")

        best_model = copy.deepcopy(base_model).to(dev)
        best_model.load_state_dict(best_state)
        eval_logits_raw, _ = predict_logits_and_embeddings(
            best_model,
            eval_b.signals_f16,
            batch_size=min(64, max(16, best_cfg.batch_size * 2)),
            device=dev,
            use_amp=best_cfg.use_amp,
        )
        del best_model

        bcts = fit_bcts(
            best_val_logits,
            val_b.labels,
            mask=(val_b.masks > 0.5),
            l2_reg=bcts_l2_reg,
            ledger=ledger,
            record_ids=val_ids,
        )
        eval_logits_bcts = apply_bcts(eval_logits_raw, bcts).astype(np.float32)
        return FairAdaptationOutcome(
            rung="L5_fair_es_bcts",
            budget=draw.budget,
            replicate=draw.replicate,
            eval_logits_raw=eval_logits_raw,
            eval_logits_bcts=eval_logits_bcts,
            n_labels_spent=ledger.n_spent,
            n_inner_train=len(train_ids),
            n_inner_val=len(val_ids),
            n_trainable_params=n_trainable,
            n_total_params=n_total,
            best_epoch=best_ep,
            best_lr=best_cfg.lr,
            best_encoder_lr=best_cfg.encoder_lr,
            best_weight_decay=best_cfg.weight_decay,
            best_val_auroc=best_overall_auc,
            bcts_temperature=bcts.temperature,
            bcts_converged=bcts.converged,
        )

    def adapt_ecg_jepa_lora_with_internal_bcts(
        base_model: nn.Module,
        bundle: CohortTensorBundle,
        draw: PairedTargetDraw,
        ledger: LabelBudgetLedger,
        config: AdaptationTrainConfig,
        *,
        arm: LoRAArm = "S",
        val_fraction: float = 0.15,
        bcts_l2_reg: float = 1e-4,
        device: str | torch.device = "cuda",
        merge_parity_tol: float = 1e-4,
    ) -> FairAdaptationOutcome:
        """Budget-accounted L4 LoRA with internal 85/15 ES + fp32 merge + BCTS."""
        if arm not in ("S", "B"):
            raise ValueError(f"arm must be 'S' or 'B', got {arm!r}")
        validate_draw_disjointness(draw)
        _check_ledger_disjoint_from_eval(ledger, draw)

        train_ids, val_ids = split_adapt_ids_for_internal_val(
            draw.adapt_ids, val_fraction=val_fraction, seed=config.seed
        )
        ledger.record_read(train_ids, purpose="train")
        ledger.record_read(val_ids, purpose="val")

        train_b = subset_bundle_by_record_ids(bundle, train_ids)
        val_b = subset_bundle_by_record_ids(bundle, val_ids)
        eval_b = subset_bundle_by_record_ids(bundle, draw.eval_ids)

        _seed_everything(config.seed)
        dev = torch.device(device)
        model = copy.deepcopy(base_model).to(dev)
        if arm == "B" and hasattr(model, "head") and isinstance(model.head, nn.Linear):
            model.head.reset_parameters()
        peft_model = apply_ecg_jepa_lora(
            model,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.target_modules,
            modules_to_save=("head",),
        ).to(dev)
        n_trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in peft_model.parameters())
        opt = torch.optim.AdamW(
            [p for p in peft_model.parameters() if p.requires_grad],
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        best_state, best_ep, best_val_auc, best_val_logits = (
            _train_with_internal_early_stopping(
                peft_model, train_b, val_b, opt, config, device=dev
            )
        )
        del opt
        peft_model.load_state_dict(best_state)
        merged_model, max_diff = _merge_and_verify_lora_fp32(
            peft_model,
            train_b.signals_f16,
            device=dev,
            merge_parity_tol=merge_parity_tol,
            arm_label=f"Arm {arm} ES+BCTS",
        )
        del peft_model

        eval_logits_raw, _ = predict_logits_and_embeddings(
            merged_model,
            eval_b.signals_f16,
            batch_size=min(64, max(16, config.batch_size * 2)),
            device=dev,
            use_amp=config.use_amp,
        )
        del merged_model
        bcts = fit_bcts(
            best_val_logits,
            val_b.labels,
            mask=(val_b.masks > 0.5),
            l2_reg=bcts_l2_reg,
            ledger=ledger,
            record_ids=val_ids,
        )
        eval_logits_bcts = apply_bcts(eval_logits_raw, bcts).astype(np.float32)
        return FairAdaptationOutcome(
            rung=f"L4_arm_{arm}_es_bcts",
            budget=draw.budget,
            replicate=draw.replicate,
            eval_logits_raw=eval_logits_raw,
            eval_logits_bcts=eval_logits_bcts,
            n_labels_spent=ledger.n_spent,
            n_inner_train=len(train_ids),
            n_inner_val=len(val_ids),
            n_trainable_params=n_trainable,
            n_total_params=n_total,
            best_epoch=best_ep,
            best_lr=config.lr,
            best_encoder_lr=None,
            best_weight_decay=config.weight_decay,
            best_val_auroc=best_val_auc,
            bcts_temperature=bcts.temperature,
            bcts_converged=bcts.converged,
            merge_max_abs_diff=max_diff,
        )

else:

    def adapt_linear_head_on_features(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("adapt_linear_head_on_features")

    def adapt_linear_head(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("adapt_linear_head")

    def adapt_ecg_jepa_lora(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("adapt_ecg_jepa_lora")

    def adapt_full_finetune(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("adapt_full_finetune")

    def adapt_full_finetune_with_internal_val(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("adapt_full_finetune_with_internal_val")

    def adapt_ecg_jepa_lora_with_internal_bcts(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("adapt_ecg_jepa_lora_with_internal_bcts")


__all__ = [
    "AdaptationOutcome",
    "AdaptationTrainConfig",
    "FairAdaptationOutcome",
    "LoRAArm",
    "adapt_ecg_jepa_lora",
    "adapt_ecg_jepa_lora_with_internal_bcts",
    "adapt_full_finetune",
    "adapt_full_finetune_with_internal_val",
    "adapt_linear_head",
    "adapt_linear_head_on_features",
    "run_l2_bcts_adaptation",
    "split_adapt_ids_for_internal_val",
    "subset_bundle_by_record_ids",
    "summarize_ladder_replicates",
    "validate_draw_disjointness",
]
