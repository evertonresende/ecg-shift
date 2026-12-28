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

        # Verify fp32 pre-merge vs post-merge numerical parity (PLAN.md §2.4 Arm S/B).
        peft_model.eval()
        probe_n = min(8, len(eval_b.record_ids))
        probe_x = torch.from_numpy(
            np.asarray(eval_b.signals_f16[:probe_n], dtype=np.float32)
        ).to(dev)
        with torch.inference_mode():
            pre_merge = peft_model.to(dtype=torch.float32)(probe_x)
        merged_model = merge_lora_fp32(peft_model).to(dev).eval()
        del peft_model
        with torch.inference_mode():
            post_merge = merged_model(probe_x)
        max_diff = float((pre_merge - post_merge).abs().max().item())
        if not math.isfinite(max_diff) or max_diff > merge_parity_tol:
            raise RuntimeError(
                f"LoRA fp32 merge parity check failed for Arm {arm}: "
                f"max_abs_diff={max_diff:.3e} > tol={merge_parity_tol:.3e}"
            )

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
        """L5 full fine-tuning, permitted strictly at budget='pool' per PLAN.md."""
        if draw.budget != "pool":
            raise ValueError(
                "L5 full fine-tuning is restricted to budget='pool' per PLAN.md, "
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


__all__ = [
    "AdaptationOutcome",
    "AdaptationTrainConfig",
    "LoRAArm",
    "adapt_ecg_jepa_lora",
    "adapt_full_finetune",
    "adapt_linear_head",
    "adapt_linear_head_on_features",
    "run_l2_bcts_adaptation",
    "subset_bundle_by_record_ids",
    "summarize_ladder_replicates",
    "validate_draw_disjointness",
]
