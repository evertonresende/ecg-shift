"""PyTorch-guarded Gate 1 tests for training, AdaBN (L1), and safetensors persistence.

Skipped automatically on the lightweight CPU VPS where torch is intentionally
not installed, and executed in full on GPU runtimes (Google Colab T4/H100).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ecg_shift.constants import PRIMARY_CLASSES
from ecg_shift.models import XResNet1D101, torch_available
from ecg_shift.training import (
    CohortTensorBundle,
    SourceTrainConfig,
    apply_adabn,
    predict_logits_and_embeddings,
    save_checkpoint_safetensors,
    train_source_classifier,
)

pytestmark = pytest.mark.skipif(
    not torch_available(),
    reason="PyTorch tests execute on GPU runtimes (Colab T4/H100), not local VPS",
)


def _make_synthetic_bundle(n: int, seed: int) -> CohortTensorBundle:
    rng = np.random.default_rng(seed)
    sigs = rng.normal(0.0, 0.25, size=(n, 8, 2500)).astype(np.float16)
    labels = rng.integers(0, 2, size=(n, len(PRIMARY_CLASSES))).astype(np.float32)
    # Guarantee both 0 and 1 exist in every class for AUROC computation.
    labels[0, :] = 0.0
    labels[1, :] = 1.0
    masks = np.ones_like(labels, dtype=np.float32)
    rids = tuple(f"syn_{seed}_{i:04d}" for i in range(n))
    return CohortTensorBundle(
        site="Synthetic",
        split="train",
        record_ids=rids,
        patient_ids=rids,
        signals_f16=sigs,
        labels=labels,
        masks=masks,
        age_years=np.full(n, 60.0, dtype=np.float32),
        af_or_afl=labels[:, 0].copy(),
    )


def test_source_trainer_adabn_and_safetensors_end_to_end(tmp_path: Path) -> None:
    """Validate 1-epoch train + grad accum, freeze guard, AdaBN, and safetensors."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_b = _make_synthetic_bundle(16, seed=1)
    val_b = _make_synthetic_bundle(8, seed=2)
    target_b = _make_synthetic_bundle(12, seed=3)

    model = XResNet1D101(in_channels=8, num_classes=6, dropout=0.1)

    # freeze_encoder=True on a model without .encoder must fail explicitly.
    bad_cfg = SourceTrainConfig(
        epochs=1, batch_size=8, freeze_encoder=True, use_amp=False
    )
    with pytest.raises(ValueError, match="encoder"):
        train_source_classifier(model, train_b, val_b, bad_cfg, device=device)

    cfg = SourceTrainConfig(
        epochs=2,
        batch_size=4,
        grad_accum_steps=2,
        lr=1e-3,
        warmup_epochs=0,
        use_amp=(device == "cuda"),
        seed=42,
    )
    res = train_source_classifier(model, train_b, val_b, cfg, device=device)
    assert res["best_epoch"] in (1, 2)
    assert 0.0 <= res["best_val_auroc"] <= 1.0

    # Inference + embeddings
    logits, embs = predict_logits_and_embeddings(
        model, val_b.signals_f16, batch_size=4, device=device, extract_embeddings=True
    )
    assert logits.shape == (8, 6) and np.isfinite(logits).all()
    assert embs is not None and embs.shape == (8, model.config.embedding_dim)

    # AdaBN must update running stats, restore BN momentum, and not mutate source model.
    orig_bn = next(
        m
        for m in model.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    )
    orig_mean = orig_bn.running_mean.detach().cpu().clone()
    orig_mom = orig_bn.momentum
    shifted_sigs = (target_b.signals_f16.astype(np.float32) + 2.5).astype(np.float16)
    adapted = apply_adabn(model, shifted_sigs, batch_size=4, device=device, seed=42)
    adapted_bn = next(
        m
        for m in adapted.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    )
    assert torch.allclose(orig_bn.running_mean.detach().cpu(), orig_mean)
    assert not torch.allclose(adapted_bn.running_mean.detach().cpu(), orig_mean)
    assert adapted_bn.momentum == orig_mom
    assert not adapted.training

    # Atomic safetensors persistence + SHA-256 verification.
    ckpt_file = tmp_path / "model.safetensors"
    sha = save_checkpoint_safetensors(model, ckpt_file, metadata={"step": 1})
    assert ckpt_file.is_file() and len(sha) == 64
