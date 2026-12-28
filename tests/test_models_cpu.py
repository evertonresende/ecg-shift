"""CPU-safe unit tests for XResNet1D101 and ECG-JEPA model specs without PyTorch."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from ecg_shift.constants import INDEPENDENT_8_LEADS
from ecg_shift.models import (
    ECG_JEPA_EXPECTED_LEADS,
    ECG_JEPA_INPUT_SAMPLES,
    ECG_JEPA_LORA_ALL_TARGETS,
    ECG_JEPA_LORA_ATTN_TARGETS,
    ECG_JEPA_MULTIBLOCK_SHA256,
    ECG_JEPA_MULTIBLOCK_SIZE_BYTES,
    ECGJEPAEncoder,
    ECGJEPAEncoderConfig,
    XResNet1D101,
    XResNet1DConfig,
    build_2d_sincos_pos_embed,
    build_cropa_attention_mask,
    compute_xresnet1d_stage_lengths,
    expected_encoder_linear_names,
    load_ecg_jepa_encoder,
    torch_available,
    verify_checkpoint_sha256,
)


def test_xresnet1d_config_and_temporal_shapes() -> None:
    """Validate XResNet1D101 config constraints and exact ResNet-D stage lengths."""
    cfg8 = XResNet1DConfig(in_channels=8, num_classes=6)
    assert cfg8.embedding_dim == 4096

    cfg12 = XResNet1DConfig(in_channels=12, num_classes=6, concat_pool=False)
    assert cfg12.embedding_dim == 2048

    lengths = compute_xresnet1d_stage_lengths(2500, kernel_size=5)
    assert lengths == {
        "input": 2500,
        "stem_conv": 1250,
        "stem_pool": 625,
        "stage1": 625,
        "stage2": 313,
        "stage3": 157,
        "stage4": 79,
    }

    with pytest.raises(ValueError, match="in_channels"):
        XResNet1DConfig(in_channels=7)
    with pytest.raises(ValueError, match="odd"):
        XResNet1DConfig(kernel_size=4)


def test_ecg_jepa_specs_cropa_mask_and_pos_embed() -> None:
    """Verify ECG-JEPA lead order, LoRA targets, 2D sincos embed, and CroPA mask."""
    cfg = ECGJEPAEncoderConfig()
    assert cfg.num_tokens == 400
    assert ECG_JEPA_EXPECTED_LEADS == INDEPENDENT_8_LEADS
    assert ECG_JEPA_INPUT_SAMPLES == 2500
    assert ECG_JEPA_LORA_ATTN_TARGETS == ("qkv", "proj")
    assert ECG_JEPA_LORA_ALL_TARGETS == ("qkv", "proj", "fc1", "fc2")

    pos = build_2d_sincos_pos_embed(768, num_leads=8, num_patches=50)
    assert pos.shape == (400, 768)
    assert pos.dtype == np.float32
    assert np.isfinite(pos).all()

    mask = build_cropa_attention_mask(num_leads=8, num_patches=50)
    assert mask.shape == (400, 400)
    assert np.array_equal(mask, mask.T)
    # Each token attends to 50 patches in its own lead + 7 other leads at same time.
    assert np.all(mask.sum(axis=1) == 57.0)
    # Token (lead 0, patch 3) attends to (lead 4, patch 3) but not (lead 4, patch 4).
    assert mask[3, 4 * 50 + 3] == 1.0
    assert mask[3, 4 * 50 + 4] == 0.0

    linear_names = expected_encoder_linear_names(depth=12)
    assert len(linear_names) == 48
    assert linear_names[0] == "encoder_blocks.blocks.0.attn.qkv"
    assert linear_names[-1] == "encoder_blocks.blocks.11.mlp.fc2"

    with pytest.raises(ValueError, match="depth"):
        ECGJEPAEncoderConfig(depth=0)
    with pytest.raises(ValueError, match="drop_path_rate"):
        ECGJEPAEncoderConfig(drop_path_rate=1.0)


def test_models_lazy_import_behavior_when_torch_absent() -> None:
    """Ensure clear ImportError on CPU VPS where torch is intentionally not installed."""
    if torch_available():
        pytest.skip("PyTorch is installed in this environment")

    with pytest.raises(ImportError, match="PyTorch is required"):
        XResNet1D101()
    with pytest.raises(ImportError, match="PyTorch is required"):
        ECGJEPAEncoder()
    with pytest.raises(ImportError, match="PyTorch is required"):
        load_ecg_jepa_encoder("nonexistent.pth")


def test_verify_checkpoint_sha256(tmp_path: Path) -> None:
    """Verify SHA-256 pinning constants and pre-load digest enforcement."""
    assert len(ECG_JEPA_MULTIBLOCK_SHA256) == 64
    assert int(ECG_JEPA_MULTIBLOCK_SHA256, 16) > 0
    assert ECG_JEPA_MULTIBLOCK_SIZE_BYTES == 341_551_405

    sample_file = tmp_path / "dummy.pth"
    payload = b"ecg-shift-checkpoint-verification-payload"
    sample_file.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()

    assert verify_checkpoint_sha256(sample_file, expected) == expected
    assert verify_checkpoint_sha256(sample_file, f"  {expected.upper()}  ") == expected
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_checkpoint_sha256(sample_file, "0" * 64)
    with pytest.raises(ValueError, match="64-char hex"):
        verify_checkpoint_sha256(sample_file, "not-a-sha256")
    with pytest.raises(TypeError, match="64-char hex str"):
        verify_checkpoint_sha256(sample_file, None)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError, match="not found"):
        verify_checkpoint_sha256(tmp_path / "missing.pth", expected)
