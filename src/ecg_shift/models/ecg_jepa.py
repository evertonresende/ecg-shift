"""Clean-room ECG-JEPA encoder wrapper and LoRA integration helpers.

Matches the checkpoint structure of ``multiblock_epoch100.pth`` from
``sehunfromdaegu/ECG_JEPA`` (MIT License, commit ``d937ad2``) without requiring
``timm`` or copying non-MIT downstream helper scripts.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ecg_shift.constants import DEFAULT_SAMPLING_RATE_HZ, INDEPENDENT_8_LEADS

try:
    import torch
    from torch import nn

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


ECG_JEPA_UPSTREAM_REPO: str = "sehunfromdaegu/ECG_JEPA"
ECG_JEPA_UPSTREAM_COMMIT: str = "d937ad2c2c8a1e22856ce7e4a23a30f84a71217c"
ECG_JEPA_UPSTREAM_LICENSE: str = "MIT"
ECG_JEPA_MULTIBLOCK_GDRIVE_ID: str = "1gMOT4xjQQg0GZkY1iE6NuDzua4ALw00l"
ECG_JEPA_MULTIBLOCK_FILENAME: str = "multiblock_epoch100.pth"
ECG_JEPA_MULTIBLOCK_SIZE_BYTES: int = 341_551_405
ECG_JEPA_MULTIBLOCK_SHA256: str = (
    "61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e"
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

ECG_JEPA_EXPECTED_LEADS: tuple[str, ...] = INDEPENDENT_8_LEADS
ECG_JEPA_SAMPLING_RATE_HZ: int = DEFAULT_SAMPLING_RATE_HZ
ECG_JEPA_INPUT_SAMPLES: int = 2500
ECG_JEPA_NUM_PATCHES: int = 50
ECG_JEPA_PATCH_SIZE: int = 50

# Verified nn.Linear module leaf names inside MaskTransformer encoder blocks.
ECG_JEPA_LORA_ATTN_TARGETS: tuple[str, ...] = ("qkv", "proj")
ECG_JEPA_LORA_ALL_TARGETS: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2")


@dataclass(frozen=True)
class ECGJEPAEncoderConfig:
    """Architecture hyperparameters for the pretrained ECG-JEPA ViT encoder."""

    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 16
    mlp_ratio: float = 4.0
    qkv_bias: bool = False
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.0
    num_leads: int = len(INDEPENDENT_8_LEADS)
    num_patches: int = ECG_JEPA_NUM_PATCHES
    patch_size: int = ECG_JEPA_PATCH_SIZE

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if self.embed_dim % 4 != 0:
            raise ValueError("embed_dim must be divisible by 4 for 2D sincos embed")
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}")
        if not 0.0 <= self.drop_path_rate < 1.0:
            raise ValueError(
                f"drop_path_rate must be in [0, 1), got {self.drop_path_rate}"
            )
        if self.num_leads != len(INDEPENDENT_8_LEADS):
            raise ValueError(
                f"ECG-JEPA expects {len(INDEPENDENT_8_LEADS)} independent leads, "
                f"got {self.num_leads}"
            )
        if self.num_patches * self.patch_size != ECG_JEPA_INPUT_SAMPLES:
            raise ValueError(
                "num_patches * patch_size must equal "
                f"{ECG_JEPA_INPUT_SAMPLES}, got {self.num_patches * self.patch_size}"
            )

    @property
    def num_tokens(self) -> int:
        """Total token count (num_leads * num_patches)."""
        return self.num_leads * self.num_patches


def build_1d_sincos_pos_embed(embed_dim: int, positions: np.ndarray) -> np.ndarray:
    """Build 1D sinusoidal positional embeddings matching ECG-JEPA pos_encoding.py."""
    if embed_dim % 2 != 0:
        raise ValueError(f"embed_dim must be even, got {embed_dim}")
    half_dim = embed_dim // 2
    omega = np.arange(half_dim, dtype=np.float64) / float(half_dim)
    omega = 1.0 / (10000.0**omega)
    angles = np.outer(positions.reshape(-1).astype(np.float64), omega)
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1).astype(np.float32)


def build_2d_sincos_pos_embed(
    embed_dim: int,
    num_leads: int = len(INDEPENDENT_8_LEADS),
    num_patches: int = ECG_JEPA_NUM_PATCHES,
) -> np.ndarray:
    """Build 2D (lead, patch) sinusoidal positional embeddings of shape (C*P, D)."""
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4, got {embed_dim}")
    grid_h = np.arange(num_leads, dtype=np.float64)
    grid_w = np.arange(num_patches, dtype=np.float64)
    mesh_w, mesh_h = np.meshgrid(grid_w, grid_h)
    emb_w = build_1d_sincos_pos_embed(embed_dim // 2, mesh_w)
    emb_h = build_1d_sincos_pos_embed(embed_dim // 2, mesh_h)
    return np.concatenate([emb_w, emb_h], axis=1).astype(np.float32)


def build_cropa_attention_mask(
    num_leads: int = len(INDEPENDENT_8_LEADS),
    num_patches: int = ECG_JEPA_NUM_PATCHES,
) -> np.ndarray:
    """Build binary Cross-Pattern Attention (CroPA) mask of shape (C*P, C*P).

    Token ``(lead_i, patch_p)`` attends to all patches in ``lead_i`` (same row)
    and to all leads at temporal index ``patch_p`` (same column).
    """
    n_tokens = num_leads * num_patches
    indices = np.arange(n_tokens)
    lead_ids = indices // num_patches
    patch_ids = indices % num_patches
    same_lead = lead_ids[:, None] == lead_ids[None, :]
    same_patch = patch_ids[:, None] == patch_ids[None, :]
    return (same_lead | same_patch).astype(np.float32)


def expected_encoder_linear_names(
    depth: int = 12,
    include_patch_proj: bool = False,
) -> list[str]:
    """Return the exact nn.Linear module names inside ECGJEPAEncoder."""
    names: list[str] = []
    if include_patch_proj:
        names.append("W_P")
    for idx in range(depth):
        prefix = f"encoder_blocks.blocks.{idx}"
        names.extend(
            [
                f"{prefix}.attn.qkv",
                f"{prefix}.attn.proj",
                f"{prefix}.mlp.fc1",
                f"{prefix}.mlp.fc2",
            ]
        )
    return names


def _normalize_sha256(expected_sha256: str) -> str:
    if not isinstance(expected_sha256, str):
        raise TypeError(
            f"expected_sha256 must be a 64-char hex str, "
            f"got {type(expected_sha256).__name__}"
        )
    normalized = expected_sha256.strip().lower()
    if _SHA256_HEX_RE.match(normalized) is None:
        raise ValueError(
            f"expected_sha256 must be a 64-char hex digest, got {expected_sha256!r}"
        )
    return normalized


def _hash_stream_sha256(handle: Any) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint_sha256(
    checkpoint_path: str | Path,
    expected_sha256: str = ECG_JEPA_MULTIBLOCK_SHA256,
) -> str:
    """Compute SHA-256 of a checkpoint file and fail fast on digest mismatch."""
    expected_norm = _normalize_sha256(expected_sha256)
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"ECG-JEPA checkpoint not found: {ckpt_file}")

    with ckpt_file.open("rb") as handle:
        actual = _hash_stream_sha256(handle)
    if not hmac.compare_digest(actual, expected_norm):
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {ckpt_file}: "
            f"expected {expected_norm}, got {actual}"
        )
    return actual


def _require_torch(symbol: str) -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError(
            f"PyTorch is required to use {symbol}. "
            "Install the ml extra on a GPU machine with: uv pip install -e '.[ml]'"
        )


if _TORCH_AVAILABLE:

    class _DropPath(nn.Module):
        """Stochastic depth per sample for residual blocks."""

        def __init__(self, drop_prob: float = 0.0) -> None:
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.drop_prob == 0.0 or not self.training:
                return x
            keep_prob = 1.0 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
            return x * random_tensor.div(keep_prob)

    class _Mlp(nn.Module):
        """Two-layer feed-forward network matching ECG-JEPA state_dict keys."""

        def __init__(
            self,
            in_features: int,
            hidden_features: int,
            drop: float = 0.0,
        ) -> None:
            super().__init__()
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(hidden_features, in_features)
            self.drop = nn.Dropout(drop)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.drop(self.act(self.fc1(x)))
            return self.drop(self.fc2(x))

    class _CrossPatternAttention(nn.Module):
        """Multi-head self-attention with CroPA mask matching ECG-JEPA keys."""

        def __init__(
            self,
            dim: int,
            num_heads: int = 16,
            qkv_bias: bool = False,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0,
        ) -> None:
            super().__init__()
            self.num_heads = num_heads
            head_dim = dim // num_heads
            self.scale = head_dim**-0.5
            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.attn_drop = nn.Dropout(attn_drop)
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)

        def forward(
            self,
            x: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            bsz, n_tokens, channels = x.shape
            head_dim = channels // self.num_heads
            qkv = (
                self.qkv(x)
                .reshape(bsz, n_tokens, 3, self.num_heads, head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv[0], qkv[1], qkv[2]
            if hasattr(nn.functional, "scaled_dot_product_attention"):
                sdpa_mask = (
                    attention_mask
                    if (attention_mask is None or attention_mask.dtype == torch.bool)
                    else (attention_mask != 0)
                )
                out = nn.functional.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=sdpa_mask,
                    dropout_p=self.attn_drop.p if self.training else 0.0,
                    scale=self.scale,
                )
                out = out.transpose(1, 2).reshape(bsz, n_tokens, channels)
            else:
                attn = (q @ k.transpose(-2, -1)) * self.scale
                if attention_mask is not None:
                    attn = attn.masked_fill(attention_mask == 0, float("-inf"))
                attn = self.attn_drop(attn.softmax(dim=-1))
                out = (attn @ v).transpose(1, 2).reshape(bsz, n_tokens, channels)
            return self.proj_drop(self.proj(out))

    class _TransformerBlock(nn.Module):
        """Transformer block matching ECG-JEPA Block state_dict keys."""

        def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 4.0,
            qkv_bias: bool = False,
            drop: float = 0.0,
            attn_drop: float = 0.0,
            drop_path: float = 0.0,
        ) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.drop_path: nn.Module = (
                _DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
            )
            self.norm2 = nn.LayerNorm(dim)
            hidden_dim = int(dim * mlp_ratio)
            self.mlp = _Mlp(dim, hidden_dim, drop=drop)
            self.attn = _CrossPatternAttention(
                dim=dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=drop,
            )

        def forward(
            self,
            x: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            x = x + self.drop_path(self.attn(self.norm1(x), attention_mask))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x

    class _EncoderBlockStack(nn.Module):
        """Stack of transformer blocks that adds pos_embed at every block."""

        def __init__(self, config: ECGJEPAEncoderConfig) -> None:
            super().__init__()
            dpr = [
                float(v) for v in np.linspace(0.0, config.drop_path_rate, config.depth)
            ]
            self.blocks = nn.ModuleList(
                [
                    _TransformerBlock(
                        dim=config.embed_dim,
                        num_heads=config.num_heads,
                        mlp_ratio=config.mlp_ratio,
                        qkv_bias=config.qkv_bias,
                        drop=config.drop_rate,
                        attn_drop=config.attn_drop_rate,
                        drop_path=dpr[idx],
                    )
                    for idx in range(config.depth)
                ]
            )

        def forward(
            self,
            x: torch.Tensor,
            pos: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            for block in self.blocks:
                x = block(x + pos, attention_mask)
            return x

    class ECGJEPAEncoder(nn.Module):
        """ECG-JEPA ViT encoder with CroPA attention, key-compatible with upstream."""

        def __init__(self, config: ECGJEPAEncoderConfig | None = None) -> None:
            super().__init__()
            self.config = config if config is not None else ECGJEPAEncoderConfig()
            self.W_P = nn.Linear(self.config.patch_size, self.config.embed_dim)
            self.encoder_blocks = _EncoderBlockStack(self.config)
            self.norm = nn.LayerNorm(self.config.embed_dim)

            pos_np = build_2d_sincos_pos_embed(
                embed_dim=self.config.embed_dim,
                num_leads=self.config.num_leads,
                num_patches=self.config.num_patches,
            )
            self.pos_embed = nn.Parameter(torch.from_numpy(pos_np), requires_grad=False)
            cropa_np = build_cropa_attention_mask(
                num_leads=self.config.num_leads,
                num_patches=self.config.num_patches,
            )
            self.register_buffer(
                "cropa_mask", torch.from_numpy(cropa_np), persistent=False
            )
            self.register_buffer(
                "cropa_bool_mask",
                torch.from_numpy(cropa_np > 0.5),
                persistent=False,
            )

        def representation(self, x: torch.Tensor) -> torch.Tensor:
            """Encode physical mV signals of shape (B, 8, 2500) to (B, 768)."""
            if x.ndim != 3:
                raise ValueError(
                    f"Expected 3D input (B, 8, 2500), got shape {tuple(x.shape)}"
                )
            bsz, n_leads, n_samples = x.shape
            if n_leads != self.config.num_leads:
                raise ValueError(
                    f"Expected {self.config.num_leads} leads in order "
                    f"{ECG_JEPA_EXPECTED_LEADS}, got {n_leads}"
                )
            if n_samples != ECG_JEPA_INPUT_SAMPLES:
                raise ValueError(
                    f"Expected {ECG_JEPA_INPUT_SAMPLES} samples (10s at 250 Hz), "
                    f"got {n_samples}"
                )

            tokens = x.reshape(bsz, self.config.num_tokens, self.config.patch_size)
            tokens = self.W_P(tokens)
            tokens = self.encoder_blocks(
                tokens,
                self.pos_embed,
                self.cropa_bool_mask,
            )
            tokens = self.norm(tokens)
            return torch.mean(tokens, dim=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Alias for representation(x) to support standard nn.Module callers."""
            return self.representation(x)

    class ECGJEPAForClassification(nn.Module):
        """ECG-JEPA encoder paired with a linear multi-label classification head."""

        def __init__(
            self,
            encoder: ECGJEPAEncoder,
            num_classes: int = 6,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if num_classes < 1:
                raise ValueError(f"num_classes must be >= 1, got {num_classes}")
            self.encoder = encoder
            self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
            self.head = nn.Linear(encoder.config.embed_dim, num_classes)

        def extract_features(self, x: torch.Tensor) -> torch.Tensor:
            """Return 768-dim backbone representation."""
            return self.encoder.representation(x)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Return raw class logits of shape (B, num_classes)."""
            features = self.extract_features(x)
            return self.head(self.dropout(features))

    def load_ecg_jepa_encoder(
        checkpoint_path: str | Path,
        *,
        config: ECGJEPAEncoderConfig | None = None,
        map_location: str | torch.device = "cpu",
        strict: bool = True,
        expected_sha256: str | None = ECG_JEPA_MULTIBLOCK_SHA256,
    ) -> ECGJEPAEncoder:
        """Load pretrained ECG-JEPA encoder weights and move to map_location.

        When ``expected_sha256`` is provided (the default pins the official
        ``multiblock_epoch100.pth`` digest), the open file stream is hashed and
        verified once before rewinding and deserializing, eliminating TOCTOU
        races. When ``expected_sha256`` is ``None``, ``weights_only=True`` is
        enforced to prevent arbitrary pickle execution on unverified files.
        """
        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"ECG-JEPA checkpoint not found: {ckpt_file}")

        if expected_sha256 is not None:
            expected_norm = _normalize_sha256(expected_sha256)
            with ckpt_file.open("rb") as handle:
                actual = _hash_stream_sha256(handle)
                if not hmac.compare_digest(actual, expected_norm):
                    raise ValueError(
                        f"Checkpoint SHA-256 mismatch for {ckpt_file}: "
                        f"expected {expected_norm}, got {actual}"
                    )
                handle.seek(0)
                raw_ckpt = torch.load(handle, map_location="cpu", weights_only=False)
        else:
            raw_ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        if not isinstance(raw_ckpt, dict):
            raise TypeError(
                f"Expected checkpoint dict at {ckpt_file}, got {type(raw_ckpt)}"
            )
        state_dict = raw_ckpt.get("encoder", raw_ckpt)
        if not isinstance(state_dict, dict):
            raise TypeError("Checkpoint 'encoder' entry must be a state_dict mapping")

        encoder = ECGJEPAEncoder(config=config)
        encoder.load_state_dict(state_dict, strict=strict)
        return encoder.to(map_location)

    def apply_ecg_jepa_lora(
        model: nn.Module,
        *,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules: tuple[str, ...] = ECG_JEPA_LORA_ATTN_TARGETS,
        modules_to_save: tuple[str, ...] | None = None,
    ) -> Any:
        """Wrap an ECG-JEPA encoder or classifier with PEFT LoRA adapters."""
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "peft is required for LoRA adaptation. "
                "Install the ml extra on a GPU machine: uv pip install -e '.[ml]'"
            ) from exc

        module_names = {name for name, _ in model.named_modules() if name}
        if modules_to_save is None:
            resolved_save: list[str] | None = (
                ["head"] if "head" in module_names else None
            )
        else:
            missing = [m for m in modules_to_save if m not in module_names]
            if missing:
                raise ValueError(
                    f"modules_to_save entries not found in model: {missing}"
                )
            resolved_save = list(modules_to_save) if modules_to_save else None

        lora_cfg = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
            modules_to_save=resolved_save,
            bias="none",
        )
        return get_peft_model(model, lora_cfg)

    def merge_lora_fp32(peft_model: Any) -> nn.Module:
        """Merge LoRA adapters into base weights in-place strictly in fp32 (Arm S)."""
        peft_model_fp32 = peft_model.to(dtype=torch.float32)
        merged: nn.Module = peft_model_fp32.merge_and_unload(safe_merge=True)
        return merged

else:

    class ECGJEPAEncoder:  # type: ignore[no-redef]
        """CPU placeholder for ECGJEPAEncoder when PyTorch is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            _require_torch("ECGJEPAEncoder")

    class ECGJEPAForClassification:  # type: ignore[no-redef]
        """CPU placeholder for ECGJEPAForClassification without PyTorch."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            _require_torch("ECGJEPAForClassification")

    def load_ecg_jepa_encoder(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("load_ecg_jepa_encoder")

    def apply_ecg_jepa_lora(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("apply_ecg_jepa_lora")

    def merge_lora_fp32(*args: object, **kwargs: object) -> Any:  # type: ignore[misc]
        """Raise ImportError when PyTorch is not installed."""
        _require_torch("merge_lora_fp32")


__all__ = [
    "ECG_JEPA_EXPECTED_LEADS",
    "ECG_JEPA_INPUT_SAMPLES",
    "ECG_JEPA_LORA_ALL_TARGETS",
    "ECG_JEPA_LORA_ATTN_TARGETS",
    "ECG_JEPA_MULTIBLOCK_FILENAME",
    "ECG_JEPA_MULTIBLOCK_GDRIVE_ID",
    "ECG_JEPA_MULTIBLOCK_SHA256",
    "ECG_JEPA_MULTIBLOCK_SIZE_BYTES",
    "ECG_JEPA_NUM_PATCHES",
    "ECG_JEPA_PATCH_SIZE",
    "ECG_JEPA_SAMPLING_RATE_HZ",
    "ECG_JEPA_UPSTREAM_COMMIT",
    "ECG_JEPA_UPSTREAM_LICENSE",
    "ECG_JEPA_UPSTREAM_REPO",
    "ECGJEPAEncoder",
    "ECGJEPAEncoderConfig",
    "ECGJEPAForClassification",
    "apply_ecg_jepa_lora",
    "build_1d_sincos_pos_embed",
    "build_2d_sincos_pos_embed",
    "build_cropa_attention_mask",
    "expected_encoder_linear_names",
    "load_ecg_jepa_encoder",
    "merge_lora_fp32",
    "verify_checkpoint_sha256",
]
