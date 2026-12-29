"""Clean-room 1D InceptionTime architecture for 8-lead or 12-lead ECG signals.

Implements the multi-scale 1D InceptionTime architecture (Ismail Fawaz et al.,
Data Mining and Knowledge Discovery 2020) from scratch under the MIT License
without copying any GPL-3.0 code. Exposes the identical ``extract_features()``
and ``.head`` interface as ``XResNet1D101`` for drop-in use with source
training, AdaBN, linear probing, and full fine-tuning.
"""

from __future__ import annotations

from dataclasses import dataclass

from ecg_shift.constants import CANONICAL_12_LEADS, INDEPENDENT_8_LEADS

try:
    import torch
    from torch import nn

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

SUPPORTED_LEAD_COUNTS: tuple[int, int] = (
    len(INDEPENDENT_8_LEADS),
    len(CANONICAL_12_LEADS),
)


@dataclass(frozen=True)
class InceptionTime1DConfig:
    """Configuration for the clean-room 1D InceptionTime classifier."""

    in_channels: int = len(INDEPENDENT_8_LEADS)
    num_classes: int = 6
    n_filters: int = 64
    bottleneck_channels: int = 32
    kernel_sizes: tuple[int, int, int] = (9, 19, 39)
    depth: int = 6
    use_residual: bool = True
    concat_pool: bool = True
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.in_channels not in SUPPORTED_LEAD_COUNTS:
            raise ValueError(
                f"in_channels must be one of {SUPPORTED_LEAD_COUNTS}, "
                f"got {self.in_channels}"
            )
        if self.num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {self.num_classes}")
        if self.n_filters < 1 or self.bottleneck_channels < 1:
            raise ValueError("n_filters and bottleneck_channels must be >= 1")
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}")
        if len(self.kernel_sizes) != 3 or any(
            k < 1 or k % 2 == 0 for k in self.kernel_sizes
        ):
            raise ValueError(
                f"kernel_sizes must be 3 positive odd integers, got {self.kernel_sizes}"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def block_out_channels(self) -> int:
        """Output channels of each Inception module (4 parallel branches)."""
        return self.n_filters * 4

    @property
    def embedding_dim(self) -> int:
        """Feature dimension returned by extract_features()."""
        return (
            self.block_out_channels * 2 if self.concat_pool else self.block_out_channels
        )


def _require_torch(symbol: str) -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError(
            f"PyTorch is required to instantiate {symbol}. "
            "Keep the local CPU environment light and install the ml extra on "
            "a GPU machine with: uv pip install -e '.[ml]'"
        )


if _TORCH_AVAILABLE:

    class _InceptionModule1D(nn.Module):
        """Multi-scale 1D Inception module with bottleneck and MaxPool branch."""

        def __init__(
            self,
            in_channels: int,
            n_filters: int,
            bottleneck_channels: int,
            kernel_sizes: tuple[int, int, int],
        ) -> None:
            super().__init__()
            use_bnk = in_channels > bottleneck_channels
            self.bottleneck: nn.Module = (
                nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False)
                if use_bnk
                else nn.Identity()
            )
            branch_in = bottleneck_channels if use_bnk else in_channels
            self.conv_branches = nn.ModuleList(
                [
                    nn.Conv1d(
                        branch_in,
                        n_filters,
                        kernel_size=k,
                        padding=k // 2,
                        bias=False,
                    )
                    for k in kernel_sizes
                ]
            )
            self.pool_branch = nn.Sequential(
                nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
                nn.Conv1d(in_channels, n_filters, kernel_size=1, bias=False),
            )
            self.bn = nn.BatchNorm1d(n_filters * 4)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bnk = self.bottleneck(x)
            outs = [conv(bnk) for conv in self.conv_branches]
            outs.append(self.pool_branch(x))
            return self.act(self.bn(torch.cat(outs, dim=1)))

    class _ResidualShortcut1D(nn.Module):
        """1x1 convolution + BatchNorm residual shortcut every 3 Inception blocks."""

        def __init__(self, in_channels: int, out_channels: int) -> None:
            super().__init__()
            self.proj = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels),
            )
            self.act = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
            return self.act(x + self.proj(residual))

    class InceptionTime1D(nn.Module):
        """Clean-room 1D InceptionTime accepting (B, 8, T) or (B, 12, T) ECG inputs."""

        def __init__(
            self,
            in_channels: int = len(INDEPENDENT_8_LEADS),
            num_classes: int = 6,
            *,
            n_filters: int = 64,
            bottleneck_channels: int = 32,
            kernel_sizes: tuple[int, int, int] = (9, 19, 39),
            depth: int = 6,
            use_residual: bool = True,
            concat_pool: bool = True,
            dropout: float = 0.0,
            config: InceptionTime1DConfig | None = None,
        ) -> None:
            super().__init__()
            self.config = (
                config
                if config is not None
                else InceptionTime1DConfig(
                    in_channels=in_channels,
                    num_classes=num_classes,
                    n_filters=n_filters,
                    bottleneck_channels=bottleneck_channels,
                    kernel_sizes=kernel_sizes,
                    depth=depth,
                    use_residual=use_residual,
                    concat_pool=concat_pool,
                    dropout=dropout,
                )
            )
            out_ch = self.config.block_out_channels
            blocks: list[nn.Module] = []
            shortcuts: list[nn.Module] = []
            res_in_ch = self.config.in_channels
            for idx in range(self.config.depth):
                in_ch = self.config.in_channels if idx == 0 else out_ch
                blocks.append(
                    _InceptionModule1D(
                        in_channels=in_ch,
                        n_filters=self.config.n_filters,
                        bottleneck_channels=self.config.bottleneck_channels,
                        kernel_sizes=self.config.kernel_sizes,
                    )
                )
                if self.config.use_residual and (idx + 1) % 3 == 0:
                    shortcuts.append(_ResidualShortcut1D(res_in_ch, out_ch))
                    res_in_ch = out_ch

            self.blocks = nn.ModuleList(blocks)
            self.shortcuts = nn.ModuleList(shortcuts)
            self.avg_pool = nn.AdaptiveAvgPool1d(1)
            self.max_pool = nn.AdaptiveMaxPool1d(1)
            self.dropout = (
                nn.Dropout(p=self.config.dropout)
                if self.config.dropout > 0.0
                else nn.Identity()
            )
            self.head = nn.Linear(self.config.embedding_dim, self.config.num_classes)
            self._init_weights()

        def _init_weights(self) -> None:
            for module in self.modules():
                if isinstance(module, nn.Conv1d):
                    nn.init.kaiming_normal_(
                        module.weight, mode="fan_out", nonlinearity="relu"
                    )
                elif isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, mean=0.0, std=0.01)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        def extract_features(self, x: torch.Tensor) -> torch.Tensor:
            """Compute pooled backbone embeddings of shape (B, embedding_dim)."""
            if x.ndim != 3:
                raise ValueError(
                    f"Expected 3D input tensor (B, C, T), got shape {tuple(x.shape)}"
                )
            if x.shape[1] != self.config.in_channels:
                raise ValueError(
                    f"Expected {self.config.in_channels} input channels, "
                    f"got {x.shape[1]}"
                )
            if x.shape[2] < 64:
                raise ValueError(
                    f"Input sequence length must be >= 64, got {x.shape[2]}"
                )
            residual = x
            shortcut_idx = 0
            out = x
            for idx, block in enumerate(self.blocks):
                out = block(out)
                if self.config.use_residual and (idx + 1) % 3 == 0:
                    out = self.shortcuts[shortcut_idx](out, residual)
                    residual = out
                    shortcut_idx += 1
            if self.config.concat_pool:
                pooled = torch.cat([self.avg_pool(out), self.max_pool(out)], dim=1)
            else:
                pooled = self.avg_pool(out)
            return torch.flatten(pooled, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Return raw class logits of shape (B, num_classes)."""
            features = self.extract_features(x)
            return self.head(self.dropout(features))

else:

    class InceptionTime1D:  # type: ignore[no-redef]
        """CPU placeholder for InceptionTime1D when PyTorch is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            _require_torch("InceptionTime1D")


def build_inceptiontime1d(
    config: InceptionTime1DConfig | None = None,
) -> InceptionTime1D:
    """Instantiate InceptionTime1D from an InceptionTime1DConfig."""
    cfg = config if config is not None else InceptionTime1DConfig()
    return InceptionTime1D(config=cfg)


__all__ = [
    "InceptionTime1D",
    "InceptionTime1DConfig",
    "build_inceptiontime1d",
]
