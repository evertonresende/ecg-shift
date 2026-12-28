"""Clean-room 1D XResNet-101 architecture for 8-lead or 12-lead ECG signals.

Implements the ResNet-D stem and downsampling tricks (He et al., CVPR 2019)
adapted for 1D time-series ECG inputs of shape ``(B, C, T)``. Written from
scratch under the MIT License without copying any GPL-3.0 code.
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


XRESNET1D101_BLOCK_COUNTS: tuple[int, int, int, int] = (3, 4, 23, 3)
XRESNET1D101_STAGE_WIDTHS: tuple[int, int, int, int] = (64, 128, 256, 512)
XRESNET1D_BOTTLENECK_EXPANSION: int = 4
SUPPORTED_LEAD_COUNTS: tuple[int, int] = (
    len(INDEPENDENT_8_LEADS),
    len(CANONICAL_12_LEADS),
)


@dataclass(frozen=True)
class XResNet1DConfig:
    """Configuration for the clean-room XResNet1D101 model."""

    in_channels: int = len(INDEPENDENT_8_LEADS)
    num_classes: int = 6
    kernel_size: int = 5
    stem_channels: tuple[int, int, int] = (32, 32, 64)
    block_counts: tuple[int, int, int, int] = XRESNET1D101_BLOCK_COUNTS
    stage_widths: tuple[int, int, int, int] = XRESNET1D101_STAGE_WIDTHS
    expansion: int = XRESNET1D_BOTTLENECK_EXPANSION
    concat_pool: bool = True
    dropout: float = 0.0
    zero_init_residual: bool = True

    def __post_init__(self) -> None:
        if self.in_channels not in SUPPORTED_LEAD_COUNTS:
            raise ValueError(
                f"in_channels must be one of {SUPPORTED_LEAD_COUNTS}, "
                f"got {self.in_channels}"
            )
        if self.num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {self.num_classes}")
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError(
                f"kernel_size must be a positive odd integer, got {self.kernel_size}"
            )
        if len(self.stem_channels) != 3:
            raise ValueError("stem_channels must have length 3")
        if len(self.block_counts) != 4 or len(self.stage_widths) != 4:
            raise ValueError("block_counts and stage_widths must have length 4")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def embedding_dim(self) -> int:
        """Feature dimension returned by extract_features()."""
        base_dim = self.stage_widths[-1] * self.expansion
        return base_dim * 2 if self.concat_pool else base_dim


def torch_available() -> bool:
    """Return True when PyTorch is importable in the current environment."""
    return _TORCH_AVAILABLE


def compute_xresnet1d_stage_lengths(
    input_length: int,
    kernel_size: int = 5,
) -> dict[str, int]:
    """Compute exact temporal lengths after stem and each residual stage."""
    if input_length < 32:
        raise ValueError(f"input_length must be >= 32, got {input_length}")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size must be a positive odd integer, got {kernel_size}"
        )

    pad = kernel_size // 2

    def conv_out(length: int, k: int, stride: int, p: int) -> int:
        return (length + 2 * p - k) // stride + 1

    after_stem_conv = conv_out(input_length, kernel_size, 2, pad)
    after_stem_pool = conv_out(after_stem_conv, 3, 2, 1)
    stage1 = after_stem_pool
    stage2 = conv_out(stage1, kernel_size, 2, pad)
    stage3 = conv_out(stage2, kernel_size, 2, pad)
    stage4 = conv_out(stage3, kernel_size, 2, pad)
    return {
        "input": input_length,
        "stem_conv": after_stem_conv,
        "stem_pool": after_stem_pool,
        "stage1": stage1,
        "stage2": stage2,
        "stage3": stage3,
        "stage4": stage4,
    }


def _require_torch(symbol: str) -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError(
            f"PyTorch is required to instantiate {symbol}. "
            "Keep the local CPU environment light and install the ml extra on "
            "a GPU machine with: uv pip install -e '.[ml]'"
        )


if _TORCH_AVAILABLE:

    class _ConvBNAct1D(nn.Sequential):
        """1D convolution followed by BatchNorm1d and optional ReLU."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int,
            stride: int = 1,
            act: bool = True,
            zero_bn: bool = False,
        ) -> None:
            padding = kernel_size // 2
            conv = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            )
            bn = nn.BatchNorm1d(out_channels)
            if zero_bn:
                nn.init.zeros_(bn.weight)
            layers: list[nn.Module] = [conv, bn]
            if act:
                layers.append(nn.ReLU(inplace=True))
            super().__init__(*layers)

    class _AdaptiveConcatPool1D(nn.Module):
        """Concatenate adaptive average and max pooling along the channel axis."""

        def __init__(self) -> None:
            super().__init__()
            self.avg_pool = nn.AdaptiveAvgPool1d(1)
            self.max_pool = nn.AdaptiveMaxPool1d(1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)

    class _Bottleneck1D(nn.Module):
        """ResNet-D 1D bottleneck block with AvgPool shortcut downsampling."""

        def __init__(
            self,
            in_channels: int,
            mid_channels: int,
            out_channels: int,
            kernel_size: int = 5,
            stride: int = 1,
            zero_init_residual: bool = True,
        ) -> None:
            super().__init__()
            self.conv1 = _ConvBNAct1D(in_channels, mid_channels, kernel_size=1)
            self.conv2 = _ConvBNAct1D(
                mid_channels,
                mid_channels,
                kernel_size=kernel_size,
                stride=stride,
            )
            self.conv3 = _ConvBNAct1D(
                mid_channels,
                out_channels,
                kernel_size=1,
                act=False,
                zero_bn=zero_init_residual,
            )

            shortcut_layers: list[nn.Module] = []
            if stride != 1:
                shortcut_layers.append(
                    nn.AvgPool1d(
                        kernel_size=stride,
                        stride=stride,
                        ceil_mode=True,
                    )
                )
            if in_channels != out_channels:
                shortcut_layers.append(
                    _ConvBNAct1D(
                        in_channels,
                        out_channels,
                        kernel_size=1,
                        act=False,
                    )
                )
            self.shortcut: nn.Module = (
                nn.Sequential(*shortcut_layers) if shortcut_layers else nn.Identity()
            )
            self.act = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            residual = self.shortcut(x)
            out = self.conv1(x)
            out = self.conv2(out)
            out = self.conv3(out)
            return self.act(out + residual)

    class XResNet1D101(nn.Module):
        """Clean-room 1D XResNet-101 accepting (B, 8, T) or (B, 12, T) inputs."""

        def __init__(
            self,
            in_channels: int = len(INDEPENDENT_8_LEADS),
            num_classes: int = 6,
            *,
            kernel_size: int = 5,
            concat_pool: bool = True,
            dropout: float = 0.0,
            zero_init_residual: bool = True,
            config: XResNet1DConfig | None = None,
        ) -> None:
            super().__init__()
            self.config = (
                config
                if config is not None
                else XResNet1DConfig(
                    in_channels=in_channels,
                    num_classes=num_classes,
                    kernel_size=kernel_size,
                    concat_pool=concat_pool,
                    dropout=dropout,
                    zero_init_residual=zero_init_residual,
                )
            )

            c0, c1, c2 = self.config.stem_channels
            k = self.config.kernel_size
            self.stem = nn.Sequential(
                _ConvBNAct1D(self.config.in_channels, c0, kernel_size=k, stride=2),
                _ConvBNAct1D(c0, c1, kernel_size=k, stride=1),
                _ConvBNAct1D(c1, c2, kernel_size=k, stride=1),
                nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            )

            current_channels = c2
            stages: list[nn.Sequential] = []
            for stage_idx, (n_blocks, width) in enumerate(
                zip(
                    self.config.block_counts,
                    self.config.stage_widths,
                    strict=True,
                )
            ):
                stage_stride = 1 if stage_idx == 0 else 2
                stage, current_channels = self._make_stage(
                    in_channels=current_channels,
                    mid_channels=width,
                    n_blocks=n_blocks,
                    stride=stage_stride,
                )
                stages.append(stage)

            self.stage1, self.stage2, self.stage3, self.stage4 = stages
            self.pool: nn.Module = (
                _AdaptiveConcatPool1D()
                if self.config.concat_pool
                else nn.AdaptiveAvgPool1d(1)
            )
            self.dropout = (
                nn.Dropout(p=self.config.dropout)
                if self.config.dropout > 0.0
                else nn.Identity()
            )
            self.head = nn.Linear(self.config.embedding_dim, self.config.num_classes)
            self._init_weights()

        def _make_stage(
            self,
            in_channels: int,
            mid_channels: int,
            n_blocks: int,
            stride: int,
        ) -> tuple[nn.Sequential, int]:
            out_channels = mid_channels * self.config.expansion
            blocks: list[nn.Module] = []
            for block_idx in range(n_blocks):
                blocks.append(
                    _Bottleneck1D(
                        in_channels=in_channels if block_idx == 0 else out_channels,
                        mid_channels=mid_channels,
                        out_channels=out_channels,
                        kernel_size=self.config.kernel_size,
                        stride=stride if block_idx == 0 else 1,
                        zero_init_residual=self.config.zero_init_residual,
                    )
                )
            return nn.Sequential(*blocks), out_channels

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
            if x.shape[2] < 32:
                raise ValueError(
                    f"Input sequence length must be >= 32, got {x.shape[2]}"
                )
            x = self.stem(x)
            x = self.stage1(x)
            x = self.stage2(x)
            x = self.stage3(x)
            x = self.stage4(x)
            x = self.pool(x)
            return torch.flatten(x, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Return raw class logits of shape (B, num_classes)."""
            features = self.extract_features(x)
            return self.head(self.dropout(features))

else:

    class XResNet1D101:  # type: ignore[no-redef]
        """CPU placeholder for XResNet1D101 when PyTorch is not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            _require_torch("XResNet1D101")


def build_xresnet1d101(
    config: XResNet1DConfig | None = None,
) -> XResNet1D101:
    """Instantiate XResNet1D101 from an XResNet1DConfig."""
    cfg = config if config is not None else XResNet1DConfig()
    return XResNet1D101(config=cfg)


__all__ = [
    "SUPPORTED_LEAD_COUNTS",
    "XRESNET1D101_BLOCK_COUNTS",
    "XRESNET1D101_STAGE_WIDTHS",
    "XRESNET1D_BOTTLENECK_EXPANSION",
    "XResNet1D101",
    "XResNet1DConfig",
    "build_xresnet1d101",
    "compute_xresnet1d_stage_lengths",
    "torch_available",
]
