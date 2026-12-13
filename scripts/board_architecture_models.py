"""Board Recognition Phase 2 candidate models and OpenCV-compatible exports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from torch import nn

from scripts.directml_training import WholeBoardVisionNet
from src.chess_camera.board_recognition import MODEL_CHANNELS, MODEL_SCHEMA_VERSION

Design = Literal["current-512", "residual", "multiscale", "mobilenet-v3-small", "current-384"]
DESIGNS: tuple[Design, ...] = (
    "current-512", "residual", "multiscale", "mobilenet-v3-small", "current-384",
)
OUTPUTS = ("occupancy", "white")
MOBILE_WEIGHTS = "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
OCCUPANCY_THRESHOLD = 0.5
OCCUPANCY_UNCERTAINTY = 0.05
COLOUR_CONFIDENCE = 0.8
COLOUR_WEIGHT = 1.0


def input_size(design: Design) -> int:
    return 384 if design == "current-384" else 512


def _conv(source: int, target: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(source, target, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(target),
        nn.ReLU(),
    )


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(
            _conv(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.convolutions(x))


class _Heads(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.square_features = nn.Sequential(nn.Conv2d(channels, 64, 3, padding=1), nn.ReLU())
        self.occupancy = nn.Conv2d(64, 1, 1)
        self.white = nn.Conv2d(64, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.square_features(x)
        return self.occupancy(features), self.white(features)


class _ResidualBoard(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            _conv(3, 16, 2), _ResidualBlock(16),
            _conv(16, 24, 2), _ResidualBlock(24),
            _conv(24, 40, 2), _ResidualBlock(40),
            _conv(40, 64, 2), _ResidualBlock(64), nn.AvgPool2d(4),
        )
        self.heads = _Heads(64)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.heads(self.backbone(x))


class _MultiscaleBoard(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.local = nn.Sequential(_conv(3, 16, 2), _conv(16, 24, 2), _conv(24, 40, 2))
        self.context = nn.Sequential(
            _conv(40, 64, 2), _conv(64, 96, 2), _conv(96, 96),
        )
        self.local_pool = nn.AvgPool2d(8)
        self.context_pool = nn.AvgPool2d(2)
        self.heads = _Heads(40 + 96)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        local = self.local(x)
        return self.heads(torch.cat((self.local_pool(local), self.context_pool(self.context(local))), dim=1))


class _MobileBoard(nn.Module):
    def __init__(self, *, pretrained: bool) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = mobilenet_v3_small(weights=weights).features
        self.register_buffer("mean", torch.tensor(RGB_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(RGB_STD).view(1, 3, 1, 1))
        self.pool = nn.AvgPool2d(2)
        self.heads = _Heads(576)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.heads(self.pool(self.features((x - self.mean) / self.std)))


class _Pool384(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("starts", torch.arange(8) * 12 // 8, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.onnx.is_in_onnx_export():
            return nn.functional.adaptive_avg_pool2d(x, (8, 8))
        # The 12-to-8 adaptive pool uses 2x2 windows at uneven offsets.
        pooled = nn.functional.avg_pool2d(x, kernel_size=2, stride=1)
        return pooled.index_select(2, self.starts).index_select(3, self.starts)


def build_model(design: Design, *, pretrained: bool = True) -> nn.Module:
    if design in ("current-512", "current-384"):
        current = WholeBoardVisionNet()
        if design == "current-384":
            current.square_features[0] = _Pool384()
        return current
    if design == "residual":
        return _ResidualBoard()
    if design == "multiscale":
        return _MultiscaleBoard()
    if design == "mobilenet-v3-small":
        return _MobileBoard(pretrained=pretrained)
    raise ValueError(f"Unknown Board Recognition design: {design}")


def export_artifact(
    model: nn.Module, design: Design, path: Path, *,
    seed: int, epoch: int, training_count: int, validation_ids: list[str],
    validation_metrics: object, device_name: str,
) -> dict[str, object]:
    size = input_size(design)
    model = model.cpu().eval()
    example = torch.linspace(0, 1, MODEL_CHANNELS * size * size).reshape(1, MODEL_CHANNELS, size, size)
    temporary = path.with_suffix(".tmp.onnx")
    temporary_metadata = path.with_suffix(".tmp.json")
    try:
        with torch.no_grad():
            torch.onnx.export(
                model, example, str(temporary), input_names=["board"],
                output_names=list(OUTPUTS), dynamic_axes={"board": {0: "batch"}},
                opset_version=17,
            )
            expected = model(example)
        try:
            network = cv2.dnn.readNetFromONNX(str(temporary))
            names = network.getUnconnectedOutLayersNames()
            if tuple(names) != OUTPUTS:
                raise ValueError(f"Expected output order {OUTPUTS}, got {names}.")
            network.setInput(example.numpy())
            actual = network.forward(names)
            for name, output, prediction in zip(OUTPUTS, actual, expected, strict=True):
                if (
                    output.shape != (1, 1, 8, 8)
                    or not np.isfinite(output).all()
                    or not np.allclose(output, prediction.numpy(), atol=1e-4, rtol=1e-3)
                ):
                    raise ValueError(f"OpenCV output {name} does not match the PyTorch output.")
        except (cv2.error, ValueError) as error:
            raise ValueError(f"OpenCV verification failed for {path.name}: {error}") from error
        metadata = {
            "schema_version": MODEL_SCHEMA_VERSION,
            "input_size": size,
            "input_channels": MODEL_CHANNELS,
            "output_order": list(OUTPUTS),
            "square_order": "a8-h8,...,a1-h1",
            "occupancy_threshold": OCCUPANCY_THRESHOLD,
            "occupancy_uncertainty": OCCUPANCY_UNCERTAINTY,
            "colour_confidence_threshold": COLOUR_CONFIDENCE,
            "colour_weight": COLOUR_WEIGHT,
            "seed": seed,
            "epochs": epoch,
            "training_count": training_count,
            "validation_count": len(validation_ids),
            "validation_capture_ids": validation_ids,
            "validation_metrics": validation_metrics,
            "device": device_name,
            "onnx_sha256": hashlib.sha256(temporary.read_bytes()).hexdigest(),
        }
        temporary_metadata.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
        temporary_metadata.replace(path.with_suffix(".json"))
        return metadata
    finally:
        temporary.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
