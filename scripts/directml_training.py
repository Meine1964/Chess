"""DirectML-safe training helpers shared by the vision trainers."""

from collections.abc import Sequence
from typing import Literal

import torch
from torch import nn

VisionArchitecture = Literal["baseline", "compact-gap", "micro-gap"]
VISION_ARCHITECTURES: tuple[VisionArchitecture, ...] = (
    "baseline",
    "compact-gap",
    "micro-gap",
)


class BinaryVisionNet(nn.Module):
    def __init__(
        self,
        input_channels: int,
        architecture: VisionArchitecture,
    ) -> None:
        super().__init__()
        if architecture == "baseline":
            channels = (16, 32, 64)
            self.features = nn.Sequential(
                nn.Conv2d(
                    input_channels, channels[0], 5, stride=2, padding=2
                ),
                nn.BatchNorm2d(channels[0]),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(
                    channels[0], channels[1], 3, stride=2, padding=1
                ),
                nn.BatchNorm2d(channels[1]),
                nn.ReLU(),
                nn.Conv2d(
                    channels[1], channels[2], 3, stride=2, padding=1
                ),
                nn.BatchNorm2d(channels[2]),
                nn.ReLU(),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(channels[2] * 8 * 8, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
            )
        else:
            channels = (
                (8, 16, 24)
                if architecture == "compact-gap"
                else (6, 10, 16)
            )
            self.features = nn.Sequential(
                nn.Conv2d(
                    input_channels, channels[0], 5, stride=2, padding=2
                ),
                nn.BatchNorm2d(channels[0]),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(
                    channels[0], channels[1], 3, stride=2, padding=1
                ),
                nn.BatchNorm2d(channels[1]),
                nn.ReLU(),
                nn.Conv2d(
                    channels[1], channels[2], 3, stride=2, padding=1
                ),
                nn.BatchNorm2d(channels[2]),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(channels[2], 1),
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs)).squeeze(1)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


class DirectmlAdam:
    def __init__(
        self,
        parameters: Sequence[nn.Parameter],
        *,
        learning_rate: float,
    ) -> None:
        self.parameters = list(parameters)
        self.learning_rate = learning_rate
        self.step_count = 0
        self.first_moments = [
            torch.zeros_like(parameter)
            for parameter in self.parameters
        ]
        self.second_moments = [
            torch.zeros_like(parameter)
            for parameter in self.parameters
        ]

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.grad = None

    def step(self) -> None:
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8
        self.step_count += 1
        first_correction = 1.0 - beta1 ** self.step_count
        second_correction = 1.0 - beta2 ** self.step_count
        step_size = self.learning_rate / first_correction
        with torch.no_grad():
            for parameter, first, second in zip(
                self.parameters,
                self.first_moments,
                self.second_moments,
                strict=True,
            ):
                gradient = parameter.grad
                if gradient is None:
                    continue
                first.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
                second.mul_(beta2).add_(
                    gradient * gradient,
                    alpha=1.0 - beta2,
                )
                denominator = (
                    second.sqrt() / second_correction ** 0.5
                ).add_(epsilon)
                parameter.addcdiv_(
                    first,
                    denominator,
                    value=-step_size,
                )
