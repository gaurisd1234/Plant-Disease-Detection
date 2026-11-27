"""Custom Convolutional Neural Network built from scratch in PyTorch."""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Reusable Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            # bias=False because BatchNorm2d already includes a learnable shift (beta)
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PlantDiseaseCNN(nn.Module):
    """Four-block CNN with Global Average Pooling for leaf disease classification."""

    def __init__(self, num_classes: int = 3, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        logits = self.classifier(x)
        return logits


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
