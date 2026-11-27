"""Transfer learning model builder using pretrained ResNet18."""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(
    num_classes: int = 3,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    unfreeze_last_block: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Build ResNet18 with a custom classification head and optional backbone freezing."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        if unfreeze_last_block:
            for param in model.layer4.parameters():
                param.requires_grad = True

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model
