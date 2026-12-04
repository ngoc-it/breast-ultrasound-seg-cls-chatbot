"""EfficientNetV2-S classification model builder matching busi-efficientnet-v2 (1).ipynb."""

import torch.nn as nn
from torchvision import models

from app.config import CLASSIFICATION_CLASSES


def build_efficientnet_v2_s(num_classes: int = len(CLASSIFICATION_CLASSES), pretrained: bool = False) -> nn.Module:
    """Build EfficientNetV2-S with the custom 2-layer classification head."""
    weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_v2_s(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features, 256),
        nn.SiLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )
    return model
