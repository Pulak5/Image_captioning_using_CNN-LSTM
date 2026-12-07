from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


class CNNEncoder(nn.Module):
    """ResNet-50 spatial feature extractor producing a 14x14 grid of 2048-d vectors."""

    def __init__(
        self,
        encoded_image_size: int = 14,
        fine_tune: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.encoded_image_size = encoded_image_size

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        resnet = resnet50(weights=weights)
        # Remove final AdaptiveAvgPool2d and Linear classification head
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)
        self.adaptive_pool = nn.AdaptiveAvgPool2d(
            (encoded_image_size, encoded_image_size)
        )

        self.fine_tune(enable=fine_tune)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images of shape (B, 3, 224, 224) into (B, 196, 2048)."""
        features = self.resnet(images)  # (B, 2048, H', W')
        features = self.adaptive_pool(features)  # (B, 2048, 14, 14)
        features = features.permute(0, 2, 3, 1)  # (B, 14, 14, 2048)
        batch_size = features.size(0)
        encoder_dim = features.size(-1)
        return features.reshape(batch_size, -1, encoder_dim)  # (B, 196, 2048)

    def fine_tune(self, enable: bool = True) -> None:
        """Freeze all parameters by default; unfreeze only ResNet layer4 if enabled."""
        for param in self.resnet.parameters():
            param.requires_grad = False

        if enable:
            # children()[7] corresponds to ResNet's final conv block (layer4)
            children = list(self.resnet.children())
            for child in children[7:]:
                for param in child.parameters():
                    param.requires_grad = True
