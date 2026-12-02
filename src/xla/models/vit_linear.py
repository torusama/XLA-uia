"""ViT-B/16 with a point-wise linear segmentation decoder (Segmenter Linear)."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ViT_B_16_Weights, vit_b_16


class LinearViT(nn.Module):
    """Binary adaptation of Segmenter's Linear Decoder on torchvision ViT-B/16."""

    ARCHITECTURE = "LinearViT"

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = vit_b_16(weights=weights)
        self.backbone.heads = nn.Identity()
        self.head = nn.Linear(self.backbone.hidden_dim, 1)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        patches = self.backbone.conv_proj(image)
        tokens = patches.flatten(2).transpose(1, 2)
        cls = self.backbone.class_token.expand(image.size(0), -1, -1)
        encoded = self.backbone.encoder(torch.cat((cls, tokens), dim=1))[:, 1:]
        patch_logits = self.head(encoded)
        grid = patch_logits.transpose(1, 2).reshape(
            image.size(0), 1, patches.size(2), patches.size(3)
        )
        return F.interpolate(grid, size=image.shape[-2:], mode="bilinear", align_corners=False)
