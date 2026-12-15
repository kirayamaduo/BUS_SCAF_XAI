"""ResNet-34 Multi-Task SCAF-UNet with Differentiable Mask-Guided Pooling.

Supports all six controlled ablation configurations (E1-E6):
- E1: Segmentation-only U-Net (standard skips)
- E2: Classification-only encoder (GAP + MLP)
- E3: Joint model (standard skips + GAP)
- E4: Joint model + SCAF skips + GAP
- E5: Joint model + standard skips + Differentiable Mask-Guided Pooling
- E6: Full joint model + SCAF skips + Differentiable Mask-Guided Pooling
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

from models.scaf import ParallelSCAF


@dataclass
class ModelConfig:
    experiment: str = "E6"
    task_mode: str = "joint"  # "seg", "cls", "joint"
    use_scaf: bool = True
    use_mask_pooling: bool = True
    pretrained: bool = True
    eps_g: float = 1e-4
    dropout: float = 0.2


ABLATION_PRESETS: Dict[str, ModelConfig] = {
    "E1": ModelConfig("E1", task_mode="seg", use_scaf=False, use_mask_pooling=False),
    "E2": ModelConfig("E2", task_mode="cls", use_scaf=False, use_mask_pooling=False),
    "E3": ModelConfig("E3", task_mode="joint", use_scaf=False, use_mask_pooling=False),
    "E4": ModelConfig("E4", task_mode="joint", use_scaf=True, use_mask_pooling=False),
    "E5": ModelConfig("E5", task_mode="joint", use_scaf=False, use_mask_pooling=True),
    "E6": ModelConfig("E6", task_mode="joint", use_scaf=True, use_mask_pooling=True),
}


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.conv(x)


class SCAFMultiTaskUNet(nn.Module):
    """Unified ResNet-34 encoder-decoder supporting E1-E6 ablation configurations."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        weights = ResNet34_Weights.DEFAULT if cfg.pretrained else None
        backbone = resnet34(weights=weights)

        # Shared ResNet-34 encoder stages
        # s1: [B, 64, H/2, W/2], s2: [B, 64, H/4, W/4], s3: [B, 128, H/8, W/8],
        # s4: [B, 256, H/16, W/16], f_b: [B, 512, H/32, W/32]
        self.enc_stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.enc_pool = backbone.maxpool
        self.enc_layer1 = backbone.layer1
        self.enc_layer2 = backbone.layer2
        self.enc_layer3 = backbone.layer3
        self.enc_layer4 = backbone.layer4

        # Optional parallel SCAF skip modules (levels 1..4)
        self.scaf_blocks = nn.ModuleList(
            [ParallelSCAF(ch) for ch in (64, 64, 128, 256)]
            if (cfg.use_scaf and cfg.task_mode in ("seg", "joint"))
            else []
        )

        # Segmentation decoder (present in E1, E3, E4, E5, E6)
        if cfg.task_mode in ("seg", "joint"):
            self.dec4 = DecoderBlock(512, 256, 256)  # -> H/16
            self.dec3 = DecoderBlock(256, 128, 128)  # -> H/8
            self.dec2 = DecoderBlock(128, 64, 64)    # -> H/4 (penultimate D_2 for Seg Grad-CAM)
            self.dec1 = DecoderBlock(64, 64, 32)     # -> H/2
            self.final_up = nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, kernel_size=1),
            )

        # Classification head (present in E2, E3, E4, E5, E6)
        if cfg.task_mode in ("cls", "joint"):
            self.cls_head = nn.Sequential(
                nn.Linear(512, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(p=cfg.dropout),
                nn.Linear(128, 2),
            )

    def get_scaf_rhos(self) -> Dict[str, float]:
        return {f"level_{i+1}": float(b.rho.detach().cpu()) for i, b in enumerate(self.scaf_blocks)}

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        input_size = x.shape[-2:]

        # Shared encoder
        s1 = self.enc_stem(x)              # [B, 64, H/2, W/2]
        s2 = self.enc_layer1(self.enc_pool(s1))  # [B, 64, H/4, W/4]
        s3 = self.enc_layer2(s2)           # [B, 128, H/8, W/8]
        s4 = self.enc_layer3(s3)           # [B, 256, H/16, W/16]
        f_b = self.enc_layer4(s4)          # [B, 512, H/32, W/32]

        out: Dict[str, torch.Tensor] = {}
        if return_features:
            out["bottleneck"] = f_b

        seg_prob: Optional[torch.Tensor] = None
        if self.cfg.task_mode in ("seg", "joint"):
            skips = [s1, s2, s3, s4]
            if self.cfg.use_scaf:
                skips = [blk(s) for blk, s in zip(self.scaf_blocks, skips)]
            s1_g, s2_g, s3_g, s4_g = skips

            d4 = self.dec4(f_b, s4_g)
            d3 = self.dec3(d4, s3_g)
            d2 = self.dec2(d3, s2_g)       # Penultimate decoder tensor for Seg Grad-CAM
            d1 = self.dec1(d2, s1_g)
            d0 = F.interpolate(d1, size=input_size, mode="bilinear", align_corners=False)
            seg_logits = self.final_up(d0)  # [B, 1, H, W]
            seg_prob = torch.sigmoid(seg_logits)

            out["seg_logits"] = seg_logits
            out["seg_prob"] = seg_prob
            if return_features:
                out["dec_penultimate"] = d2

        if self.cfg.task_mode in ("cls", "joint"):
            if self.cfg.use_mask_pooling and seg_prob is not None:
                # Differentiable mask-guided spatial pooling (Eq. 3-5)
                q = F.interpolate(seg_prob, size=f_b.shape[-2:], mode="area")
                w = q + self.cfg.eps_g
                pooled = (f_b * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3))
            else:
                # Standard global average pooling
                pooled = f_b.mean(dim=(2, 3))

            cls_logits = self.cls_head(pooled)  # [B, 2]
            out["cls_logits"] = cls_logits
            out["cls_prob"] = F.softmax(cls_logits, dim=1)[:, 1]

        return out


def build_model(experiment: str = "E6", pretrained: bool = True) -> SCAFMultiTaskUNet:
    if experiment not in ABLATION_PRESETS:
        raise ValueError(f"Unknown experiment {experiment}; choose from {list(ABLATION_PRESETS)}")
    base = ABLATION_PRESETS[experiment]
    cfg = ModelConfig(
        experiment=base.experiment,
        task_mode=base.task_mode,
        use_scaf=base.use_scaf,
        use_mask_pooling=base.use_mask_pooling,
        pretrained=pretrained,
    )
    return SCAFMultiTaskUNet(cfg)
