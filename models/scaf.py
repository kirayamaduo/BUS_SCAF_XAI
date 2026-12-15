"""Parallel Spatial-Channel Attention Fusion (SCAF) module.

Implements Equations (3-1) to (3-3) of the CHC 6096 Project Proposal:
- Parallel channel attention branch using spatial AvgPool + MaxPool and shared MLP
- Parallel spatial attention branch using channel Avg + Max and 7x7 convolution
- Per-level learnable scalar fusion weight rho_l = sigmoid(theta_l)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ParallelSCAF(nn.Module):
    """Parallel Spatial-Channel Attention Fusion gate for U-Net skip connections."""

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        spatial_kernel: int = 7,
        init_theta: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        # Shared bottleneck MLP g_l for channel attention (Eq. 3-1)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        # 7x7 padded convolution K_l for spatial attention (Eq. 3-2)
        padding = spatial_kernel // 2
        self.spatial_conv = nn.Conv2d(
            2, 1, kernel_size=spatial_kernel, padding=padding, bias=False
        )
        # Learnable fusion scalar theta_l -> rho_l = sigmoid(theta_l) (Eq. 3-3)
        self.theta = nn.Parameter(torch.tensor(float(init_theta)))

    @property
    def rho(self) -> torch.Tensor:
        return torch.sigmoid(self.theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel gate a_{i,l} in (0, 1), shape [B, C, 1, 1]
        avg_s = x.mean(dim=(2, 3), keepdim=True)
        max_s = x.amax(dim=(2, 3), keepdim=True)
        a_gate = torch.sigmoid(self.channel_mlp(avg_s) + self.channel_mlp(max_s))

        # Spatial gate b_{i,l} in (0, 1), shape [B, 1, H, W]
        avg_c = x.mean(dim=1, keepdim=True)
        max_c = x.amax(dim=1, keepdim=True)
        b_gate = torch.sigmoid(self.spatial_conv(torch.cat([avg_c, max_c], dim=1)))

        # Learned parallel fusion in (0, 1)
        rho = torch.sigmoid(self.theta)
        fused_gate = rho * a_gate + (1.0 - rho) * b_gate
        return x * fused_gate
