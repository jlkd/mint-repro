import math

import torch
import torch.nn as nn

from ..config import SDATConfig


class SpectrumDecoder(nn.Module):
    """Decodes a (B, C, finest_L) quantized feature map back into an action chunk."""

    def __init__(self, cfg: SDATConfig):
        super().__init__()
        finest_scale = max(cfg.scales)
        num_upsamples = int(math.log2(cfg.action_horizon // finest_scale))

        layers = []
        in_ch = cfg.code_dim
        for _ in range(num_upsamples):
            layers += [
                nn.ConvTranspose1d(in_ch, cfg.hidden_dim, kernel_size=4, stride=2, padding=1),
                nn.GELU(),
            ]
            in_ch = cfg.hidden_dim
        layers += [nn.Conv1d(in_ch, cfg.action_dim, kernel_size=3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, quantized: torch.Tensor) -> torch.Tensor:
        return self.net(quantized).transpose(1, 2)
