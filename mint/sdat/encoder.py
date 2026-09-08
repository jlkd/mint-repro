import math

import torch
import torch.nn as nn

from ..config import SDATConfig


class GroupCNN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActionEncoder(nn.Module):
    """Maps an action chunk (B, H, D) to a continuous latent (B, C, L)."""

    def __init__(self, cfg: SDATConfig):
        super().__init__()
        self.cfg = cfg
        group_dim = cfg.hidden_dim // 3

        self.trans_mlp = nn.Sequential(nn.Linear(cfg.translation_dim, group_dim), nn.GELU())
        self.rot_mlp = nn.Sequential(nn.Linear(cfg.rotation_dim, group_dim), nn.GELU())
        self.grip_mlp = nn.Sequential(nn.Linear(cfg.gripper_dim, group_dim), nn.GELU())

        self.trans_cnn = GroupCNN(group_dim)
        self.rot_cnn = GroupCNN(group_dim)
        self.grip_cnn = GroupCNN(group_dim)

        finest_scale = max(cfg.scales)
        assert cfg.action_horizon % finest_scale == 0, "horizon must divide evenly by the finest scale"
        num_downsamples = int(math.log2(cfg.action_horizon // finest_scale))

        fused_dim = group_dim * 3
        layers = []
        in_ch = fused_dim
        for _ in range(num_downsamples):
            layers += [nn.Conv1d(in_ch, cfg.hidden_dim, kernel_size=4, stride=2, padding=1), nn.GELU()]
            in_ch = cfg.hidden_dim
        layers += [nn.Conv1d(in_ch, cfg.code_dim, kernel_size=3, padding=1)]
        self.temporal_cnn = nn.Sequential(*layers)

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        trans, rot, grip = actions.split(
            [self.cfg.translation_dim, self.cfg.rotation_dim, self.cfg.gripper_dim], dim=-1
        )
        trans = self.trans_cnn(self.trans_mlp(trans).transpose(1, 2))
        rot = self.rot_cnn(self.rot_mlp(rot).transpose(1, 2))
        grip = self.grip_cnn(self.grip_mlp(grip).transpose(1, 2))

        fused = torch.cat([trans, rot, grip], dim=1)
        return self.temporal_cnn(fused)
