from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import SDATConfig


class MultiScaleResidualQuantizer(nn.Module):
    """VAR-style coarse-to-fine residual quantization over a shared codebook.

    The codebook is updated via EMA (Table V's "EMA ratio: 0.99"), not
    gradient descent -- training it with a plain MSE codebook loss let the
    encoder's output norm and the codebook drift apart and diverge (observed:
    vq_loss went 0.003 -> 218 over 500 steps on real LIBERO data). EMA is the
    standard VQ-VAE fix: only the commitment loss backprops into the encoder,
    while the codebook itself tracks an exponential moving average of the
    encoder outputs assigned to each code.
    """

    def __init__(self, cfg: SDATConfig):
        super().__init__()
        self.scales = cfg.scales
        self.code_dim = cfg.code_dim
        self.codebook_size = cfg.codebook_size
        self.commitment_weight = cfg.commitment_weight
        self.decay = cfg.ema_ratio

        codebook = torch.randn(cfg.codebook_size, cfg.code_dim) * 0.02
        self.register_buffer("codebook", codebook)
        self.register_buffer("ema_cluster_size", torch.zeros(cfg.codebook_size))
        self.register_buffer("ema_embed_avg", codebook.clone())

    def _quantize(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # z: (B, L, C)
        flat = z.reshape(-1, self.code_dim)
        dist = (
            flat.pow(2).sum(1, keepdim=True)
            - 2 * flat @ self.codebook.t()
            + self.codebook.pow(2).sum(1)
        )
        indices = dist.argmin(dim=1)
        quantized = self.codebook[indices].view_as(z)

        if self.training:
            self._ema_update(flat.detach(), indices)

        return quantized, indices.view(z.shape[0], z.shape[1])

    @torch.no_grad()
    def _ema_update(self, flat: torch.Tensor, indices: torch.Tensor) -> None:
        one_hot = F.one_hot(indices, self.codebook_size).type(flat.dtype)
        cluster_size = one_hot.sum(0)
        embed_sum = one_hot.t() @ flat

        self.ema_cluster_size.mul_(self.decay).add_(cluster_size, alpha=1 - self.decay)
        self.ema_embed_avg.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)

        n = self.ema_cluster_size.sum()
        smoothed_size = (self.ema_cluster_size + 1e-5) / (n + self.codebook_size * 1e-5) * n
        self.codebook.copy_(self.ema_embed_avg / smoothed_size.unsqueeze(1))

    def forward(
        self, latent: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
        # latent: (B, C, L) continuous feature at the finest resolution
        b, c, finest_l = latent.shape
        residual = latent
        quantized_sum = torch.zeros_like(latent)
        partial_sums: List[torch.Tensor] = []
        tokens: List[torch.Tensor] = []
        vq_loss = latent.new_zeros(())
        commit_loss = latent.new_zeros(())

        for l_k in self.scales:
            down = F.interpolate(residual, size=l_k, mode="area").transpose(1, 2)
            quantized, indices = self._quantize(down)
            vq_loss = vq_loss + F.mse_loss(quantized.detach(), down.detach())
            commit_loss = commit_loss + F.mse_loss(down, quantized.detach())

            quantized_st = (down + (quantized - down).detach()).transpose(1, 2)
            up = F.interpolate(quantized_st, size=finest_l, mode="nearest")

            quantized_sum = quantized_sum + up
            residual = residual - up
            partial_sums.append(quantized_sum)
            tokens.append(indices)

        loss = self.commitment_weight * commit_loss
        return partial_sums, tokens, loss
