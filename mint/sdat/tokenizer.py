from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import SDATConfig
from .decoder import SpectrumDecoder
from .encoder import ActionEncoder
from .quantizer import MultiScaleResidualQuantizer
from .dct import dct


class SDATTokenizer(nn.Module):
    """Spectrally Disentangled Action Tokenizer.

    forward() returns tokens + the total training loss (spectral recon +
    VQ + commitment + auxiliary L1), matching the paper's loss decomposition.
    """

    def __init__(self, cfg: SDATConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = ActionEncoder(cfg)
        self.quantizer = MultiScaleResidualQuantizer(cfg)
        self.decoder = SpectrumDecoder(cfg)

    @torch.no_grad()
    def tokenize(self, actions: torch.Tensor) -> List[torch.Tensor]:
        latent = self.encoder(actions)
        _, tokens, _ = self.quantizer(latent)
        return tokens

    def forward(self, actions: torch.Tensor) -> Dict[str, torch.Tensor]:
        latent = self.encoder(actions)
        partial_sums, tokens, vq_loss = self.quantizer(latent)

        recon = self.decoder(partial_sums[-1])
        recon_l1 = F.l1_loss(recon, actions)
        spectral = self._scalewise_spectral_loss(actions, partial_sums)

        total = (
            self.cfg.spectral_weight * spectral
            + self.cfg.vq_weight * vq_loss
            + self.cfg.recon_l1_weight * recon_l1
        )
        return {
            "tokens": tokens,
            "reconstruction": recon,
            "loss": total,
            "spectral_loss": spectral,
            "vq_loss": vq_loss,
            "recon_l1": recon_l1,
        }

    def _scalewise_spectral_loss(
        self, actions: torch.Tensor, partial_sums: List[torch.Tensor]
    ) -> torch.Tensor:
        """Decodes each scale's cumulative reconstruction and compares its DCT
        spectrum against the target on a growing low-to-high frequency band,
        so coarse scales are only penalized for getting low frequencies right.
        """
        target_spec = dct(actions.transpose(1, 2))
        num_bins = target_spec.shape[-1]
        num_scales = len(partial_sums)

        loss = actions.new_zeros(())
        for i, partial in enumerate(partial_sums):
            partial_actions = self.decoder(partial)
            pred_spec = dct(partial_actions.transpose(1, 2))
            band = max(1, round(num_bins * (i + 1) / num_scales))
            loss = loss + F.mse_loss(pred_spec[..., :band], target_spec[..., :band])
        return loss / num_scales
