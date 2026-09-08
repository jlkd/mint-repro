from typing import List

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, Dinov2Model, SiglipVisionModel


class FrozenVisionLanguageEncoder(nn.Module):
    """Frozen SigLIP + DINOv2 vision backbone (concatenated, not cross-attended)
    plus a frozen BERT language encoder injected via FiLM.

    NOTE: this uses plain HF checkpoints as a standalone stand-in. For exact
    weight parity with the paper's encoder, swap this for the `prismatic`
    package's `prism-dinosiglip-224px` loader instead.
    """

    def __init__(
        self,
        siglip_name: str = "google/siglip-base-patch16-224",
        dinov2_name: str = "facebook/dinov2-base",
        bert_name: str = "bert-base-uncased",
        proj_dim: int = 256,
    ):
        super().__init__()
        self.siglip = SiglipVisionModel.from_pretrained(siglip_name)
        self.dinov2 = Dinov2Model.from_pretrained(dinov2_name)
        self.bert = AutoModel.from_pretrained(bert_name)
        self.tokenizer = AutoTokenizer.from_pretrained(bert_name)

        for module in (self.siglip, self.dinov2, self.bert):
            module.eval()
            for p in module.parameters():
                p.requires_grad_(False)

        vis_dim = self.siglip.config.hidden_size + self.dinov2.config.hidden_size
        self.vision_proj = nn.Linear(vis_dim, proj_dim)
        self.film = nn.Linear(self.bert.config.hidden_size, proj_dim * 2)

    @torch.no_grad()
    def _encode_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        siglip_feats = self.siglip(pixel_values=pixel_values).last_hidden_state
        dino_feats = self.dinov2(pixel_values=pixel_values).last_hidden_state
        n = min(siglip_feats.shape[1], dino_feats.shape[1])
        return torch.cat([siglip_feats[:, :n], dino_feats[:, :n]], dim=-1)

    @torch.no_grad()
    def _encode_language(self, instructions: List[str], device: torch.device) -> torch.Tensor:
        tokens = self.tokenizer(instructions, padding=True, truncation=True, return_tensors="pt")
        tokens = {k: v.to(device) for k, v in tokens.items()}
        return self.bert(**tokens).last_hidden_state.mean(dim=1)

    def forward(self, pixel_values: torch.Tensor, instructions: List[str]) -> torch.Tensor:
        vision_feats = self.vision_proj(self._encode_vision(pixel_values))
        lang_feats = self._encode_language(instructions, pixel_values.device)
        gamma, beta = self.film(lang_feats).chunk(2, dim=-1)
        return vision_feats * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
