from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import PolicyConfig


class MINTPolicyTransformer(nn.Module):
    """Decoder-only transformer that predicts SDAT token maps scale-by-scale.

    Each scale is predicted as a whole map in parallel, conditioned on the
    frozen perception context plus all coarser-or-equal scales. Coarser scale
    inputs are teacher-forced ground-truth token embeddings upsampled to the
    query resolution; the scale being predicted only ever sees a
    content-free (scale + position) query embedding, so its own labels never
    leak into its input.
    """

    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = cfg
        self.scales = cfg.scales

        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.scale_embed = nn.Embedding(len(cfg.scales), cfg.hidden_dim)
        self.pos_embed = nn.Embedding(max(cfg.scales), cfg.hidden_dim)
        self.bos_embed = nn.Parameter(torch.randn(1, 1, cfg.hidden_dim) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.mlp_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.backbone = nn.TransformerEncoder(layer, num_layers=cfg.num_layers)
        self.head = nn.Linear(cfg.hidden_dim, cfg.vocab_size)

    def _build_block_inputs(self, tokens: List[torch.Tensor]) -> List[torch.Tensor]:
        b = tokens[0].shape[0]
        device = tokens[0].device
        blocks = []
        prev_embed = self.bos_embed.expand(b, 1, -1)

        for i, l_k in enumerate(self.scales):
            cond = F.interpolate(prev_embed.transpose(1, 2), size=l_k, mode="nearest").transpose(1, 2)
            pos = self.pos_embed(torch.arange(l_k, device=device)).unsqueeze(0)
            scale = self.scale_embed(torch.tensor(i, device=device)).view(1, 1, -1)
            blocks.append(cond + pos + scale)
            prev_embed = self.token_embed(tokens[i])
        return blocks

    def _build_block_mask(self, ctx_len: int, block_lens: List[int], device: torch.device) -> torch.Tensor:
        total = ctx_len + sum(block_lens)
        mask = torch.zeros(total, total, device=device)
        bounds = [0, ctx_len]
        for l in block_lens:
            bounds.append(bounds[-1] + l)

        mask[:ctx_len, ctx_len:] = float("-inf")
        for i in range(len(block_lens)):
            start_i, end_i = bounds[i + 1], bounds[i + 2]
            mask[start_i:end_i, bounds[i + 2]:] = float("-inf")
        return mask

    def forward(self, perception_tokens: torch.Tensor, tokens: List[torch.Tensor]) -> List[torch.Tensor]:
        blocks = self._build_block_inputs(tokens)
        block_lens = [b.shape[1] for b in blocks]
        seq = torch.cat([perception_tokens, *blocks], dim=1)
        mask = self._build_block_mask(perception_tokens.shape[1], block_lens, seq.device)

        out = self.backbone(seq, mask=mask)

        logits = []
        start = perception_tokens.shape[1]
        for l in block_lens:
            logits.append(self.head(out[:, start:start + l]))
            start += l
        return logits

    def loss(self, perception_tokens: torch.Tensor, tokens: List[torch.Tensor]) -> torch.Tensor:
        logits = self.forward(perception_tokens, tokens)
        total = perception_tokens.new_zeros(())
        for pred, target in zip(logits, tokens):
            total = total + F.cross_entropy(pred.reshape(-1, pred.shape[-1]), target.reshape(-1))
        return total / len(logits)
