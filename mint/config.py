from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class SDATConfig:
    action_horizon: int = 16
    action_dim: int = 7
    translation_dim: int = 3
    rotation_dim: int = 3
    gripper_dim: int = 1
    hidden_dim: int = 128
    code_dim: int = 32
    codebook_size: int = 512
    scales: List[int] = field(default_factory=lambda: [1, 2, 4])
    ema_ratio: float = 0.99
    commitment_weight: float = 0.25
    vq_weight: float = 1.0
    spectral_weight: float = 1.0
    recon_l1_weight: float = 1.0


@dataclass
class SDATTrainConfig:
    batch_size: int = 1024
    lr: float = 3e-5
    weight_decay: float = 0.01


@dataclass
class PolicyConfig:
    # Verified against arxiv 2602.08602 v1 and v3 (Table VI): the paper
    # really does state hidden_dim=256, num_heads=12, mlp_dim=1024, 8 layers,
    # "~30M params" -- this is an inconsistency in the published paper, not a
    # transcription error. 256/12 isn't an integer head_dim, and the standard
    # transformer param formula gives ~6.6M (SDAT + policy combined: ~6.8M),
    # not 30M. num_heads=8 here is a placeholder so the code runs; the real
    # per-head split (and whatever accounts for the other ~23M params) is
    # unspecified by the paper.
    num_layers: int = 8
    num_heads: int = 8
    hidden_dim: int = 256
    mlp_dim: int = 1024
    vocab_size: int = 512
    scales: List[int] = field(default_factory=lambda: [1, 2, 4])
    lang_dim: int = 768
    dropout: float = 0.1


@dataclass
class PolicyTrainConfig:
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
