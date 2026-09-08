import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from mint.config import PolicyConfig, SDATConfig
from mint.ensemble import intent_based_ensemble
from mint.policy.transformer import MINTPolicyTransformer
from mint.sdat.tokenizer import SDATTokenizer


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch = 4

    sdat_cfg = SDATConfig()  # Table V defaults: codebook 512, code_dim 32, horizon 16, scales [1,2,4]
    tokenizer = SDATTokenizer(sdat_cfg).to(device)

    actions = torch.randn(batch, sdat_cfg.action_horizon, sdat_cfg.action_dim, device=device)
    out = tokenizer(actions)
    print("SDAT token shapes:", [t.shape for t in out["tokens"]])
    print("SDAT reconstruction shape:", out["reconstruction"].shape)
    print(
        f"SDAT loss={out['loss'].item():.4f} "
        f"spectral={out['spectral_loss'].item():.4f} "
        f"vq={out['vq_loss'].item():.4f} "
        f"l1={out['recon_l1'].item():.4f}"
    )
    out["loss"].backward()
    print("SDAT backward OK")

    policy_cfg = PolicyConfig()  # Table VI defaults: 8 layers, 12 heads, width 256, mlp 1024
    policy = MINTPolicyTransformer(policy_cfg).to(device)

    n_ctx = 32
    perception_tokens = torch.randn(batch, n_ctx, policy_cfg.hidden_dim, device=device)
    tokens = [t.detach() for t in out["tokens"]]

    logits = policy(perception_tokens, tokens)
    print("Policy logits shapes:", [l.shape for l in logits])

    policy_loss = policy.loss(perception_tokens, tokens)
    print(f"Policy cross-entropy loss={policy_loss.item():.4f}")
    policy_loss.backward()
    print("Policy backward OK")

    n_history = 5
    action_chunks = torch.randn(n_history, sdat_cfg.action_horizon, sdat_cfg.action_dim, device=device)
    intent_tokens = torch.randn(n_history, policy_cfg.hidden_dim, device=device)
    current_intent = torch.randn(policy_cfg.hidden_dim, device=device)
    ensembled = intent_based_ensemble(action_chunks, intent_tokens, current_intent, beta=0.5)
    print("Ensembled action chunk shape:", ensembled.shape)

    n_params_policy = sum(p.numel() for p in policy.parameters())
    print(f"Policy transformer param count: {n_params_policy / 1e6:.2f}M")

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
