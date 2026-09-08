import torch
import torch.nn.functional as F


def intent_based_ensemble(
    action_chunks: torch.Tensor,
    intent_tokens: torch.Tensor,
    current_intent: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """Weighted-average overlapping action-chunk predictions by how similar
    each one's intent token is to the current intent (inference-time only).

    action_chunks: (N, H, D) predictions from the last N timesteps
    intent_tokens: (N, C) intent embedding recorded at each of those timesteps
    current_intent: (C,) intent embedding at the current timestep
    beta: softmax temperature
    """
    sims = F.cosine_similarity(intent_tokens, current_intent.unsqueeze(0), dim=-1)
    weights = F.softmax(sims / beta, dim=0)
    return torch.einsum("n,nhd->hd", weights, action_chunks)
