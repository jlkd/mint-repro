import math

import torch


def dct_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    k = torch.arange(n, device=device, dtype=dtype).unsqueeze(0)
    i = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)
    basis = torch.cos(math.pi / n * (i + 0.5) * k)
    basis[:, 0] *= 1.0 / math.sqrt(2.0)
    return basis * math.sqrt(2.0 / n)


def dct(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal DCT-II along the last dimension of x."""
    n = x.shape[-1]
    m = dct_matrix(n, device=x.device, dtype=x.dtype)
    return x @ m
