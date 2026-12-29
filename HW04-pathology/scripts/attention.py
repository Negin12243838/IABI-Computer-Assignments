"""Attention extraction shared by localization and heatmaps."""
import numpy as np
import torch

from config import cfg


@torch.no_grad()
def raw_attention(model, features: torch.Tensor, device=cfg.DEVICE) -> np.ndarray:
    """Raw (pre-softmax) attention logit A for every patch of a bag, shape (N,).

    softmax is monotonic, so the highest A is the most attended patch.
    """
    model.eval()
    A = model(features.to(device), label=None, instance_eval=False)["A_raw"]
    return A.squeeze(0).cpu().numpy()


def relative_attention(A: np.ndarray) -> np.ndarray:
    """softmax(A) * N: 1.0 means uniform attention, comparable across bag sizes."""
    e = np.exp(A - A.max())
    return e / e.sum() * len(A)
