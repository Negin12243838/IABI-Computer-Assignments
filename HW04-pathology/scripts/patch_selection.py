"""Patch selection for the top-k ablation.

attention_guided_topk: pass 1 scores ALL patches with the cheap feature_proj + attention_net,
    pass 2 runs the full model on the k patches with the highest attention.
random_topk: baseline, k random patches and no scoring pass.

Both return (results, info): results is the model output, info is
{"n_patches", "score_time", "agg_time"} (seconds). k=None (or k >= N) keeps every patch.
Use label=None, instance_eval=False when calling the model.

"""
import time

import numpy as np
import torch


def _clock(device) -> float:
    """Current time; on CUDA first wait for the queued (asynchronous) GPU work to finish."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def attention_guided_topk(model, features, k, device):
    model.eval()
    features = features.to(device)
    t0 = _clock(device)
    if k is not None and k < features.shape[0]:
        # pass 1: attention score of every patch, keep the k highest
        A, _ = model.attention_net(model.feature_proj(features))            # (N, 1)
        features = features[torch.topk(A[:, 0], k).indices]
    t1 = _clock(device)
    results = model(features, label=None, instance_eval=False)              # pass 2: full model
    t2 = _clock(device)
    return results, {"n_patches": features.shape[0], "score_time": t1 - t0, "agg_time": t2 - t1}


@torch.no_grad()
def random_topk(model, features, k, device, seed=None):
    model.eval()
    features = features.to(device)
    n = features.shape[0]
    t0 = _clock(device)                 # sampling + gather count as aggregation time (no scoring pass)
    if k is not None and k < n:
        keep = np.sort(np.random.default_rng(seed).choice(n, size=k, replace=False))
        features = features[torch.from_numpy(keep).to(device)]
    results = model(features, label=None, instance_eval=False)
    t1 = _clock(device)
    return results, {"n_patches": features.shape[0], "score_time": 0.0, "agg_time": t1 - t0}
