"""CLAM single-branch (Lu et al., 2021) with an optional hard-instance loss.

    bag of patch features -> projection -> gated attention -> weighted sum -> slide logits

Instance loss (INSTANCE_LOSS_TYPE in config.py): "ce" (original CLAM), "margin" (hardest
pair only) or "both" (weighted mix).

Your job: fill in every TODO. The other files use the names below, so please keep them.

    model.feature_proj, model.attention_net, model.classifier,
    model.instance_classifiers, model.instance_ce_loss_fn

    model(x, label, instance_eval) -> dict with
        "logits" (1, C) | "Y_prob" (1, C) | "Y_hat" (1,) | "A_raw" (1, N) = attention before softmax
        "instance_loss" (scalar), only if instance_eval and a label is given

"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import cfg


class AttnNetGated(nn.Module):
    """Gated attention (Ilse et al., 2018): A = w^T ( tanh(V_a x) * sigmoid(V_b x) )."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: bool = True, n_classes: int = 1):
        super().__init__()
        drop = [nn.Dropout(0.25)] if dropout else []
        self.attention_a = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.Tanh(), *drop)      # content
        self.attention_b = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.Sigmoid(), *drop)   # gate
        self.attention_c = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        # x: (N, in_dim) -> A: (N, n_classes) un-normalised attention scores; x is passed through.
        A = self.attention_c(self.attention_a(x) * self.attention_b(x))
        return A, x


class CLAM_SB(nn.Module):
    def __init__(
        self,
        in_dim: int = cfg.FEATURE_DIM,
        hidden_dim: int = cfg.ATTN_HIDDEN_DIM,
        n_classes: int = cfg.N_CLASSES,
        k_sample: int = cfg.K_SAMPLE,
        dropout: bool = cfg.ATTN_DROPOUT,
        instance_loss_type: str = cfg.INSTANCE_LOSS_TYPE,
    ):
        super().__init__()
        self.k_sample = k_sample
        self.n_classes = n_classes
        self.instance_loss_type = instance_loss_type

        self.feature_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(cfg.FEATURE_PROJ_DROPOUT))
        # one attention branch shared by all classes (single-branch CLAM)
        self.attention_net = AttnNetGated(hidden_dim, hidden_dim // 2, dropout=dropout, n_classes=1)
        self.classifier = nn.Linear(hidden_dim, n_classes)
        # one "is this patch evidence for class c?" head per class
        self.instance_classifiers = nn.ModuleList(nn.Linear(hidden_dim, 2) for _ in range(n_classes))
        self.instance_ce_loss_fn = nn.CrossEntropyLoss()

    # In the three losses below: A is the (1, N) softmax attention, h the (N, hidden_dim)
    # patch embeddings, classifier one of self.instance_classifiers.

    def _instance_loss_ce(self, A, h, classifier):
        # Pseudo-labels from the attention ranking: the k most attended patches are positive (1),
        # the k least attended negative (0). k shrinks for bags smaller than k_sample.
        k = min(self.k_sample, A.shape[1])
        top = torch.topk(A, k, dim=1).indices[0]
        bottom = torch.topk(-A, k, dim=1).indices[0]
        logits = classifier(h[torch.cat([top, bottom])])
        targets = torch.cat([torch.ones(k), torch.zeros(k)]).long().to(h.device)
        return self.instance_ce_loss_fn(logits, targets)

    def _instance_loss_margin(self, A, h, classifier, margin: float = cfg.HARD_MARGIN):
        # Hardest pair only: the class-1 score of the most attended patch must beat that of the
        # least attended one by `margin`:  max(0, margin - (s_top - s_bottom)).
        s_top = classifier(h[A.argmax(dim=1)])[:, 1]
        s_bottom = classifier(h[A.argmin(dim=1)])[:, 1]
        return F.margin_ranking_loss(s_top, s_bottom, torch.ones_like(s_top), margin=margin)

    def _instance_loss(self, A, h, classifier):
        kind = self.instance_loss_type
        if kind == "ce":
            return self._instance_loss_ce(A, h, classifier)
        if kind == "margin":
            return self._instance_loss_margin(A, h, classifier)
        if kind == "both":
            w = cfg.MARGIN_LOSS_WEIGHT      # share of the margin loss
            return ((1 - w) * self._instance_loss_ce(A, h, classifier)
                    + w * self._instance_loss_margin(A, h, classifier))
        raise ValueError(f"unknown instance_loss_type {kind!r}: use 'ce', 'margin' or 'both'")

    def forward(self, x, label=None, instance_eval: bool = True):
        """x: (N, in_dim), one bag. label: tensor of shape (1,). Returns the dict described above."""
        h = self.feature_proj(x)                    # (N, hidden_dim)
        A, h = self.attention_net(h)                # (N, 1)
        A_raw = A.transpose(0, 1)                   # (1, N)
        A = F.softmax(A_raw, dim=1)                 # attention weights over the patches
        M = A @ h                                   # (1, hidden_dim) slide representation
        logits = self.classifier(M)

        results = {"logits": logits, "Y_prob": F.softmax(logits, dim=1),
                   "Y_hat": logits.argmax(dim=1), "A_raw": A_raw}
        if instance_eval and label is not None:
            # only the instance classifier of the bag's true class is trained (in-the-class branch)
            results["instance_loss"] = self._instance_loss(A, h, self.instance_classifiers[int(label)])
        return results
