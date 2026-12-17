"""Heads for cached final or intermediate CLIP features."""
import torch
from torch import nn
from torch.nn import functional as F

from .clip_layers import BLOCK_COUNT

HEADS = ("linear", "mlp", "multi_mlp", "rine")
MULTILAYER_HEADS = ("multi_mlp", "rine")
RINE_PROJECTION_DEPTH = 2
RINE_CONTRAST_WEIGHT = 0.2
RINE_TEMPERATURE = 0.07


class MultiFeatureMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.project = nn.Linear(input_dim, hidden_dim)
        self.classifier = nn.Sequential(nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, features):
        return self.classifier(self.project(features).mean(dim=1))


def rine_projection(input_dim, hidden_dim):
    modules = [nn.Dropout()]
    for index in range(RINE_PROJECTION_DEPTH):
        modules.extend((nn.Linear(input_dim if index == 0 else hidden_dim, hidden_dim),
                        nn.ReLU(), nn.Dropout()))
    return nn.Sequential(*modules)


class RINE(nn.Module):
    """Cached-feature adaptation of Koutlis and Papadopoulos, ECCV 2024."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.proj1 = rine_projection(input_dim, hidden_dim)
        self.alpha = nn.Parameter(torch.randn(1, BLOCK_COUNT, hidden_dim))
        self.proj2 = rine_projection(hidden_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(),
            nn.Linear(hidden_dim, 1))

    def forward(self, features, return_embedding=False):
        fused = (self.alpha.softmax(dim=1) * self.proj1(features)).sum(dim=1)
        embedding = self.proj2(fused)
        logits = self.classifier(embedding)
        return (logits, embedding) if return_embedding else logits


def supervised_contrastive(embedding, labels):
    if len(labels) < 2:
        return embedding.sum() * 0
    normalized = F.normalize(embedding, dim=1)
    similarities = (normalized @ normalized.T) / RINE_TEMPERATURE
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive = (labels[:, None] == labels[None, :]) & ~diagonal
    log_partition = similarities.masked_fill(diagonal, -torch.inf).logsumexp(dim=1)
    log_probability = similarities - log_partition[:, None]
    return -(log_probability.masked_fill(~positive, 0).sum(dim=1)
             / positive.sum(dim=1).clamp_min(1)).mean()


def build_head(name, input_dim=768, hidden_dim=256):
    if input_dim < 1 or hidden_dim < 1:
        raise ValueError("Feature dimensions must be positive")
    if name == "linear":
        return nn.Linear(input_dim, 1)
    if name == "mlp":
        return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                             nn.Linear(hidden_dim, 1))
    if name == "multi_mlp":
        return MultiFeatureMLP(input_dim, hidden_dim)
    if name == "rine":
        return RINE(input_dim, hidden_dim)
    raise ValueError(f"Unknown head: {name}; choose from {HEADS}")
