"""Implemented heads; multi-layer features and RINE remain team work items."""
from torch import nn


def build_head(name, input_dim=768, hidden_dim=256):
    if input_dim < 1 or hidden_dim < 1:
        raise ValueError("Feature dimensions must be positive")
    if name == "linear":
        return nn.Linear(input_dim, 1)
    if name == "mlp":
        # Same architecture as the previously tested plain MLP, without LBR.
        return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                             nn.Linear(hidden_dim, 1))
    raise ValueError(f"Unknown implemented head: {name}; choose linear or mlp")
