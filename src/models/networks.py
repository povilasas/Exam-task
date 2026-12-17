"""Dense autoencoder (S-A, [1, 3]) and interpolation network IDNN (S-B, [5])."""
import numpy as np
import torch
from torch import nn

from .. import config as C


def mlp(sizes):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class AutoEncoder(nn.Module):
    """n frames in, the same n frames out; hidden-hidden-bottleneck-hidden-hidden (64-64-8-64-64 in [1])."""

    def __init__(self, frames, hidden, bottleneck, F=C.N_MELS):
        super().__init__()
        self.frames = frames
        d = frames * F
        self.net = mlp([d, hidden, hidden, bottleneck, hidden, hidden, d])

    def offsets(self):
        return np.arange(self.frames)

    def split(self, w):  # w: (B, n, F) -> input, target
        flat = w.reshape(w.shape[0], -1)
        return flat, flat

    def forward(self, x):
        return self.net(x)


class IDNN(nn.Module):
    """c context frames (c/2 each side) -> middle frame; hidden-hidden/2-bottleneck-hidden/2-hidden (64-32-16-32-64 in [5])."""

    def __init__(self, context, hidden, bottleneck, F=C.N_MELS):
        super().__init__()
        assert context % 2 == 0
        self.context = context
        self.half = context // 2
        h2 = max(hidden // 2, 1)
        self.net = mlp([context * F, hidden, h2, bottleneck, h2, hidden, F])

    def offsets(self):
        return np.arange(self.context + 1)

    def split(self, w):  # w: (B, c+1, F)
        mid = self.half
        ctx = torch.cat([w[:, :mid], w[:, mid + 1:]], dim=1).reshape(w.shape[0], -1)
        return ctx, w[:, mid]

    def forward(self, x):
        return self.net(x)


def build(method, cfg):
    if method == "S-A":
        return AutoEncoder(cfg["frames"], cfg["hidden"], cfg["bottleneck"])
    if method == "S-B":
        return IDNN(cfg["context"], cfg["hidden"], cfg["bottleneck"])
    raise ValueError(method)
