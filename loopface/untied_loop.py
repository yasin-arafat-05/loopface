#
# LoopFace Author:
# Copyright (c) 2026 Yasin Arafat Licensed under the MIT License, see LICENSE
#
"""Control experiments for the weight-tied loop (loop.LoopFace).

UntiedLoopFace   : n different blocks applied once each, h = B_t(h + p). Same MACs, depth and
                   receptive field as the tied loop at L = n; only the weight sharing is removed.
PerLevelLoopFace : the tied loop, but P3, P4 and P5 each have their own block
                   (about as many parameters as SSH).

Both keep the interface of LoopFace: feats = [P3, P4, P5] -> same list, same shapes."""
import random

import torch
import torch.nn as nn

from loopface.loop import LoopBlock, LoopFace


class UntiedLoopFace(nn.Module):
    def __init__(self, channels=64, n_layers=4, act="prelu"):
        super().__init__()
        self.n_layers = int(n_layers)
        self.blocks = nn.ModuleList([LoopBlock(channels, act) for _ in range(self.n_layers)])

    def _stack(self, p):
        h = torch.zeros_like(p)
        for block in self.blocks:
            h = block(h + p)                  # same input injection as the tied loop
        return h

    def forward(self, feats, L=None):
        # The depth is fixed by the weights, so any other L would be a silent mistake.
        if L is not None and L != self.n_layers:
            raise ValueError(f"UntiedLoopFace has {self.n_layers} layers, got L={L}")
        return [self._stack(p) for p in feats]


class PerLevelLoopFace(nn.Module):
    def __init__(self, channels=64, train_L=(1, 6), test_L=4, n_levels=3, act="prelu"):
        super().__init__()
        self.loops = nn.ModuleList([LoopFace(channels, train_L=train_L, test_L=test_L, act=act)
                                    for _ in range(n_levels)])
        self.train_L, self.test_L = tuple(train_L), test_L

    def forward(self, feats, L=None):
        if L is None:                         # one L for all levels, as in LoopFace
            L = random.randint(*self.train_L) if self.training else self.test_L
        return [loop([p], L)[0] for loop, p in zip(self.loops, feats)]

    