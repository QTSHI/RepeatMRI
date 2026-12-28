"""Inference adapters for the M4Raw v20230206 denoising checkpoints.

Independent PyTorch implementation for single-channel 256 x 256 RSS slices.
Layer names follow Lyu et al. (doi:10.1038/s41597-023-02181-4), adapting
Chen et al.'s NAFNet (arXiv:2204.04676) and the fastMRI U-Net.
Architecture specifications and checkpoint provenance:
https://github.com/mylyu/M4Raw/tree/c6c884ea52ed429b51345a4bbb82a9d7d7decf98/denoising_demo/models/archs
https://github.com/mylyu/M4Raw/releases/tag/v20230206
"""

import torch
from torch import nn
from torch.nn import functional as F


class _ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class _NAFBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.conv1 = nn.Conv2d(c, 2 * c, 1)
        self.conv2 = nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c)
        self.conv3 = nn.Conv2d(c, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.conv4 = nn.Conv2d(c, 2 * c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.norm1 = _ChannelNorm(c, eps=1e-6)
        self.norm2 = _ChannelNorm(c, eps=1e-6)

    def forward(self, x):
        a, b = self.conv2(self.conv1(self.norm1(x))).chunk(2, dim=1)
        features = a * b
        x = x + self.beta * self.conv3(features * self.sca(features))
        a, b = self.conv4(self.norm2(x)).chunk(2, dim=1)
        return x + self.gamma * self.conv5(a * b)
