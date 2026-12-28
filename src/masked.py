"""Whole-field and two input-only regional measures for the M4Raw stacks."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi


def masks(x):
    """[slice,y,x] -> two fixed masks [region,slice,y,x] on the input device."""
    smooth = ndi.gaussian_filter(x.detach().cpu().numpy(), (0, 2, 2))
    foreground = np.zeros_like(smooth, dtype=bool)
    for i, plane in enumerate(smooth):
        labels, n = ndi.label(plane > 0.20, structure=np.ones((3, 3)))
        if n:
            largest = np.bincount(labels.ravel())[1:].argmax() + 1
            filled = ndi.binary_fill_holes(labels == largest)
            foreground[i] = ndi.binary_erosion(filled, iterations=2)
    h, w = x.shape[-2:]
    y, u = np.ogrid[:h, :w]
    ellipse = ((y - (h - 1) / 2) / 70) ** 2 + ((u - (w - 1) / 2) / 60) ** 2 <= 1
    return torch.as_tensor(np.stack([foreground, np.broadcast_to(ellipse, x.shape)]), device=x.device)
