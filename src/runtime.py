import numpy as np, json, resource, scipy, sys, time, os, hashlib
from pathlib import Path
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def emit(tag, **kw):
    print(tag, json.dumps(kw, allow_nan=False, separators=(",", ":")), flush=True)


def get_stack4(pid, seq):
    return torch.load("./stacks/" + pid + seq + ".pt", map_location="cuda", weights_only=True)
