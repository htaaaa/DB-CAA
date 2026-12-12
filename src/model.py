"""DB-CAA encoders, prediction heads and class-balanced supervision."""
import hashlib
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class GatedResMLP(nn.Module):

    def __init__(self, d_in: int, hidden: int=32, bottleneck: int=16, dropout: float=0.25):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.val = nn.Linear(hidden, hidden)
        self.gate = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hidden)
        self.bottleneck = nn.Sequential(nn.Linear(hidden, bottleneck), nn.LayerNorm(bottleneck), nn.SiLU())

    def forward(self, x):
        h = self.in_proj(x)
        g = self.out(self.drop(torch.sigmoid(self.gate(h)) * F.silu(self.val(h))))
        h = self.ln(h + g)
        return self.bottleneck(h)

def _balanced_anchor_indices(labels_np: np.ndarray, batch: int, rng: np.random.Generator) -> np.ndarray:
    labels = np.asarray(labels_np, dtype=int)
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return rng.integers(0, len(labels), size=batch)
    half = batch // 2
    pi = rng.choice(pos, size=half, replace=len(pos) < half)
    ni = rng.choice(neg, size=batch - half, replace=len(neg) < batch - half)
    out = np.concatenate([pi, ni])
    rng.shuffle(out)
    return out

def cosine_lr(step: int, total: int, base: float, min_factor: float=0.1):
    if total <= 1:
        return base
    p = min(1.0, step / (total - 1))
    return base * (min_factor + (1 - min_factor) * 0.5 * (1 + math.cos(math.pi * p)))

def state_hash(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class Model(nn.Module):

    def __init__(self, d_low, d_t, seed):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.G = GatedResMLP(d_low, hidden=32, bottleneck=16, dropout=0.25)
            self.C = nn.Linear(16, 1)
            torch.manual_seed(67001 + seed)
            self.E = GatedResMLP(d_t, hidden=32, bottleneck=16, dropout=0.25)
            self.H = nn.Linear(16, 1)

    def ot(self, x):
        return self.C(self.G(x)).squeeze(-1)

    def full(self, x):
        return self.H(self.E(x)).squeeze(-1)

    def ot_state(self):
        return {k: v for k, v in self.state_dict().items() if k.startswith(('G.', 'C.'))}

def balanced_loss(logits, labels, smooth=0.0):
    pos = (labels > 0.5).sum().clamp_min(1)
    neg = (labels <= 0.5).sum().clamp_min(1)
    w = torch.where(labels > 0.5, 0.5 / pos, 0.5 / neg)
    losses = F.binary_cross_entropy_with_logits(logits, labels * (1 - smooth) + 0.5 * smooth, reduction='none')
    return (w * losses).sum() / w.sum()

def seeded_forward(fn, x, seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return fn(x)
