"""A small Kimi-Delta-Attention memory with learned keys, gates and values, and a two-output head that reads only the memory.

One write: S <- (I - beta k k^T) Diag(alpha) S + beta k v^T. k and alpha come from the feature; beta and v also from the reward and
from what the state already holds at k.
With free=True the state is still erased along k but written along g = k + (learned from the feature and the whole state), because a
Bayes write goes along P k, which is not k once features overlap (session_theory_v1/belief/necessity/Gates.lean, kda_eq_bayes_iff).
"""
import torch, torch.nn as nn, torch.nn.functional as F
from world import K, L, N, Block


class KDA(nn.Module):
    def __init__(self, rows, cols, free=False, d=512, h=64):
        super().__init__(); self.free = free
        self.register_buffer("phi", torch.linalg.qr(torch.randn(K, K))[0])
        self.key = nn.Linear(K, rows, bias=False); self.keep = nn.Linear(K, rows); nn.init.constant_(self.keep.bias, 5.0)
        self.write = nn.Sequential(nn.Linear(K + cols + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, cols + 1))
        self.start = nn.Sequential(nn.Linear(K + 2, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, cols))
        self.q = nn.Sequential(nn.Linear(rows * cols + L + 2, d), Block(d), Block(d), Block(d), nn.LayerNorm(d), nn.Linear(d, 2))

        if free:
            self.turn = nn.Sequential(nn.Linear(K + rows * cols, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, rows))
            nn.init.zeros_(self.turn[-1].weight); nn.init.zeros_(self.turn[-1].bias)

    def begin(self, mean, var):
        """The prior, written as one entry per feature."""
        phi = self.phi.expand(*mean.shape, K); k = F.normalize(self.key(phi), dim=-1)
        return k.mT @ self.start(torch.cat([phi, mean[..., None], var[..., None]], -1))

    def update(self, S, f, y):
        phi = self.phi[f]; k = F.normalize(self.key(phi), dim=-1); S = torch.sigmoid(self.keep(phi))[..., None] * S
        held = (k[..., None, :] @ S)[..., 0, :]; out = self.write(torch.cat([phi, held, y[..., None]], -1))
        g = k + self.turn(torch.cat([phi, S.flatten(-2)], -1)) if self.free else k
        return S + torch.sigmoid(out[..., :1])[..., None] * g[..., None] * (out[..., 1:] - held)[..., None, :]

    def forward(self, S, s, n):
        t = n.float()[..., None]
        return self.q(torch.cat([S.flatten(-2), F.one_hot(s, L).float(), t / N, 1 / t.clamp_min(1)], -1)).float()
