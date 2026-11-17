"""Pairwise chunk-Q energy over an H-step action chunk on a per-cell bin grid.

A chunk A = (a_t .. a_{t+H-1}) has C = H*d cells, each one of ``bins`` grid values in [-1, 1].
The critic emits, per state, a value V, unary coefficients U (C, 4) on Legendre P1..P4 and
pair coefficients W (P, 2, 2) on Legendre P1..P2 for a banded pair set (every pair of dims
within a step, every pair of dims between adjacent steps):

    Q(s, A) = V(s) + sum_c U_c . phi(a_c) + sum_(c,c') psi(a_c)^T W_cc' psi(a_c')

E = -Q / tau is a pairwise Markov random field over cells, so each cell's conditional given
the rest is an exact ``bins``-way softmax, and the banded graph is 2-colourable per dim: the
cells (t, j) with t of one parity never interact, so they are updated together (chromatic
Gibbs, exact). The same groups drive coordinate-ascent mean field, whose free energy lower-
bounds the soft value tau * log sum_A exp(Q / tau).
"""

import math

import torch

UNARY_FEATURES = 4  # Legendre P1..P4
PAIR_FEATURES = 2  # Legendre P1..P2


def legendre(x, order):
    """P1..P_order at x, stacked on a new last axis (Bonnet recursion)."""
    p_prev, p = torch.ones_like(x), x
    out = [p]
    for n in range(1, order):
        p_prev, p = p, ((2 * n + 1) * x * p - n * p_prev) / (n + 1)
        out.append(p)
    return torch.stack(out, -1)


def banded_pairs(horizon, act_dim):
    """Cell pairs (c < c'), cell = t * act_dim + j: all within-step pairs, all adjacent-step pairs."""
    pairs = []
    for t in range(horizon):
        for i in range(act_dim):
            for j in range(i + 1, act_dim):
                pairs.append((t * act_dim + i, t * act_dim + j))
        if t + 1 < horizon:
            for i in range(act_dim):
                for j in range(act_dim):
                    pairs.append((t * act_dim + i, (t + 1) * act_dim + j))
    return pairs


def colour_groups(horizon, act_dim):
    """Conditionally independent cell groups: {(t, j) : t = parity mod 2} for each parity and dim."""
    return [[t * act_dim + j for t in range(parity, horizon, 2)] for parity in range(min(2, horizon)) for j in range(act_dim)]


class ChunkEnergy:
    def __init__(self, horizon, act_dim, bins, device):
        self.horizon, self.act_dim, self.bins = horizon, act_dim, bins
        self.cells = horizon * act_dim
        pairs = banded_pairs(horizon, act_dim)
        self.num_pairs = len(pairs)
        self.head_size = 1 + self.cells * UNARY_FEATURES + self.num_pairs * PAIR_FEATURES**2
        index = dict(dtype=torch.long, device=device)
        self.left = torch.tensor([p[0] for p in pairs], **index)
        self.right = torch.tensor([p[1] for p in pairs], **index)
        self.groups = [torch.tensor(g, **index) for g in colour_groups(horizon, act_dim)]
        self.group_rows = [torch.stack([2 * g, 2 * g + 1], 1).reshape(-1) for g in self.groups]
        # Gumbel noise is laid out with cells in group order, so each group's noise is a slice.
        bounds = [0]
        for g in self.groups:
            bounds.append(bounds[-1] + g.numel())
        self.group_slices = [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:])]
        # Dense symmetric coupling J (2C, 2C): flat targets of W_p and of W_p^T; diagonal blocks stay 0.
        a, b = torch.meshgrid(torch.arange(2, device=device), torch.arange(2, device=device), indexing="ij")
        rows = 2 * self.left[:, None, None] + a
        cols = 2 * self.right[:, None, None] + b
        width = 2 * self.cells
        self._forward_flat = (rows * width + cols).reshape(-1)
        self._transpose_flat = (cols * width + rows).reshape(-1)
        self.centers = -1 + (2 * torch.arange(bins, device=device, dtype=torch.float32) + 1) / bins
        self.unary_table = legendre(self.centers, UNARY_FEATURES)  # (bins, 4)
        self.pair_table = legendre(self.centers, PAIR_FEATURES)  # (bins, 2)
        self.max_entropy = math.log(bins)

    # ---- parameterisation ---------------------------------------------------------------------
    def split(self, out):
        """Head output (..., head_size) -> V (...), U (..., C, 4), W (..., P, 2, 2)."""
        lead = out.shape[:-1]
        c, p = self.cells * UNARY_FEATURES, self.num_pairs * PAIR_FEATURES**2
        value = out[..., 0]
        unary = out[..., 1 : 1 + c].reshape(*lead, self.cells, UNARY_FEATURES)
        pair = out[..., 1 + c : 1 + c + p].reshape(*lead, self.num_pairs, PAIR_FEATURES, PAIR_FEATURES)
        return value, unary, pair

    def coupling(self, pair):
        """W (N, P, 2, 2) -> dense symmetric J (N, 2C, 2C)."""
        n, width = pair.shape[0], 2 * self.cells
        flat = pair.reshape(n, -1)
        j = flat.new_zeros(n, width * width)
        j = j.index_copy(1, self._forward_flat, flat).index_copy(1, self._transpose_flat, flat)
        return j.view(n, width, width)

    def bins_of(self, actions):
        """Continuous actions on the grid (..., C) -> nearest bin index."""
        return ((actions + 1) * (self.bins / 2) - 0.5).round().clamp(0, self.bins - 1).long()

    # ---- energy queries -------------------------------------------------------------------------
    def q_value(self, value, unary, pair, idx):
        """Q at bin assignment idx (N, C)."""
        phi = self.unary_table[idx]  # (N, C, 4)
        psi = self.pair_table[idx]  # (N, C, 2)
        q = value + (unary * phi).sum((-1, -2))
        return q + torch.einsum("npa,npab,npb->n", psi[:, self.left], pair, psi[:, self.right])

    def fields(self, unary, coupling, pair_mean, rows=None):
        """Q-unit logits over bins for every cell (or group cells) given the other cells' pair features.

        pair_mean (N, 2C) holds psi of the current assignment (or its mean-field expectation)."""
        if rows is None:
            g = torch.bmm(coupling, pair_mean.unsqueeze(-1)).view(-1, self.cells, PAIR_FEATURES)
            return unary @ self.unary_table.T + g @ self.pair_table.T
        g = torch.bmm(coupling[:, rows], pair_mean.unsqueeze(-1)).view(-1, rows.numel() // 2, PAIR_FEATURES)
        return unary @ self.unary_table.T + g @ self.pair_table.T

    def conditionals(self, unary, coupling, idx):
        """Exact per-cell conditional fields (N, C, bins) at assignment idx (Q units)."""
        return self.fields(unary, coupling, self.pair_table[idx].flatten(1))

    def gibbs(self, unary, coupling, idx, inv_tau, gumbel, sweeps):
        """``sweeps`` chromatic Gibbs sweeps at temperature 1 / inv_tau (N,), Gumbel-max per group.

        gumbel (sweeps, N, C, bins) is standard Gumbel noise with cells in group order (see
        ``group_slices``). Each group update is one bmm: the group's coupling rows are folded with
        the pair feature table once per call. Returns the new assignment (N, C)."""
        psi = self.pair_table[idx].flatten(1)
        idx = idx.clone()
        scale = inv_tau[:, None, None]
        unary_fields = (unary @ self.unary_table.T) * scale  # (N, C, bins)
        n = unary.shape[0]
        folded = []
        for group, rows in zip(self.groups, self.group_rows):
            block = coupling[:, rows].view(n, group.numel(), PAIR_FEATURES, -1)
            # (N, |g|*bins, 2C): logits of every bin of every group cell, linear in psi.
            folded.append(torch.einsum("bk,ngkc->ngbc", self.pair_table, block).reshape(n, -1, block.shape[-1]) * inv_tau[:, None, None])
        base = [unary_fields[:, group] for group in self.groups]
        for k in range(sweeps):
            for group, rows, window, fold, b in zip(self.groups, self.group_rows, self.group_slices, folded, base):
                logits = b + torch.bmm(fold, psi.unsqueeze(-1)).view(n, group.numel(), self.bins)
                new = (logits + gumbel[k, :, window]).argmax(-1)
                idx[:, group] = new
                psi[:, rows] = self.pair_table[new].flatten(1)
        return idx

    @staticmethod
    def gumbel_(uniforms):
        """In place: U(0,1) -> standard Gumbel."""
        return uniforms.clamp_(1e-12, 1 - 1e-7).log_().neg_().log_().neg_()

    def mean_field(self, value, unary, pair, coupling, inv_tau, iters):
        """Coordinate-ascent mean field; returns the free-energy lower bound on tau*log Z (N,)
        together with the cell marginals (N, C, bins)."""
        tau = 1 / inv_tau
        q = torch.softmax(unary @ self.unary_table.T * inv_tau[:, None, None], -1)
        for _ in range(iters):
            m = (q @ self.pair_table).flatten(1)
            for group, rows in zip(self.groups, self.group_rows):
                logits = self.fields(unary[:, group], coupling, m, rows) * inv_tau[:, None, None]
                q_group = torch.softmax(logits, -1)
                q = q.index_copy(1, group, q_group)
                m = m.index_copy(1, rows, (q_group @ self.pair_table).flatten(1))
        mean_phi = q @ self.unary_table  # (N, C, 4)
        mean_psi = q @ self.pair_table  # (N, C, 2)
        energy = value + (unary * mean_phi).sum((-1, -2))
        energy = energy + torch.einsum("npa,npab,npb->n", mean_psi[:, self.left], pair, mean_psi[:, self.right])
        entropy = -(q * torch.log(q.clamp_min(1e-30))).sum((-1, -2))
        return energy + tau * entropy, q
