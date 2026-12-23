"""Hindsight-writer mathematics: Beta geometry, critic action gradients, the damped natural step and its adjoint.

Shapes. ``u`` is a per-state cotangent [..., d, 2] on (alpha, beta). ``FisherSystems`` holds S independent
least-squares systems (one per env half or per stored rollout) of M states each, and works on R right-hand sides
at once: parameter vectors are [S, R, n], logit-space fields [S, M, R, 2d].
Everything here is a pure function of its arguments: no hidden reads of the live critic or actor."""
import contextlib
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanrl.shared.q_sale_fast_actor import _logit_metric

NATIVE_EPS = 1e-6


@contextlib.contextmanager
def full_fp32_matmul():
    """CG and the Fisher products need real FP32 matmuls (TF32 keeps ten mantissa bits)."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


# ---------------------------------------------------------------- Beta geometry
@torch.no_grad()
def beta_fisher(alpha, beta):
    """FP64 Fisher of Beta(alpha, beta) in (alpha, beta), as (aa, bb, ab)."""
    a, b = alpha.double(), beta.double()
    common = -torch.polygamma(1, a + b)
    return torch.polygamma(1, a) + common, torch.polygamma(1, b) + common, common


def sym_sqrt(metric):
    aa, bb, ab = metric
    root = (aa * bb - ab.square()).clamp_min(0).sqrt()
    trace_root = (aa + bb + 2 * root).sqrt()
    return (aa + root) / trace_root, (bb + root) / trace_root, ab / trace_root


def sym_inverse(metric):
    aa, bb, ab = metric
    det = aa * bb - ab.square()
    return bb / det, aa / det, -ab / det


def sym_apply(metric, vector):
    """2x2 symmetric blocks times [..., 2] (extra trailing-batch dims go before the last axis)."""
    aa, bb, ab = metric
    x, y = vector.unbind(-1)
    return torch.stack((aa * x + ab * y, ab * x + bb * y), -1)


@torch.no_grad()
def score_cotangent(alpha, beta, native):
    """grad_(alpha, beta) log Beta(native), FP64 [..., d, 2]."""
    a, b, x = alpha.double(), beta.double(), native.double()
    total = torch.digamma(a + b)
    return torch.stack((x.log() - torch.digamma(a) + total, torch.log1p(-x) - torch.digamma(b) + total), -1)


@torch.no_grad()
def beta_pathwise(alpha, beta, native):
    """Implicit reparameterization d native / d (alpha, beta), zero where the draw was clamped. FP64."""
    a, b, x = alpha.double().expand_as(native), beta.double().expand_as(native), native.double()
    total = a + b
    da = torch._dirichlet_grad(x, a, total) * (1 - x)
    db = -torch._dirichlet_grad(1 - x, b, total) * x
    live = (native > NATIVE_EPS) & (native < 1 - NATIVE_EPS)
    return da * live, db * live


def logit_slopes(logits):
    """d(alpha, beta)/d(mode logit, precision logit) for the mode_softplus head: (am, bm, ap, bp)."""
    first, second = logits.chunk(2, -1)
    m, n = first.sigmoid(), (-first).sigmoid()
    p, dp = 2 * F.softplus(second), 2 * second.sigmoid()
    return m * n * p, -m * n * p, m * dp, n * dp


def to_logit_cotangent(slopes, u):
    """Chain rule of a (alpha, beta) cotangent [..., d, 2] to the logits [..., 2d]. Linear, differentiable in u."""
    am, bm, ap, bp = slopes
    ua, ub = u.unbind(-1)
    return torch.cat((ua * am + ub * bm, ua * ap + ub * bp), -1)


def from_logit_cotangent_adjoint(slopes, dlogits):
    """Transpose of ``to_logit_cotangent``: logit tangents [..., 2d] to (alpha, beta) tangents [..., d, 2]."""
    am, bm, ap, bp = slopes
    dz, ds = dlogits.chunk(2, -1)
    return torch.stack((am * dz + ap * ds, bm * dz + bp * ds), -1)


# ---------------------------------------------------------------- critic view
@dataclass
class CriticSnapshot:
    """A frozen critic: fixed encoder, K heads and the observation coordinates it was fitted in."""
    encoder: dict
    heads: dict
    obs_mean: torch.Tensor
    obs_scale: torch.Tensor

    @classmethod
    @torch.no_grad()
    def take(cls, encoder, critic, obs_mean, obs_scale):
        names = ("q0_w", "q0_b", "q1_w", "q1_b", "q2_w", "q2_b", "q3_w", "q3_b")
        return cls(
            {k: v.detach().float().clone() for k, v in encoder.state_dict().items()},
            {k: getattr(critic, k).detach().float().clone() for k in names},
            obs_mean.detach().clone(), obs_scale.detach().clone(),
        )

    def normalize(self, raw):
        return ((raw - self.obs_mean) / self.obs_scale).clamp(-10.0, 10.0)

    @torch.no_grad()
    def q_and_grad(self, states, actions, *, need_grad=True):
        """Q [D, N, K] and dQ/daction [D, N, d, K] for every head at actions [D, N, d], by hand-written backprop."""
        e, c = self.encoder, self.heads
        D, N, d = actions.shape
        s_dim, z_dim = states.shape[-1], e["zs3.weight"].shape[0]
        K = c["q0_w"].shape[0]
        lin = lambda x, name: F.linear(x, e[f"{name}.weight"], e[f"{name}.bias"])  # noqa: E731
        slope = lambda p: p.clamp_max(0).exp()  # noqa: E731  elu'
        zs = F.elu(lin(F.elu(lin(states, "zs1")), "zs2"))
        zs = lin(zs, "zs3")
        zs = zs / zs.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        a = actions.reshape(D * N, d)
        pz1 = (F.linear(zs, e["zsa1.weight"][:, :z_dim], e["zsa1.bias"])[None] + F.linear(actions, e["zsa1.weight"][:, z_dim:])).reshape(D * N, -1)
        pz2 = lin(F.elu(pz1), "zsa2")
        zsa = lin(F.elu(pz2), "zsa3")
        rows = lambda x: x[None].expand(K, *x.shape)  # noqa: E731
        w0s, w0a = c["q0_w"][:, :s_dim], c["q0_w"][:, s_dim:]
        w1h, w1a, w1s = c["q1_w"][:, :z_dim], c["q1_w"][:, z_dim : 2 * z_dim], c["q1_w"][:, 2 * z_dim :]
        spread = lambda x: x[:, None].expand(K, D, N, x.shape[-1]).reshape(K, D * N, -1)  # noqa: E731
        p0 = spread(torch.bmm(rows(states), w0s) + c["q0_b"]) + torch.bmm(rows(a), w0a)
        n0 = p0.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        h0 = p0 / n0
        p1 = torch.bmm(h0, w1h) + torch.bmm(rows(zsa), w1a) + spread(torch.bmm(rows(zs), w1s) + c["q1_b"])
        p2 = torch.bmm(F.elu(p1), c["q2_w"]) + c["q2_b"]
        q = (torch.bmm(F.elu(p2), c["q3_w"]) + c["q3_b"]).view(K, D, N).permute(1, 2, 0)
        if not need_grad:
            return q, None
        g1 = torch.bmm(slope(p2) * c["q3_w"].transpose(1, 2), c["q2_w"].transpose(1, 2)) * slope(p1)
        g0 = torch.bmm(g1, w1h.transpose(1, 2))
        g0 = (g0 - p0.sign() * (g0 * h0).mean(-1, keepdim=True)) / n0
        gz = torch.bmm(g1, w1a.transpose(1, 2)) @ e["zsa3.weight"] * slope(pz2)
        gz = gz @ e["zsa2.weight"] * slope(pz1)
        g = torch.bmm(g0, w0a.transpose(1, 2)) + gz @ e["zsa1.weight"][:, z_dim:]
        return q, g.view(K, D, N, d).permute(1, 2, 3, 0)


@torch.no_grad()
def draw_native(alpha, beta, draws, generator):
    concentration = torch.stack((alpha, beta), -1).expand(draws, *alpha.shape, 2)
    return torch._sample_dirichlet(concentration, generator=generator)[..., 0].clamp(NATIVE_EPS, 1 - NATIVE_EPS)


@dataclass
class ActionGradient:
    u_heads: torch.Tensor  # [N, d, 2, K] per-head cotangent of E_a Q_k on (alpha, beta)
    curvature: torch.Tensor  # [N, d] regression slope of dQbar/da_j on a_j over the draws
    value: torch.Tensor  # [N] E_a Qbar at the same draws

    @property
    def u0(self):
        return self.u_heads.mean(-1)


@torch.no_grad()
def expected_action_gradient(q_and_grad, alpha, beta, draws, generator, chunk=2):
    """grad_(alpha, beta) E_{a ~ Beta}[Q_k(s, a)] for every head from ``draws`` pathwise samples."""
    native = draw_native(alpha, beta, draws, generator)
    da, db = beta_pathwise(alpha, beta, native)
    total = 0.0
    values, slopes = [], []
    for i in range(0, draws, chunk):
        q, g = q_and_grad(2 * native[i : i + chunk] - 1)
        jac = 2 * torch.stack((da[i : i + chunk], db[i : i + chunk]), -1).to(g.dtype)
        total = total + torch.einsum("cnjk,cnjp->njpk", g, jac)
        values.append(q.mean(-1))
        slopes.append(g.mean(-1))
    gbar, action = torch.cat(slopes), 2 * native - 1
    centered = action - action.mean(0)
    curvature = (centered * gbar).sum(0) / centered.square().sum(0).clamp_min(1e-12)
    return ActionGradient(total / draws, curvature, torch.cat(values).mean(0))


# ---------------------------------------------------------------- Fisher systems
def _blocks(vector, shapes):
    """[S, R, n] into per-layer [S, R, out, in + 1] with the bias in the last column."""
    out, start = [], 0
    for rows, cols in shapes:
        out.append(vector[..., start : start + rows * cols].reshape(*vector.shape[:-1], rows, cols))
        start += rows * cols
    return out


class FisherSystems:
    """Mean Fisher of the Beta policy over M states, in actor-parameter space, for S independent systems.

    Actor: logits = W3 tanh(W2 [tanh(W1 o + b1), zs] + b2) + b3."""

    def __init__(self, x1, x2, x3, sj, tj, w2s, w3, metric, damping, precondition=None):
        self.x1, self.x2, self.x3, self.sj, self.tj, self.w2s, self.w3 = x1, x2, x3, sj, tj, w2s, w3
        self.metric, self.damping, self.pre = metric, damping, precondition
        self.S, self.M = x1.shape[:2]
        self.shapes = ((sj.shape[-1], x1.shape[-1]), (tj.shape[-1], x2.shape[-1]), (w3.shape[-2], x3.shape[-1]))
        self.n = sum(a * b for a, b in self.shapes)

    @classmethod
    @torch.no_grad()
    def build(cls, weights, observations, zs, relative_damping, systems=1, precondition=True):
        """``weights`` in actor.parameters() order; rows split into ``systems`` equal consecutive systems."""
        w1, b1, w2, b2, w3, b3 = (w.float() for w in weights)
        with full_fp32_matmul():
            stem = torch.tanh(F.linear(observations, w1, b1))
            joint = torch.cat((stem, zs), -1)
            hidden = torch.tanh(F.linear(joint, w2, b2))
            logits = F.linear(hidden, w3, b3)
        first, second = logits.chunk(2, -1)
        p = 2 * F.softplus(second)
        alpha, beta = 1 + first.sigmoid() * p, 1 + (-first).sigmoid() * p
        metric = tuple(m.float() for m in _logit_metric(logits, "mode_softplus", *beta_fisher(alpha, beta)))
        split = lambda x: x.reshape(systems, -1, x.shape[-1])  # noqa: E731
        bias = lambda x: split(torch.cat((x, torch.ones_like(x[:, :1])), -1))  # noqa: E731
        width = w1.shape[0]
        self = cls(
            bias(observations), bias(joint), bias(hidden), split(1 - stem.square()), split(1 - hidden.square()),
            w2[:, :width].expand(systems, -1, -1), w3.expand(systems, -1, -1), tuple(split(m) for m in metric), None,
        )
        self.alpha, self.beta, self.slopes = alpha, beta, logit_slopes(logits)
        self._curvature_factors(relative_damping, precondition)
        return self

    @staticmethod
    def stack(systems):
        """Concatenate systems of equal M (they may come from different rollouts and policies)."""
        cat = lambda name: torch.cat([getattr(s, name) for s in systems])  # noqa: E731
        metric = tuple(torch.cat(parts) for parts in zip(*(s.metric for s in systems)))
        pre = [tuple(torch.cat(parts) for parts in zip(*layer)) for layer in zip(*(s.pre for s in systems))]
        return FisherSystems(cat("x1"), cat("x2"), cat("x3"), cat("sj"), cat("tj"), cat("w2s"), cat("w3"), metric, cat("damping"), pre)

    def _backprop_rows(self):
        """F^(1/2)-weighted output Jacobians of each layer's pre-activations, [S, M, 2d, width] (layers 1, 2)."""
        xx, yy, xy = self.metric
        l11 = xx.clamp_min(1e-20).sqrt()
        l21 = xy / l11
        l22 = (yy - l21.square()).clamp_min(0).sqrt()
        top, bottom = self.w3[:, None].chunk(2, -2)
        rows3 = torch.cat((l11[..., None] * top + l21[..., None] * bottom, l22[..., None] * bottom), -2)
        rows2 = rows3 * self.tj[:, :, None]
        rows1 = torch.matmul(rows2, self.w2s[:, None]) * self.sj[:, :, None]
        return rows1, rows2

    def _curvature_factors(self, relative_damping, precondition):
        with full_fp32_matmul():
            rows1, rows2 = self._backprop_rows()
            xx, yy, _ = self.metric
            trace = (
                (self.x1.square().sum(-1) * rows1.square().sum((-1, -2))).double()
                + (self.x2.square().sum(-1) * rows2.square().sum((-1, -2))).double()
                + (self.x3.square().sum(-1) * (xx + yy).sum(-1)).double()
            ).mean(1)
            self.damping = relative_damping * trace / self.n  # rho_d = relative * mean diagonal of F, per system
            if not precondition:
                return
            gram = lambda x: (x.transpose(-1, -2) @ x).double() / self.M  # noqa: E731
            g1, g2 = gram(rows1.flatten(1, 2)), gram(rows2.flatten(1, 2))
            d = xx.shape[-1]
            m11, m22, m12 = (m.double().mean(1) for m in self.metric)
            g3 = torch.zeros(self.S, 2 * d, 2 * d, dtype=torch.float64, device=xx.device)
            index = torch.arange(d, device=xx.device)
            g3[:, index, index], g3[:, index + d, index + d] = m11, m22
            g3[:, index, index + d] = g3[:, index + d, index] = m12
            self.pre = []
            for a, g in ((gram(self.x1), g1), (gram(self.x2), g2), (gram(self.x3), g3)):
                (la, ua), (lg, ug) = torch.linalg.eigh(a), torch.linalg.eigh(g)
                scale = lg.clamp_min(0)[:, :, None] * la.clamp_min(0)[:, None, :] + self.damping[:, None, None]
                self.pre.append((ua.float(), ug.float(), scale.reciprocal()[:, None].float()))

    @torch.no_grad()
    def dense_inverse(self, inflate=10.0, chunk=1024):
        """FP32 (F_h + inflate * rho)^-1, pooled over the systems. A preconditioner only: it may be stale or inexact,
        and the inflated damping is what keeps an FP32 Cholesky of so ill-conditioned a matrix positive definite."""
        d = self.w3.shape[-2] // 2
        xx, yy, xy = self.metric
        l11 = xx.clamp_min(1e-20).sqrt()
        l21 = xy / l11
        l22 = (yy - l21.square()).clamp_min(0).sqrt()
        eye = torch.eye(d, device=xx.device)
        rows3 = torch.cat((torch.cat((l11[..., None] * eye, l21[..., None] * eye), -1),
                           torch.cat((torch.zeros_like(l11)[..., None] * eye, l22[..., None] * eye), -1)), -2)
        gram, total = torch.zeros(self.n, self.n, device=xx.device), self.S * self.M
        with full_fp32_matmul():
            layers = [(r.flatten(0, 1), x.flatten(0, 1)) for r, x in zip((*self._backprop_rows(), rows3), (self.x1, self.x2, self.x3))]
            edges = [*range(0, self.n, 4096), self.n]
            for i in range(0, total, chunk):
                rows = torch.cat([torch.einsum("mfo,mi->mfoi", r[i : i + chunk], x[i : i + chunk]).flatten(2) for r, x in layers], -1).flatten(0, 1)
                for a, b in zip(edges, edges[1:]):  # lower triangle only
                    gram[a:, a:b].addmm_(rows[:, a:].T, rows[:, a:b], alpha=1 / total)
                del rows
            gram.diagonal().add_(inflate * self.damping.mean().float())
            factor, info = torch.linalg.cholesky_ex(gram)
            del gram
            if int(info):
                return None
            return torch.cholesky_inverse(factor)

    def _flat(self, blocks):
        return torch.cat([b.flatten(2) for b in blocks], -1).double()

    @torch.no_grad()
    def jvp(self, vector):
        """Actor tangent [S, R, n] to logit tangents [S, M, R, 2d]."""
        S, M, R = self.S, self.M, vector.shape[1]
        v1, v2, v3 = _blocks(vector.float(), self.shapes)
        push = lambda x, v: torch.bmm(x, v.flatten(1, 2).transpose(1, 2)).view(S, M, R, -1)  # noqa: E731
        with full_fp32_matmul():
            d1 = push(self.x1, v1) * self.sj[:, :, None]
            d2 = push(self.x2, v2) + torch.bmm(d1.flatten(1, 2), self.w2s.transpose(1, 2)).view(S, M, R, -1)
            d2 = d2 * self.tj[:, :, None]
            return push(self.x3, v3) + torch.bmm(d2.flatten(1, 2), self.w3.transpose(1, 2)).view(S, M, R, -1)

    @torch.no_grad()
    def vjp(self, cotangent):
        """mean_s J_s^T c_s for logit cotangents [S, M, R, 2d]; returns [S, R, n]."""
        S, M, R = self.S, self.M, cotangent.shape[2]
        pull = lambda g, x: torch.bmm(g.permute(0, 2, 3, 1).reshape(S, -1, M), x).view(S, R, -1, x.shape[-1])  # noqa: E731
        g3 = cotangent.float()
        with full_fp32_matmul():
            g2 = torch.bmm(g3.flatten(1, 2), self.w3).view(S, M, R, -1) * self.tj[:, :, None]
            g1 = torch.bmm(g2.flatten(1, 2), self.w2s).view(S, M, R, -1) * self.sj[:, :, None]
            return self._flat((pull(g1, self.x1), pull(g2, self.x2), pull(g3, self.x3))) / M

    def metric_apply(self, tangent):
        xx, yy, xy = (m[:, :, None] for m in self.metric)
        dx, dy = tangent.chunk(2, -1)
        return torch.cat((xx * dx + xy * dy, xy * dx + yy * dy), -1)

    @torch.no_grad()
    def product(self, vector):
        return self.vjp(self.metric_apply(self.jvp(vector)))

    @torch.no_grad()
    def quadratic(self, vector):
        """v' F v per right-hand side [S, R]."""
        tangent = self.jvp(vector)
        return (tangent * self.metric_apply(tangent)).double().sum((1, 3)) / self.M

    dense = None

    def _precondition(self, vector):
        if self.dense is not None:
            return (vector.float() @ self.dense).double()
        if self.pre is None:
            return vector
        out = []
        for block, (ua, ug, inverse) in zip(_blocks(vector.float(), self.shapes), self.pre):
            ua, ug = ua[:, None], ug[:, None]
            out.append(ug @ ((ug.transpose(-1, -2) @ block @ ua) * inverse) @ ua.transpose(-1, -2))
        return self._flat(out)

    @torch.no_grad()
    def solve(self, rhs, *, tolerance, max_iterations, check_every=10, natural=False):
        """(F + rho)^-1 rhs by preconditioned CG in FP64 scalars. Returns (x, true relative residual, iterations).

        ``natural`` measures residuals in the preconditioner's norm, which tracks the error of the solution. The plain
        norm is dominated by the stiffest directions and can stay near 1 long after the solution is accurate.
        Each right-hand side stops on its own residual, so no result depends on which others share the batch."""
        rho = self.damping[:, None, None]
        with full_fp32_matmul():
            norm = rhs.norm(dim=-1, keepdim=True).clamp_min(1e-300)
            b = rhs / norm
            x, r = torch.zeros_like(b), b.clone()
            z = self._precondition(r)
            p, rz = z.clone(), (r * z).sum(-1, keepdim=True)
            start = rz.clamp_min(1e-300)
            size = lambda r, rz: (rz.clamp_min(0) / start).sqrt() if natural else r.norm(dim=-1, keepdim=True)  # noqa: E731
            iterations = 0
            while iterations < max_iterations:
                for _ in range(check_every):
                    fp = self.product(p) + rho * p
                    curvature = (p * fp).sum(-1, keepdim=True)
                    active = (size(r, rz) >= tolerance) & (curvature > 0)
                    step = torch.where(active, rz / torch.where(active, curvature, 1.0), 0.0)
                    x, r = x + step * p, r - step * fp
                    z = self._precondition(r)
                    new = (r * z).sum(-1, keepdim=True)
                    p = torch.where(active, z + new / torch.where(rz > 0, rz, 1.0) * p, p)
                    rz = torch.where(active, new, rz)
                iterations += check_every
                if float(size(r, rz).max()) < tolerance:
                    break
            r = b - self.product(x) - rho * x
            residual = size(r, (r * self._precondition(r)).sum(-1, keepdim=True))[..., 0]
        return x * norm, residual, iterations


def split_step(shapes, vector):
    """Flat [n] in FisherSystems layout to tensors in actor.parameters() order (w, b per layer)."""
    out = []
    for block in _blocks(vector, shapes):
        out += [block[..., :-1], block[..., -1]]
    return out


# ---------------------------------------------------------------- the writer
class Writer(nn.Module):
    """9 -> 32 -> 32 -> 4, shared over action dimensions; the zero last layer makes the ordinary step the start."""

    def __init__(self, features=9, width=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features).chunk(2, -1)


def writer_features(gradient: ActionGradient, previous_u0, alpha, beta, metric):
    """Raw (unscaled) writer inputs [N, d, 9], cotangents whitened by F_a^(-1/2)."""
    whiten = sym_inverse(sym_sqrt(metric))
    heads = sym_apply(tuple(m[..., None] for m in whiten), gradient.u_heads.double().movedim(-1, -2))  # [N, d, K, 2]
    a, b = alpha.double(), beta.double()
    return torch.cat((
        heads.mean(-2), heads.std(-2), gradient.curvature.double()[..., None],
        (2 * a / (a + b) - 1)[..., None], (a + b).log()[..., None], sym_apply(whiten, previous_u0.double()),
    ), -1)


class LaggedScales:
    """Feature locations and scales from earlier rollouts only: read first, update afterwards."""
    groups = ((0, 1), (2, 3), (4,), (5,), (6,), (7, 8))

    def __init__(self, decay=0.9):
        self.decay, self.weight, self.square, self.mean = decay, 0.0, None, None

    @property
    def ready(self):
        return self.weight > 0

    def update(self, features):
        flat = features.flatten(0, 1)
        square, mean = flat.square().mean(0), flat.mean(0)
        if self.square is None:
            self.square, self.mean = torch.zeros_like(square), torch.zeros_like(mean)
        self.square = self.decay * self.square + (1 - self.decay) * square
        self.mean = self.decay * self.mean + (1 - self.decay) * mean
        self.weight = self.decay * self.weight + 1 - self.decay

    @property
    def u_scale(self):
        return (self.square[:2].mean() / self.weight).sqrt()

    def apply(self, features):
        square, mean = self.square / self.weight, self.mean / self.weight
        columns = [None] * 9
        for group in self.groups:
            scale = square[list(group)].mean().sqrt().clamp_min(1e-12)
            for i in group:
                columns[i] = features[..., i] / scale
        columns[4] = columns[4].sign() * columns[4].abs().log1p()
        spread = (square[6] - mean[6].square()).clamp_min(1e-4).sqrt()
        columns[6] = (features[..., 6] - mean[6]) / spread
        return torch.stack(columns, -1).float()


def write(u0, m, r, sqrt_metric, u_scale):
    """u = u0 (1 + m) + F_a^(1/2) r, with r in units of the lagged RMS of the whitened u0."""
    return u0.double() * (1 + m.double()) + sym_apply(sqrt_metric, r.double() * u_scale)


# ---------------------------------------------------------------- returns and the judge
@torch.no_grad()
def lambda_returns(rewards, next_values, terminations, cut, gamma, lam):
    """Forward-view lambda returns [T, E]. ``next_values`` is V of the true successor (the final observation at a
    time limit); ``cut`` marks rows whose successor row is not the next row (time limit or rollout end), where the
    return bootstraps fully on V. A termination never bootstraps."""
    out = torch.empty_like(rewards)
    following = next_values[-1]
    for t in range(rewards.shape[0] - 1, -1, -1):
        tail = torch.where(cut[t], next_values[t], (1 - lam) * next_values[t] + lam * following)
        following = rewards[t] + gamma * (1 - terminations[t]) * tail
        out[t] = following
    return out


@torch.no_grad()
def judge_cotangent(alpha, beta, native, returns, q_taken, u0):
    """Per-state g_real integrand: grad log pi (G - Q_old) + grad E_pi Q_old, on (alpha, beta)."""
    return score_cotangent(alpha, beta, native) * (returns.double() - q_taken.double())[..., None, None] + u0.double()


def normalized_score(step, g_real, quadratic):
    """Delta . g / sqrt(Delta' F Delta + 1e-8) after scaling Delta to the 0.01 quadratic KL (Delta' F Delta = 0.02)."""
    scale = (0.02 / quadratic.clamp_min(1e-300)).sqrt()
    return (step * g_real).sum(-1) * scale / math.sqrt(0.02 + 1e-8)


@torch.no_grad()
def score_adjoint(systems, step, rhs, g_real, **solver):
    """d(-score)/d(logit cotangent) [S, M, R, 2d] by the implicit function theorem.

    step = (F + rho)^-1 rhs, rhs = mean_s J_s' c_s. Then dL/dc_s = J_s v / M, v = (F + rho)^-1 dL/dstep."""
    fisher_step = systems.product(step)
    quadratic = (step * fisher_step).sum(-1, keepdim=True).clamp_min(1e-300)
    inner = (step * g_real).sum(-1, keepdim=True)
    outer = -(g_real - inner / quadratic * fisher_step) / quadratic.sqrt() / math.sqrt(1 + 1e-8 / 0.02)
    adjoint, residual, iterations = systems.solve(outer, **solver)
    return systems.jvp(adjoint).double() / systems.M, residual, iterations


# ---------------------------------------------------------------- exact-KL scaling
@torch.no_grad()
def policy_logits(weights, observations, zs):
    w1, b1, w2, b2, w3, b3 = weights
    return F.linear(torch.tanh(F.linear(torch.cat((torch.tanh(F.linear(observations, w1, b1)), zs), -1), w2, b2)), w3, b3)


@torch.no_grad()
def policy_shapes(weights, observations, zs):
    first, second = policy_logits(weights, observations, zs).chunk(2, -1)
    p = 2 * F.softplus(second)
    return 1 + first.sigmoid() * p, 1 + (-first).sigmoid() * p


@torch.no_grad()
def exact_kl(alpha0, beta0, alpha, beta):
    """FP64 mean over states of KL(old || new)."""
    a, b, x, y = alpha0.double(), beta0.double(), alpha.double(), beta.double()
    kl = (torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(x + y) - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(a + b)
          + (a - x) * (torch.digamma(a) - torch.digamma(a + b)) + (b - y) * (torch.digamma(b) - torch.digamma(a + b)))
    return kl.sum(-1).mean()


@torch.no_grad()
def scale_to_kl(weights, step, observations, zs, target, quadratic):
    """Scale of ``step`` (list in parameter order) whose exact KL from ``weights`` over the states is ``target``."""
    alpha0, beta0 = policy_shapes(weights, observations, zs)

    def kl(scale):
        moved = [w + scale * s.to(w.dtype) for w, s in zip(weights, step)]
        return float(exact_kl(alpha0, beta0, *policy_shapes(moved, observations, zs)))

    low, high = 0.0, math.sqrt(2 * target / quadratic)
    while kl(high) < target:
        low, high = high, 2 * high
        if high > 1e12:
            raise FloatingPointError("step never reaches the KL target")
    for _ in range(24):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if kl(middle) <= target else (low, middle)
    return low, kl(low)
