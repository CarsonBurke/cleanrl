"""R2 Meta-Learned Exploration Interface Benchmark on Exact-DP 2-Corridor Deep-Sea.

Composes directly with toys/r2_meta_bandit.py under the same R2 protocol (SGD/Adam
in-weights critic, RLOO reward-to-go REINFORCE with Rao-Blackwellized rewards, batched
backward, ZERO-VARIANCE exact outcome-tree evaluation against exact float64 BAMDP DP).

Two multi-step Deep-Sea environments (step-by-step episodes; bailing mid-corridor pays
sunk step cost with zero leaf info):

  Env 1 — Asymmetric Bernoulli 2-Corridor Deep-Sea (Shallow L0=1 vs Deep L1=5, E=16):
    - Corridor 0 (Shallow): L0=1, cost 0, reward 1.00 * Bern(theta0), theta0 ~ Beta(1, 1).
    - Corridor 1 (Deep):    L1=5, step_cost -0.03 (trip -0.12), reward 1.24 * Bern(theta1),
                            theta1 ~ Beta(1, 1) (prior net 0.50 == shallow, higher upside
                            1.12 vs 1.00; shared Beta(1,1) yields exact means+h conflicts).
    - Exact float64 DP + Astra-style exact deterministic means+h conflict bounds.
    - Exact zero-MC evaluation over up to 2^15 = 32,768 reachable history nodes.

  Env 2 — Zero-Residual 3-Outcome 2-Corridor Deep-Sea (L0=L1=4, E=10):
    - Both corridors depth L=4, step_cost -0.02 (trip -0.06), leaf reward in {0.0, 0.5, 1.0}
      from p_k ~ Dirichlet(1, 1, 1) (prior mean 0.50).
    - When a leaf returns 0.50, episode return == initial Q_0, so the TD/MC gradient is
      IDENTICALLY ZERO (g = 0): SGD and dense PyTorch Adam (q, m, v) receive ZERO update!
    - Exact float64 DP over 6-count lattice (comb(16, 6) = 8,008 states) + exact zero-MC
      evaluation over up to 3^9 = 19,683 reachable history nodes.

Interfaces z (matching toys/r2_meta_bandit.py naming, plus real no-count PPO Adam):
  a        : oracle counts + exact Bayes q + state + h          (upper control)
  b        : SGD q + sparse Adam (m_hat, v_hat) + visit n + h   (Claude's b)
  b3       : b with q, m_hat, v_hat rounded to 3 dp             (anti-bit-packing check)
  b_no_n   : dense PyTorch Adam (q, m, v, global step), NO n    (real PPO critic state!)
  b3_no_n  : b_no_n rounded to 3 dp                             (real PPO state, no bit-pack)
  c        : SGD q + state + h                                  (no optimizer moments)
  c*       : exact Bayes posterior mean + state + h             (Astra's bounded interface)
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LR_SGD = 0.15
LR_ADAM = 0.10
BETA1 = 0.9
BETA2 = 0.99


def round3(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x * 1000.0) / 1000.0


# ---------------------------------------------------------------------------
# Env 1 Exact DP: Asymmetric Bernoulli 2-Corridor Deep-Sea
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Env1Spec:
    name: str = "Env1_Asym_Bernoulli_DeepSea"
    E: int = 16
    L0: int = 1
    L1: int = 5
    step_cost0: float = 0.0
    step_cost1: float = 0.03
    scale0: float = 1.00
    scale1: float = 1.24
    a0: float = 1.0
    b0: float = 1.0
    a1: float = 1.0
    b1: float = 1.0

    @property
    def trip0(self) -> float:
        return (self.L0 - 1) * self.step_cost0

    @property
    def trip1(self) -> float:
        return (self.L1 - 1) * self.step_cost1

    @property
    def num_states(self) -> int:
        return 1 + (self.L0 - 1) + (self.L1 - 1)


def solve_env1_exact_dp(spec: Env1Spec) -> dict[str, float]:
    E = spec.E

    def layer_states(t: int) -> list[tuple[int, int, int, int]]:
        return [
            (s0, f0, s1, t - s0 - f0 - s1)
            for s0 in range(t + 1)
            for f0 in range(t - s0 + 1)
            for s1 in range(t - s0 - f0 + 1)
        ]

    states_cpu = [layer_states(t) for t in range(E + 1)]
    states_by_t = [torch.tensor(s, device=DEV, dtype=torch.long) for s in states_cpu]
    idx_maps = [{r: idx for idx, r in enumerate(s)} for s in states_cpu]
    children_by_t = [
        torch.tensor(
            [
                (
                    idx_maps[t + 1][(s0 + 1, f0, s1, f1)],
                    idx_maps[t + 1][(s0, f0 + 1, s1, f1)],
                    idx_maps[t + 1][(s0, f0, s1 + 1, f1)],
                    idx_maps[t + 1][(s0, f0, s1, f1 + 1)],
                )
                for s0, f0, s1, f1 in states_cpu[t]
            ],
            device=DEV,
            dtype=torch.long,
        )
        for t in range(E)
    ]

    val = torch.zeros(states_by_t[E].size(0), device=DEV, dtype=torch.float64)
    val_g = torch.zeros_like(val)
    layers_means, layers_loss = [], []
    for t in reversed(range(E)):
        st = states_by_t[t].double()
        p0 = (st[:, 0] + spec.a0) / (st[:, 0] + st[:, 1] + spec.a0 + spec.b0)
        p1 = (st[:, 2] + spec.a1) / (st[:, 2] + st[:, 3] + spec.a1 + spec.b1)
        ch = children_by_t[t]
        q0 = -spec.trip0 + p0 * (spec.scale0 + val[ch[:, 0]]) + (1.0 - p0) * val[ch[:, 1]]
        q1 = -spec.trip1 + p1 * (spec.scale1 + val[ch[:, 2]]) + (1.0 - p1) * val[ch[:, 3]]
        q = torch.stack((q0, q1), dim=1)
        val = q.amax(dim=1)

        m0 = spec.scale0 * p0 - spec.trip0
        m1 = spec.scale1 * p1 - spec.trip1
        qg0 = -spec.trip0 + p0 * (spec.scale0 + val_g[ch[:, 0]]) + (1.0 - p0) * val_g[ch[:, 1]]
        qg1 = -spec.trip1 + p1 * (spec.scale1 + val_g[ch[:, 2]]) + (1.0 - p1) * val_g[ch[:, 3]]
        val_g = torch.where(m1 > m0 + 1e-14, qg1, qg0)

        layers_means.append(torch.stack((p0, p1), dim=1))
        layers_loss.append(val[:, None] - q)

    v_star, v_greedy = float(val[0].item()), float(val_g[0].item())

    layers_means.reverse()
    layers_loss.reverse()
    flow = torch.ones(1, device=DEV, dtype=torch.float64)
    forced = flow.clone()
    lower = torch.zeros((), device=DEV, dtype=torch.float64)
    upper = torch.zeros((), device=DEV, dtype=torch.float64)
    prefix_floor = torch.full((), float("inf"), device=DEV, dtype=torch.float64)
    tol = 1e-10
    stride = 2 * (E + 4) ** 2 + 1

    for t in range(E):
        means, loss, ch = layers_means[t], layers_loss[t], children_by_t[t]
        keys = (means * (stride - 1)).round().long()
        group = (keys[:, 0] * stride + keys[:, 1]).unique(return_inverse=True)[1]
        costs = torch.zeros_like(loss).index_add_(0, group, flow[:, None] * loss)
        choose = (costs[:, 0] > costs[:, 1] + 1e-14).double()[group]
        upper = upper + torch.lerp(loss[:, 0], loss[:, 1], choose).dot(flow)

        strict = loss.amax(1) > tol
        guarded = (loss - tol).clamp_min(0.0)
        forced_costs = torch.zeros_like(loss).index_add_(0, group, forced[:, None] * guarded)
        conflict = forced_costs.amin(1).sum()
        lower = torch.maximum(lower, torch.minimum(prefix_floor, conflict))
        if t > 0:
            cost = forced * guarded.amax(1)
            prefix_floor = torch.minimum(prefix_floor, torch.where(cost > 0, cost, torch.inf).amin())
            forced = forced * strict

        optimal = (loss[:, 0] > tol).double()
        n_next = states_by_t[t + 1].size(0)

        def step_flow(f_cur: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
            p0, p1 = means[:, 0], means[:, 1]
            m0, m1 = f_cur * (1.0 - act), f_cur * act
            out = torch.zeros(n_next, device=DEV, dtype=torch.float64)
            out.scatter_add_(0, ch[:, 0], m0 * p0)
            out.scatter_add_(0, ch[:, 1], m0 * (1.0 - p0))
            out.scatter_add_(0, ch[:, 2], m1 * p1)
            out.scatter_add_(0, ch[:, 3], m1 * (1.0 - p1))
            return out

        flow = step_flow(flow, choose)
        forced = step_flow(forced, optimal)

    return {
        "v_star": v_star,
        "v_greedy": v_greedy,
        "greedy_gap": v_star - v_greedy,
        "means_h_lower": float(lower.item()),
        "means_h_upper": float(upper.item()),
    }


# ---------------------------------------------------------------------------
# Env 2 Exact DP: Zero-Residual 3-Outcome 2-Corridor Deep-Sea
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Env2Spec:
    name: str = "Env2_ZeroResidual_3Outcome_DeepSea"
    E: int = 10
    L0: int = 4
    L1: int = 4
    step_cost: float = 0.02
    alpha0: float = 1.0
    alpha1: float = 1.0
    alpha2: float = 1.0

    @property
    def trip(self) -> float:
        return (self.L0 - 1) * self.step_cost

    @property
    def num_states(self) -> int:
        return 1 + (self.L0 - 1) + (self.L1 - 1)


def solve_env2_exact_dp(spec: Env2Spec) -> dict[str, float]:
    E = spec.E
    a0, a1, a2 = spec.alpha0, spec.alpha1, spec.alpha2
    a_sum = a0 + a1 + a2

    def layer_states(t: int) -> list[tuple[int, int, int, int, int, int]]:
        rows = []
        for c0 in range(t + 1):
            for c1 in range(t - c0 + 1):
                for c2 in range(t - c0 - c1 + 1):
                    rem = t - c0 - c1 - c2
                    for d0 in range(rem + 1):
                        for d1 in range(rem - d0 + 1):
                            rows.append((c0, c1, c2, d0, d1, rem - d0 - d1))
        return rows

    states_cpu = [layer_states(t) for t in range(E + 1)]
    states_by_t = [torch.tensor(s, device=DEV, dtype=torch.long) for s in states_cpu]
    idx_maps = [{r: i for i, r in enumerate(s)} for s in states_cpu]
    children_by_t = [
        torch.tensor(
            [
                (
                    idx_maps[t + 1][(c0 + 1, c1, c2, d0, d1, d2)],
                    idx_maps[t + 1][(c0, c1 + 1, c2, d0, d1, d2)],
                    idx_maps[t + 1][(c0, c1, c2 + 1, d0, d1, d2)],
                    idx_maps[t + 1][(c0, c1, c2, d0 + 1, d1, d2)],
                    idx_maps[t + 1][(c0, c1, c2, d0, d1 + 1, d2)],
                    idx_maps[t + 1][(c0, c1, c2, d0, d1, d2 + 1)],
                )
                for c0, c1, c2, d0, d1, d2 in states_cpu[t]
            ],
            device=DEV,
            dtype=torch.long,
        )
        for t in range(E)
    ]

    val = torch.zeros(states_by_t[E].size(0), device=DEV, dtype=torch.float64)
    val_g = torch.zeros_like(val)
    layers_means, layers_loss, layers_probs = [], [], []
    for t in reversed(range(E)):
        st = states_by_t[t].double()
        n0 = st[:, 0] + st[:, 1] + st[:, 2] + a_sum
        p0_0, p0_m, p0_1 = (st[:, 0] + a0) / n0, (st[:, 1] + a1) / n0, (st[:, 2] + a2) / n0
        n1 = st[:, 3] + st[:, 4] + st[:, 5] + a_sum
        p1_0, p1_m, p1_1 = (st[:, 3] + a0) / n1, (st[:, 4] + a1) / n1, (st[:, 5] + a2) / n1
        ch = children_by_t[t]
        q0 = -spec.trip + p0_0 * val[ch[:, 0]] + p0_m * (0.5 + val[ch[:, 1]]) + p0_1 * (1.0 + val[ch[:, 2]])
        q1 = -spec.trip + p1_0 * val[ch[:, 3]] + p1_m * (0.5 + val[ch[:, 4]]) + p1_1 * (1.0 + val[ch[:, 5]])
        q = torch.stack((q0, q1), dim=1)
        val = q.amax(dim=1)

        m0, m1 = 0.5 * p0_m + p0_1, 0.5 * p1_m + p1_1
        qg0 = -spec.trip + p0_0 * val_g[ch[:, 0]] + p0_m * (0.5 + val_g[ch[:, 1]]) + p0_1 * (1.0 + val_g[ch[:, 2]])
        qg1 = -spec.trip + p1_0 * val_g[ch[:, 3]] + p1_m * (0.5 + val_g[ch[:, 4]]) + p1_1 * (1.0 + val_g[ch[:, 5]])
        val_g = torch.where(m1 > m0 + 1e-14, qg1, qg0)

        layers_means.append(torch.stack((m0, m1), dim=1))
        layers_loss.append(val[:, None] - q)
        layers_probs.append(torch.stack((p0_0, p0_m, p0_1, p1_0, p1_m, p1_1), dim=1))

    v_star, v_greedy = float(val[0].item()), float(val_g[0].item())

    layers_means.reverse()
    layers_loss.reverse()
    layers_probs.reverse()
    flow = torch.ones(1, device=DEV, dtype=torch.float64)
    forced = flow.clone()
    lower = torch.zeros((), device=DEV, dtype=torch.float64)
    upper = torch.zeros((), device=DEV, dtype=torch.float64)
    prefix_floor = torch.full((), float("inf"), device=DEV, dtype=torch.float64)
    tol = 1e-10
    stride = 4 * (E + 5) ** 2 + 1

    for t in range(E):
        means, loss, probs, ch = layers_means[t], layers_loss[t], layers_probs[t], children_by_t[t]
        keys = (means * (stride - 1)).round().long()
        group = (keys[:, 0] * stride + keys[:, 1]).unique(return_inverse=True)[1]
        costs = torch.zeros_like(loss).index_add_(0, group, flow[:, None] * loss)
        choose = (costs[:, 0] > costs[:, 1] + 1e-14).double()[group]
        upper = upper + torch.lerp(loss[:, 0], loss[:, 1], choose).dot(flow)

        strict = loss.amax(1) > tol
        guarded = (loss - tol).clamp_min(0.0)
        forced_costs = torch.zeros_like(loss).index_add_(0, group, forced[:, None] * guarded)
        conflict = forced_costs.amin(1).sum()
        lower = torch.maximum(lower, torch.minimum(prefix_floor, conflict))
        if t > 0:
            cost = forced * guarded.amax(1)
            prefix_floor = torch.minimum(prefix_floor, torch.where(cost > 0, cost, torch.inf).amin())
            forced = forced * strict

        optimal = (loss[:, 0] > tol).double()
        n_next = states_by_t[t + 1].size(0)

        def step_flow(f_cur: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
            m0, m1 = f_cur * (1.0 - act), f_cur * act
            out = torch.zeros(n_next, device=DEV, dtype=torch.float64)
            out.scatter_add_(0, ch[:, 0], m0 * probs[:, 0])
            out.scatter_add_(0, ch[:, 1], m0 * probs[:, 1])
            out.scatter_add_(0, ch[:, 2], m0 * probs[:, 2])
            out.scatter_add_(0, ch[:, 3], m1 * probs[:, 3])
            out.scatter_add_(0, ch[:, 4], m1 * probs[:, 4])
            out.scatter_add_(0, ch[:, 5], m1 * probs[:, 5])
            return out

        flow = step_flow(flow, choose)
        forced = step_flow(forced, optimal)

    return {
        "v_star": v_star,
        "v_greedy": v_greedy,
        "greedy_gap": v_star - v_greedy,
        "means_h_lower": float(lower.item()),
        "means_h_upper": float(upper.item()),
    }


# ---------------------------------------------------------------------------
# Meta-Learned Premium Network M_phi(z)
# ---------------------------------------------------------------------------
class PremiumNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# ---------------------------------------------------------------------------
# Shared Learner State & Interfaces
# ---------------------------------------------------------------------------
def build_initial_q(spec: Env1Spec | Env2Spec, B: int) -> torch.Tensor:
    S = spec.num_states
    q0 = torch.zeros(B, S, 2, device=DEV, dtype=torch.float32)
    if isinstance(spec, Env1Spec):
        p0 = spec.a0 / (spec.a0 + spec.b0)
        p1 = spec.a1 / (spec.a1 + spec.b1)
        q0[:, 0, 0] = spec.scale0 * p0 - spec.trip0
        q0[:, 0, 1] = spec.scale1 * p1 - spec.trip1
        for d in range(1, spec.L0):
            q0[:, d, 1] = spec.scale0 * p0 - (spec.L0 - 1 - d) * spec.step_cost0
        off = spec.L0 - 1
        for d in range(1, spec.L1):
            q0[:, off + d, 1] = spec.scale1 * p1 - (spec.L1 - 1 - d) * spec.step_cost1
    else:
        q0[:, 0, 0] = 0.5 - spec.trip
        q0[:, 0, 1] = 0.5 - spec.trip
        for d in range(1, spec.L0):
            q0[:, d, 1] = 0.5 - (spec.L0 - 1 - d) * spec.step_cost
        off = spec.L0 - 1
        for d in range(1, spec.L1):
            q0[:, off + d, 1] = 0.5 - (spec.L1 - 1 - d) * spec.step_cost
    return q0


def compute_exact_bayes_q(spec: Env1Spec | Env2Spec, counts: torch.Tensor) -> torch.Tensor:
    B = counts.size(0)
    S = spec.num_states
    qb = torch.zeros(B, S, 2, device=DEV, dtype=torch.float32)
    if isinstance(spec, Env1Spec):
        p0 = (counts[:, 0] + spec.a0) / (counts[:, 0] + counts[:, 1] + spec.a0 + spec.b0)
        p1 = (counts[:, 2] + spec.a1) / (counts[:, 2] + counts[:, 3] + spec.a1 + spec.b1)
        qb[:, 0, 0] = spec.scale0 * p0 - spec.trip0
        qb[:, 0, 1] = spec.scale1 * p1 - spec.trip1
        for d in range(1, spec.L0):
            qb[:, d, 1] = spec.scale0 * p0 - (spec.L0 - 1 - d) * spec.step_cost0
        off = spec.L0 - 1
        for d in range(1, spec.L1):
            qb[:, off + d, 1] = spec.scale1 * p1 - (spec.L1 - 1 - d) * spec.step_cost1
    else:
        n0 = counts[:, 0] + counts[:, 1] + counts[:, 2] + 3.0
        n1 = counts[:, 3] + counts[:, 4] + counts[:, 5] + 3.0
        m0 = (0.5 * (counts[:, 1] + 1.0) + (counts[:, 2] + 1.0)) / n0
        m1 = (0.5 * (counts[:, 4] + 1.0) + (counts[:, 5] + 1.0)) / n1
        qb[:, 0, 0] = m0 - spec.trip
        qb[:, 0, 1] = m1 - spec.trip
        for d in range(1, spec.L0):
            qb[:, d, 1] = m0 - (spec.L0 - 1 - d) * spec.step_cost
        off = spec.L0 - 1
        for d in range(1, spec.L1):
            qb[:, off + d, 1] = m1 - (spec.L1 - 1 - d) * spec.step_cost
    return qb


def interface_dim(spec: Env1Spec | Env2Spec, iface: str) -> int:
    S = spec.num_states
    cd = 4 if isinstance(spec, Env1Spec) else 6
    if iface == "a":
        return 2 + cd + S + 1
    if iface in ("b", "b3"):
        return 2 + 2 + 2 + 2 + S + 1
    if iface in ("b_no_n", "b3_no_n"):
        return 2 + 2 + 2 + S + 1
    if iface in ("c", "c*"):
        return 2 + S + 1
    raise ValueError(iface)


def make_features(
    iface: str,
    spec: Env1Spec | Env2Spec,
    b_idx: torch.Tensor,
    state_idx: torch.Tensor,
    h_col: torch.Tensor,
    ep: int,
    q: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    n_vis: torch.Tensor,
    counts: torch.Tensor,
    qb_ep: torch.Tensor | None,
    state_eye: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    s_oh = state_eye[state_idx]

    if iface in ("a", "c*"):
        assert qb_ep is not None
        q_cur = qb_ep[b_idx, state_idx]
        if iface == "a":
            z = torch.cat((q_cur, counts / float(spec.E), s_oh, h_col), dim=-1)
        else:
            z = torch.cat((q_cur, s_oh, h_col), dim=-1)
        return z, q_cur

    q_cur = q[b_idx, state_idx]
    if iface == "c":
        return torch.cat((q_cur, s_oh, h_col), dim=-1), q_cur

    if iface in ("b", "b3"):
        n_cur = n_vis[b_idx, state_idx]
        m_cur = torch.where(n_cur > 0, m[b_idx, state_idx] / (1.0 - BETA1 ** n_cur.clamp_min(1.0)), 0.0)
        v_cur = torch.where(n_cur > 0, v[b_idx, state_idx] / (1.0 - BETA2 ** n_cur.clamp_min(1.0)), 0.0)
        if iface == "b3":
            q_cur, m_cur, v_cur = round3(q_cur), round3(m_cur), round3(v_cur)
        z = torch.cat((q_cur, m_cur, v_cur, n_cur / float(spec.E), s_oh, h_col), dim=-1)
        return z, q_cur

    t_glob = max(1, ep)
    m_cur = m[b_idx, state_idx] / (1.0 - BETA1**t_glob)
    v_cur = v[b_idx, state_idx] / (1.0 - BETA2**t_glob)
    if iface == "b3_no_n":
        q_cur, m_cur, v_cur = round3(q_cur), round3(m_cur), round3(v_cur)
    z = torch.cat((q_cur, m_cur, v_cur, s_oh, h_col), dim=-1)
    return z, q_cur


def apply_episode_critic_update(
    iface: str,
    b_idx: torch.Tensor,
    q: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    n_vis: torch.Tensor,
    traj_s: list[torch.Tensor],
    traj_a: list[torch.Tensor],
    traj_r: list[torch.Tensor],
    traj_alive: list[torch.Tensor],
    ep: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    G = torch.zeros(b_idx.size(0), device=DEV, dtype=torch.float32)
    g_full = torch.zeros_like(q)
    hit_full = torch.zeros_like(q)
    for t_step in range(len(traj_r) - 1, -1, -1):
        G = traj_r[t_step] + G
        s_t, a_t, al_t = traj_s[t_step], traj_a[t_step], traj_alive[t_step]
        g_cur = q[b_idx, s_t, a_t] - G
        g_full[b_idx, s_t, a_t] = torch.where(al_t, g_cur, g_full[b_idx, s_t, a_t])
        hit_full[b_idx, s_t, a_t] = torch.where(al_t, torch.ones_like(g_cur), hit_full[b_idx, s_t, a_t])

    n_vis = n_vis + hit_full
    if iface in ("c", "b", "b3"):
        q = q - LR_SGD * g_full
        m = torch.where(hit_full > 0, BETA1 * m + (1.0 - BETA1) * g_full, m)
        v = torch.where(hit_full > 0, BETA2 * v + (1.0 - BETA2) * (g_full * g_full), v)
    elif iface in ("b_no_n", "b3_no_n"):
        t_glob = ep + 1
        bc1 = 1.0 - BETA1**t_glob
        bc2 = 1.0 - BETA2**t_glob
        m = BETA1 * m + (1.0 - BETA1) * g_full
        v = BETA2 * v + (1.0 - BETA2) * (g_full * g_full)
        q = q - LR_ADAM * (m / bc1) / (torch.sqrt(v / bc2) + 1e-8)

    return q, m, v, n_vis, G


# ---------------------------------------------------------------------------
# ZERO-VARIANCE EXACT POLICY EVALUATION + BAIL DIAGNOSTIC
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_policy_exact(
    spec: Env1Spec | Env2Spec,
    iface: str,
    net: PremiumNet,
    visit_hook=None,
) -> tuple[float, float]:
    S, E = spec.num_states, spec.E
    L_max = max(spec.L0, spec.L1)
    off1 = spec.L0 - 1
    cd = 4 if isinstance(spec, Env1Spec) else 6
    state_eye = torch.eye(S, device=DEV, dtype=torch.float32)

    q = build_initial_q(spec, 1)
    m = torch.zeros_like(q)
    v = torch.zeros_like(q)
    n_vis = torch.zeros_like(q)
    counts = torch.zeros(1, cd, device=DEV, dtype=torch.float32)
    mass = torch.ones(1, device=DEV, dtype=torch.float64)
    total_expected_ret = torch.zeros((), device=DEV, dtype=torch.float64)
    total_bail_mass = torch.zeros((), device=DEV, dtype=torch.float64)

    for ep in range(E):
        N = mass.size(0)
        b_idx = torch.arange(N, device=DEV)
        h_col = torch.full((N, 1), float(E - ep) / float(E), device=DEV, dtype=torch.float32)
        qb_ep = compute_exact_bayes_q(spec, counts) if iface in ("a", "c*") else None

        if visit_hook is not None and ep > 0:
            visit_hook(ep, q[:, 0], m[:, 0], v[:, 0], n_vis[:, 0], counts, mass)

        state = torch.zeros(N, device=DEV, dtype=torch.long)
        alive = torch.ones(N, device=DEV, dtype=torch.bool)
        corr = torch.zeros(N, device=DEV, dtype=torch.long)
        depth = torch.zeros(N, device=DEV, dtype=torch.long)
        reached_leaf = torch.zeros(N, device=DEV, dtype=torch.bool)
        leaf_corr = torch.zeros(N, device=DEV, dtype=torch.long)
        leaf_step_idx = torch.full((N,), -1, device=DEV, dtype=torch.long)

        traj_s, traj_a, traj_r_base, traj_alive = [], [], [], []
        for step in range(L_max):
            z, q_cur = make_features(
                iface, spec, b_idx, state, h_col, ep, q, m, v, n_vis, counts, qb_ep, state_eye
            )
            act = (q_cur + net(z)).argmax(dim=-1)

            rew_base = torch.zeros(N, device=DEV, dtype=torch.float32)
            next_state, next_alive, next_corr, next_depth = state.clone(), alive.clone(), corr.clone(), depth.clone()

            if step == 0:
                next_corr = act
                is_c0, is_c1 = alive & (act == 0), alive & (act == 1)
                if spec.L0 == 1:
                    reached_leaf = reached_leaf | is_c0
                    leaf_corr = torch.where(is_c0, torch.zeros_like(leaf_corr), leaf_corr)
                    leaf_step_idx = torch.where(is_c0, torch.full_like(leaf_step_idx, step), leaf_step_idx)
                    next_alive = next_alive & (~is_c0)
                else:
                    c0_cost = spec.step_cost0 if isinstance(spec, Env1Spec) else spec.step_cost
                    rew_base = rew_base - is_c0.float() * c0_cost
                    next_depth = torch.where(is_c0, torch.ones_like(depth), next_depth)
                    next_state = torch.where(is_c0, torch.ones_like(state), next_state)
                c1_cost = spec.step_cost1 if isinstance(spec, Env1Spec) else spec.step_cost
                rew_base = rew_base - is_c1.float() * c1_cost
                next_depth = torch.where(is_c1, torch.ones_like(depth), next_depth)
                next_state = torch.where(is_c1, torch.full_like(state, off1 + 1), next_state)
            else:
                bail, cont = alive & (act == 0), alive & (act == 1)
                total_bail_mass = total_bail_mass + (mass * bail.double()).sum()
                next_alive = next_alive & (~bail)
                cont_c0, cont_c1 = cont & (corr == 0), cont & (corr == 1)
                if spec.L0 > 1:
                    leaf0 = cont_c0 & (depth == spec.L0 - 1)
                    mid0 = cont_c0 & (depth < spec.L0 - 1)
                    c0_cost = spec.step_cost0 if isinstance(spec, Env1Spec) else spec.step_cost
                    rew_base = rew_base - mid0.float() * c0_cost
                    next_depth = torch.where(mid0, depth + 1, next_depth)
                    next_state = torch.where(mid0, depth + 1, next_state)
                    reached_leaf = reached_leaf | leaf0
                    leaf_corr = torch.where(leaf0, torch.zeros_like(leaf_corr), leaf_corr)
                    leaf_step_idx = torch.where(leaf0, torch.full_like(leaf_step_idx, step), leaf_step_idx)
                    next_alive = next_alive & (~leaf0)
                leaf1 = cont_c1 & (depth == spec.L1 - 1)
                mid1 = cont_c1 & (depth < spec.L1 - 1)
                c1_cost = spec.step_cost1 if isinstance(spec, Env1Spec) else spec.step_cost
                rew_base = rew_base - mid1.float() * c1_cost
                next_depth = torch.where(mid1, depth + 1, next_depth)
                next_state = torch.where(mid1, off1 + depth + 1, next_state)
                reached_leaf = reached_leaf | leaf1
                leaf_corr = torch.where(leaf1, torch.ones_like(leaf_corr), leaf_corr)
                leaf_step_idx = torch.where(leaf1, torch.full_like(leaf_step_idx, step), leaf_step_idx)
                next_alive = next_alive & (~leaf1)

            traj_s.append(state)
            traj_a.append(act)
            traj_r_base.append(rew_base)
            traj_alive.append(alive)
            state, alive, corr, depth = next_state, next_alive, next_corr, next_depth

        ep_base_cost = torch.stack(traj_r_base, dim=0).sum(dim=0).double()
        if isinstance(spec, Env1Spec):
            p0 = (counts[:, 0].double() + spec.a0) / (counts[:, 0].double() + counts[:, 1].double() + spec.a0 + spec.b0)
            p1 = (counts[:, 2].double() + spec.a1) / (counts[:, 2].double() + counts[:, 3].double() + spec.a1 + spec.b1)
            p_leaf = torch.where(leaf_corr == 0, p0, p1)
            scale_leaf = torch.where(leaf_corr == 0, spec.scale0, spec.scale1)
            exp_leaf_r = torch.where(reached_leaf, p_leaf * scale_leaf, 0.0)
            total_expected_ret = total_expected_ret + (mass * (ep_base_cost + exp_leaf_r)).sum()
            if ep == E - 1:
                break
            K = 2
            prob_branches = torch.stack(
                (torch.where(reached_leaf, p_leaf, 1.0), torch.where(reached_leaf, 1.0 - p_leaf, 0.0)), dim=1
            )
            leaf_r_branches = torch.stack(
                (torch.where(reached_leaf, scale_leaf.float(), 0.0), torch.zeros(N, device=DEV)), dim=1
            )
            c_inc = torch.zeros(N, K, cd, device=DEV, dtype=torch.float32)
            is_l0, is_l1 = (reached_leaf & (leaf_corr == 0)).float(), (reached_leaf & (leaf_corr == 1)).float()
            c_inc[:, 0, 0], c_inc[:, 1, 1], c_inc[:, 0, 2], c_inc[:, 1, 3] = is_l0, is_l0, is_l1, is_l1
        else:
            n0 = counts[:, 0].double() + counts[:, 1].double() + counts[:, 2].double() + 3.0
            n1 = counts[:, 3].double() + counts[:, 4].double() + counts[:, 5].double() + 3.0
            pr0 = torch.where(leaf_corr == 0, (counts[:, 0].double() + 1.0) / n0, (counts[:, 3].double() + 1.0) / n1)
            prm = torch.where(leaf_corr == 0, (counts[:, 1].double() + 1.0) / n0, (counts[:, 4].double() + 1.0) / n1)
            pr1 = torch.where(leaf_corr == 0, (counts[:, 2].double() + 1.0) / n0, (counts[:, 5].double() + 1.0) / n1)
            exp_leaf_r = torch.where(reached_leaf, 0.5 * prm + pr1, 0.0)
            total_expected_ret = total_expected_ret + (mass * (ep_base_cost + exp_leaf_r)).sum()
            if ep == E - 1:
                break
            K = 3
            prob_branches = torch.stack(
                (
                    torch.where(reached_leaf, pr0, 1.0),
                    torch.where(reached_leaf, prm, 0.0),
                    torch.where(reached_leaf, pr1, 0.0),
                ),
                dim=1,
            )
            leaf_r_branches = torch.stack(
                (
                    torch.zeros(N, device=DEV),
                    torch.where(reached_leaf, torch.full((N,), 0.5, device=DEV), 0.0),
                    torch.where(reached_leaf, torch.ones(N, device=DEV), 0.0),
                ),
                dim=1,
            )
            c_inc = torch.zeros(N, K, cd, device=DEV, dtype=torch.float32)
            is_l0, is_l1 = (reached_leaf & (leaf_corr == 0)).float(), (reached_leaf & (leaf_corr == 1)).float()
            c_inc[:, 0, 0], c_inc[:, 1, 1], c_inc[:, 2, 2] = is_l0, is_l0, is_l0
            c_inc[:, 0, 3], c_inc[:, 1, 4], c_inc[:, 2, 5] = is_l1, is_l1, is_l1

        child_mass = (mass[:, None] * prob_branches).reshape(-1)
        keep = child_mass > 0.0
        parent_idx = torch.arange(N, device=DEV).repeat_interleave(K)[keep]
        branch_idx = torch.arange(K, device=DEV).repeat(N)[keep]

        mass = child_mass[keep]
        counts = counts[parent_idx] + c_inc[parent_idx, branch_idx]

        if iface in ("a", "c*") and visit_hook is None:
            c_int = counts.long()
            base_m = E + 1
            key = c_int[:, 0]
            for j in range(1, cd):
                key = key * base_m + c_int[:, j]
            uniq, inv = key.unique(return_inverse=True)
            first = torch.full((uniq.numel(),), mass.numel(), device=DEV).scatter_reduce(
                0, inv, torch.arange(mass.numel(), device=DEV), "amin"
            )
            counts = counts[first]
            mass = torch.zeros(uniq.numel(), device=DEV, dtype=torch.float64).index_add_(0, inv, mass)
            q = build_initial_q(spec, uniq.numel())
            m = torch.zeros_like(q)
            v = torch.zeros_like(q)
            n_vis = torch.zeros_like(q)
        else:
            q_c, m_c, v_c, n_c = q[parent_idx], m[parent_idx], v[parent_idx], n_vis[parent_idx]
            l_step_c = leaf_step_idx[parent_idx]
            l_rew_c = leaf_r_branches[parent_idx, branch_idx]
            t_s_c = [ts[parent_idx] for ts in traj_s]
            t_a_c = [ta[parent_idx] for ta in traj_a]
            t_al_c = [tal[parent_idx] for tal in traj_alive]
            t_r_c = [
                tr[parent_idx] + torch.where(l_step_c == s_idx, l_rew_c, 0.0)
                for s_idx, tr in enumerate(traj_r_base)
            ]
            cb_idx = torch.arange(mass.size(0), device=DEV)
            q, m, v, n_vis, _ = apply_episode_critic_update(
                iface, cb_idx, q_c, m_c, v_c, n_c, t_s_c, t_a_c, t_r_c, t_al_c, ep
            )

    assert abs(float(mass.sum().item()) - 1.0) < 1e-10
    return float(total_expected_ret.item()), float(total_bail_mass.item()) / float(E)


# ---------------------------------------------------------------------------
# Exact State-Recovery Diagnostic (Can learner state recover visit count / mean?)
# ---------------------------------------------------------------------------
def run_recovery_check(spec: Env1Spec | Env2Spec, iface: str, net: PremiumNet):
    """Measure exact R^2 of predicting corridor visit count n_0 (and zero-res count n_mid on Env2)
    from rounded learner hub state (q3, m3, v3) vs (q3, m3, v3, n)."""
    rows = []

    def hook(ep, q_h, m_h, v_h, n_h, counts, mass):
        if iface in ("b", "b3"):
            m_use = torch.where(n_h > 0, m_h / (1.0 - BETA1 ** n_h.clamp_min(1.0)), 0.0)
            v_use = torch.where(n_h > 0, v_h / (1.0 - BETA2 ** n_h.clamp_min(1.0)), 0.0)
        else:
            m_use = m_h / (1.0 - BETA1**ep)
            v_use = v_h / (1.0 - BETA2**ep)
        # Corridor 0 stats
        if isinstance(spec, Env1Spec):
            n0_true = counts[:, 0] + counts[:, 1]
            target2 = counts[:, 0]  # success count
        else:
            n0_true = counts[:, 0] + counts[:, 1] + counts[:, 2]
            target2 = counts[:, 1]  # zero-residual (r=0.5) count!
        rows.append(
            torch.stack(
                (
                    round3(q_h[:, 0]).double(),
                    round3(m_use[:, 0]).double(),
                    round3(v_use[:, 0]).double(),
                    n_h[:, 0].double(),
                    torch.full_like(n0_true, float(ep), dtype=torch.float64),
                    n0_true.double(),
                    target2.double(),
                    mass,
                ),
                dim=-1,
            )
        )

    eval_policy_exact(spec, iface, net, visit_hook=hook)
    x = torch.cat(rows, dim=0)
    q3, m3, v3, n_vis, ep_c, n_true, t2, w = x.unbind(-1)

    def r2(key: torch.Tensor, target: torch.Tensor) -> float:
        _, inv = torch.unique(key, dim=0, return_inverse=True)
        k_sz = int(inv.max().item()) + 1
        wg = torch.zeros(k_sz, device=DEV, dtype=torch.float64).index_add_(0, inv, w)
        tg = torch.zeros(k_sz, device=DEV, dtype=torch.float64).index_add_(0, inv, w * target)
        resid = (w * (target - (tg / wg)[inv]) ** 2).sum() / w.sum()
        mean = (w * target).sum() / w.sum()
        var = (w * (target - mean) ** 2).sum() / w.sum()
        return float((1.0 - resid / var.clamp_min(1e-12)).item())

    k_qmv = torch.stack((q3, m3, v3, ep_c), dim=-1)
    k_qmvn = torch.stack((q3, m3, v3, n_vis, ep_c), dim=-1)
    t2_name = "succ0" if isinstance(spec, Env1Spec) else "zero_res_mid0"
    print(
        f"    recovery [{iface:<7}]  R2(n_vis | q3,m3,v3,ep)={r2(k_qmv, n_true):.4f}  "
        f"R2({t2_name} | q3,m3,v3,ep)={r2(k_qmv, t2):.4f}  "
        f"R2({t2_name} | +n)={r2(k_qmvn, t2):.4f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Fast No-Grad Rollout + Rao-Blackwellized RLOO + Batched Backward Meta-Train
# ---------------------------------------------------------------------------
def sample_worlds_fast(spec: Env1Spec | Env2Spec, n_worlds: int) -> torch.Tensor:
    if isinstance(spec, Env1Spec):
        # Beta(1, 1) == Uniform(0, 1)
        assert spec.a0 == 1.0 and spec.b0 == 1.0 and spec.a1 == 1.0 and spec.b1 == 1.0
        return torch.rand(n_worlds, 2, device=DEV)
    # Dirichlet(1, 1, 1) == normalized Exp(1)
    e = -torch.log(torch.rand(n_worlds, 2, 3, device=DEV).clamp_min(1e-12))
    return e / e.sum(dim=-1, keepdim=True)


def meta_train_interface(
    spec: Env1Spec | Env2Spec,
    iface: str,
    v_star: float,
    iters: int = 1000,
    n_worlds: int = 512,
    group_size: int = 8,
    lr: float = 1.5e-3,
    eval_every: int = 250,
    seed: int = 1,
) -> tuple[dict[str, float], PremiumNet]:
    torch.manual_seed(seed)
    net = PremiumNet(interface_dim(spec, iface), hidden=96).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr * 0.05)

    B = n_worlds * group_size
    S, E = spec.num_states, spec.E
    L_max = max(spec.L0, spec.L1)
    off1 = spec.L0 - 1
    cd = 4 if isinstance(spec, Env1Spec) else 6
    state_eye = torch.eye(S, device=DEV, dtype=torch.float32)
    b_idx = torch.arange(B, device=DEV)
    h_cols = [torch.full((B, 1), float(E - ep) / float(E), device=DEV, dtype=torch.float32) for ep in range(E)]

    best_exact_ret = -1e9
    best_bail = 0.0
    best_state = None

    for it in range(1, iters + 1):
        frac = (it - 1) / max(1, iters - 1)
        temp = 0.06 * (0.015 / 0.06) ** frac

        w_base = sample_worlds_fast(spec, n_worlds)
        worlds = w_base.repeat_interleave(group_size, dim=0)
        if isinstance(spec, Env1Spec):
            exp_r0 = spec.scale0 * worlds[:, 0]
            exp_r1 = spec.scale1 * worlds[:, 1]
        else:
            exp_r0 = 0.5 * worlds[:, 0, 1] + worlds[:, 0, 2]
            exp_r1 = 0.5 * worlds[:, 1, 1] + worlds[:, 1, 2]

        zs, bases, acts, masks, ep_ids = [], [], [], [], []
        rb_ep_rets = torch.zeros(B, E, device=DEV, dtype=torch.float32)

        with torch.no_grad():
            q = build_initial_q(spec, B)
            m = torch.zeros_like(q)
            v = torch.zeros_like(q)
            n_vis = torch.zeros_like(q)
            counts = torch.zeros(B, cd, device=DEV, dtype=torch.float32)

            for ep in range(E):
                h_col = h_cols[ep]
                qb_ep = compute_exact_bayes_q(spec, counts) if iface in ("a", "c*") else None

                state = torch.zeros(B, device=DEV, dtype=torch.long)
                alive = torch.ones(B, device=DEV, dtype=torch.bool)
                corr = torch.zeros(B, device=DEV, dtype=torch.long)
                depth = torch.zeros(B, device=DEV, dtype=torch.long)

                traj_s, traj_a, traj_r, traj_alive = [], [], [], []
                rb_ret = torch.zeros(B, device=DEV, dtype=torch.float32)

                for step in range(L_max):
                    z, q_cur = make_features(
                        iface, spec, b_idx, state, h_col, ep, q, m, v, n_vis, counts, qb_ep, state_eye
                    )
                    probs = F.softmax((q_cur + net(z)) / temp, dim=-1)
                    act = (torch.rand(B, device=DEV) < probs[:, 1]).long()

                    zs.append(z)
                    bases.append(q_cur)
                    acts.append(act)
                    masks.append(alive.float())
                    ep_ids.append(ep)

                    rew = torch.zeros(B, device=DEV, dtype=torch.float32)
                    next_state, next_alive, next_corr, next_depth = state, alive, corr, depth

                    if step == 0:
                        next_corr = act
                        is_c0, is_c1 = alive & (act == 0), alive & (act == 1)
                        if spec.L0 == 1:
                            if isinstance(spec, Env1Spec):
                                obs = (torch.rand(B, device=DEV) < worlds[:, 0]).float()
                                rew = rew + is_c0.float() * (spec.scale0 * obs)
                                counts[:, 0] += is_c0.float() * obs
                                counts[:, 1] += is_c0.float() * (1.0 - obs)
                            else:
                                u = torch.rand(B, device=DEV)
                                p0 = worlds[:, 0]
                                is_0 = u < p0[:, 0]
                                is_m = (~is_0) & (u < p0[:, 0] + p0[:, 1])
                                is_1 = ~(is_0 | is_m)
                                rew = rew + is_c0.float() * (0.5 * is_m.float() + is_1.float())
                                counts[:, 0] += (is_c0 & is_0).float()
                                counts[:, 1] += (is_c0 & is_m).float()
                                counts[:, 2] += (is_c0 & is_1).float()
                            rb_ret = rb_ret + is_c0.float() * exp_r0
                            next_alive = next_alive & (~is_c0)
                        else:
                            c0_cost = spec.step_cost0 if isinstance(spec, Env1Spec) else spec.step_cost
                            rew = rew - is_c0.float() * c0_cost
                            rb_ret = rb_ret - is_c0.float() * c0_cost
                            next_depth = torch.where(is_c0, 1, next_depth)
                            next_state = torch.where(is_c0, 1, next_state)

                        c1_cost = spec.step_cost1 if isinstance(spec, Env1Spec) else spec.step_cost
                        rew = rew - is_c1.float() * c1_cost
                        rb_ret = rb_ret - is_c1.float() * c1_cost
                        next_depth = torch.where(is_c1, 1, next_depth)
                        next_state = torch.where(is_c1, off1 + 1, next_state)
                    else:
                        bail, cont = alive & (act == 0), alive & (act == 1)
                        next_alive = next_alive & (~bail)
                        cont_c0, cont_c1 = cont & (corr == 0), cont & (corr == 1)

                        if spec.L0 > 1:
                            leaf0 = cont_c0 & (depth == spec.L0 - 1)
                            mid0 = cont_c0 & (depth < spec.L0 - 1)
                            c0_cost = spec.step_cost0 if isinstance(spec, Env1Spec) else spec.step_cost
                            rew = rew - mid0.float() * c0_cost
                            rb_ret = rb_ret - mid0.float() * c0_cost
                            next_depth = torch.where(mid0, depth + 1, next_depth)
                            next_state = torch.where(mid0, depth + 1, next_state)
                            if isinstance(spec, Env1Spec):
                                obs = (torch.rand(B, device=DEV) < worlds[:, 0]).float()
                                rew = rew + leaf0.float() * (spec.scale0 * obs)
                                counts[:, 0] += leaf0.float() * obs
                                counts[:, 1] += leaf0.float() * (1.0 - obs)
                            else:
                                u = torch.rand(B, device=DEV)
                                p0 = worlds[:, 0]
                                is_0 = u < p0[:, 0]
                                is_m = (~is_0) & (u < p0[:, 0] + p0[:, 1])
                                is_1 = ~(is_0 | is_m)
                                rew = rew + leaf0.float() * (0.5 * is_m.float() + is_1.float())
                                counts[:, 0] += (leaf0 & is_0).float()
                                counts[:, 1] += (leaf0 & is_m).float()
                                counts[:, 2] += (leaf0 & is_1).float()
                            rb_ret = rb_ret + leaf0.float() * exp_r0
                            next_alive = next_alive & (~leaf0)

                        leaf1 = cont_c1 & (depth == spec.L1 - 1)
                        mid1 = cont_c1 & (depth < spec.L1 - 1)
                        c1_cost = spec.step_cost1 if isinstance(spec, Env1Spec) else spec.step_cost
                        rew = rew - mid1.float() * c1_cost
                        rb_ret = rb_ret - mid1.float() * c1_cost
                        next_depth = torch.where(mid1, depth + 1, next_depth)
                        next_state = torch.where(mid1, off1 + depth + 1, next_state)
                        if isinstance(spec, Env1Spec):
                            obs = (torch.rand(B, device=DEV) < worlds[:, 1]).float()
                            rew = rew + leaf1.float() * (spec.scale1 * obs)
                            counts[:, 2] += leaf1.float() * obs
                            counts[:, 3] += leaf1.float() * (1.0 - obs)
                        else:
                            u = torch.rand(B, device=DEV)
                            p1 = worlds[:, 1]
                            is_0 = u < p1[:, 0]
                            is_m = (~is_0) & (u < p1[:, 0] + p1[:, 1])
                            is_1 = ~(is_0 | is_m)
                            rew = rew + leaf1.float() * (0.5 * is_m.float() + is_1.float())
                            counts[:, 3] += (leaf1 & is_0).float()
                            counts[:, 4] += (leaf1 & is_m).float()
                            counts[:, 5] += (leaf1 & is_1).float()
                        rb_ret = rb_ret + leaf1.float() * exp_r1
                        next_alive = next_alive & (~leaf1)

                    traj_s.append(state)
                    traj_a.append(act)
                    traj_r.append(rew)
                    traj_alive.append(alive)
                    state, alive, corr, depth = next_state, next_alive, next_corr, next_depth

                q, m, v, n_vis, _ = apply_episode_critic_update(
                    iface, b_idx, q, m, v, n_vis, traj_s, traj_a, traj_r, traj_alive, ep
                )
                rb_ep_rets[:, ep] = rb_ret

        rtg = rb_ep_rets.flip(1).cumsum(1).flip(1)
        rtg_g = rtg.view(n_worlds, group_size, E)
        adv = (rtg_g - (rtg_g.sum(dim=1, keepdim=True) - rtg_g) / float(group_size - 1)).reshape(B, E)
        adv = adv / (adv.std() + 1e-8)

        opt.zero_grad(set_to_none=True)
        n_steps = len(zs)
        chunk = 20
        for lo in range(0, n_steps, chunk):
            hi = min(n_steps, lo + chunk)
            z_b = torch.stack(zs[lo:hi])
            q_b = torch.stack(bases[lo:hi])
            a_b = torch.stack(acts[lo:hi])
            m_b = torch.stack(masks[lo:hi])
            adv_b = torch.stack([adv[:, ep_ids[k]] for k in range(lo, hi)])
            logp = F.log_softmax((q_b + net(z_b)) / temp, dim=-1).gather(-1, a_b[..., None]).squeeze(-1)
            (-(adv_b * logp * m_b).sum() / float(B)).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()

        if it % eval_every == 0 or it == iters:
            exact_ret, bail_rate = eval_policy_exact(spec, iface, net)
            if exact_ret > best_exact_ret:
                best_exact_ret = exact_ret
                best_bail = bail_rate
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    assert best_state is not None
    net.load_state_dict(best_state)
    final_exact_ret, final_bail = eval_policy_exact(spec, iface, net)
    return {"exact_ret": final_exact_ret, "exact_gap": v_star - final_exact_ret, "bail_rate": final_bail}, net


def run_benchmark(spec: Env1Spec | Env2Spec, dp_info: dict[str, float], ifaces: list[str], iters: int):
    print(f"\n=====================================================================")
    print(f" {spec.name} (E={spec.E}, L0={spec.L0}, L1={spec.L1}) [EXACT ZERO-MC EVAL]")
    print(f"   Exact DP V*              = {dp_info['v_star']:.6f}")
    print(f"   Exact Bayes Greedy gap   = {dp_info['greedy_gap']:.6f}  (V={dp_info['v_greedy']:.6f})")
    print(
        f"   Exact det means+h gap    = [{dp_info['means_h_lower']:.6f}, "
        f"{dp_info['means_h_upper']:.6f}]"
    )
    print(f"=====================================================================", flush=True)

    for iface in ifaces:
        t0 = time.perf_counter()
        res, net = meta_train_interface(spec, iface, v_star=dp_info["v_star"], iters=iters, seed=1)
        dt = time.perf_counter() - t0
        print(
            f"  R2 ({iface:<8})  exact_gap={res['exact_gap']:+.6f}  "
            f"(V={res['exact_ret']:.6f}, bail={res['bail_rate']:.4f})  [{dt:.1f}s]",
            flush=True,
        )
        if iface in ("b", "b_no_n"):
            run_recovery_check(spec, iface, net)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=["1", "2", "both"], default="both")
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--ifaces", default="a,b,b3,b_no_n,b3_no_n,c,c*")
    args = parser.parse_args()
    ifaces = args.ifaces.split(",")

    t_all = time.perf_counter()
    print(f"Running R2 Meta-Deep-Sea Interface Benchmark on {DEV} (env={args.env}, iters={args.iters})", flush=True)

    if args.env in ("1", "both"):
        spec1 = Env1Spec()
        dp1 = solve_env1_exact_dp(spec1)
        run_benchmark(spec1, dp1, ifaces, iters=args.iters)

    if args.env in ("2", "both"):
        spec2 = Env2Spec()
        dp2 = solve_env2_exact_dp(spec2)
        run_benchmark(spec2, dp2, ifaces, iters=args.iters)

    print(f"\nTotal wall time: {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
