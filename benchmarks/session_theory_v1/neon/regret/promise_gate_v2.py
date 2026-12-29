"""Decisive promise gate for finite-horizon two-sided residual V(s, h) critics (Lead 2cb7e06f).

Same harness and exact Astra identity as `where_a_promise_goes.py` / `does_settling_keep_promises.py`:
    gain + change of h at the end = promise (at p) + (places x promise) + (places x old miss)
where each critic generates its own landing-slope moves (rms .03, .1, .2; 24 common episodes per rule;
simulator only measures).  For V(s, h) anchored at V(., 0) = 0, `change of h at the end` is identically 0.

Arms (all fitted strictly causally on rows 0..N-1 of each life, with built-in synthetic UT1-UT2 run first):
  - saved:      saved v5 Q0 + plain (512, 512) MLP body (exact baseline of `does_settling_keep_promises.py`).
  - bare:       Lead's "bare idea" — V(s, h) = h * f_V(norm(s), h/1000) (one plain net, V(., 0) = 0),
                minimal consistency act term dA(s, a, h) = h * g_A(norm(s), h/1000) . (a - m(s)) (same
                pay-per-remaining-turn units, same plain net & coupled L2, zero hand-set eps_A / 100:1),
                two-sided deterministic Bellman residual on lived rows, same plain MLP body.
  - bare_1side: control arm (Lead bb0efdbe / item 55) — exact same BareVANet & plain body & V(., 0) = 0,
                taught by the ordinary one-sided (semi-gradient, stop_grad on V(s', h-1)) lesson.
  - full:       full proposal (3b598e21) — V(s, h) = h * rho(s) + (1 - exp(-c_h h)) * (u . s_std_unclipped)
                + (g_res(s, h/1000) - g_res(s, 0)), A = h * a_rate + 0.1 * mask * a_trans centered at m(s),
                two-sided residual, control-affine-skip body f(s,a)=d(s)+B(s)a+g(s,a).
  - full_1side: factorial control at rms .1 — exact same FullCriticNet & affine body, taught one-sided
                (vn.detach()), added after synthetic UT1 (job 50008, zero HalfCheetah data touched) revealed
                two-sided residual fails fall pricing (0.00x) while bare_1side nails UT1 (1.00x).
  - bare_noA:   ablation at rms .1 — same bare V(s, h) with dA = 0 (no old-rule act correction).

Kill gate (Lead 2cb7e06f, bb0efdbe):
  At rms .1, paired over lives, `|places x old miss|` must at least halve relative to `saved` at BOTH
  ages 39 and 49 (without collapsing `promise` toward zero), checked BOTH on each critic's own issued
  moves AND in the full critic x issued-move matrix on identical moves.

Pre-registered guesses (Neon, written before any HalfCheetah run):
  G1 (Kill gate at .1, both ages 39 & 49 without promise collapse):
      bare passes: 25%; bare_1side passes: 25%; full passes: 40%.
  G1b (bare vs bare_1side at .1): within 30% of each other on |places x old miss| (55% sure); if bare
      beats bare_1side by > 20%, two-sided (h-1)(f_V(s_t)-f_V(s_{t+1})) stride-smoothing is the likely cause.
  G2 (bare vs bare_noA at .1): bare beats bare_noA on real gain in >= 60% of lives (60%).
  G3 (Fall pricing on spells down, h = 500): full prices falls >= 3x deeper than saved (~-140) (75%),
      bare >= 3x deeper (55%), with V(s_0, 1000) within +-25% of recent 5-ep return (70%).
  G4 (Control-affine body): improves held-out next-2000-row state R^2 by +0.002..+0.01 over plain MLP (65%).
  G5 (Runtime): ~110-150s per age for all 39 lives (23 old + 16 natural, 14 move lanes) on 4 CPU threads.

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/promise_gate_v1.py 39|49
"""
import glob
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet, make_mlp  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("landing", "handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
SIG = 0.1
DEV = torch.device("cuda")
EPS = 24
BODY_STEPS = 6000
CRITIC_STEPS = 6000
BATCH = 512
CRITIC_BATCH = 256
SIZES = (0.03, 0.1, 0.2)
H_EP = 1000
L2_LAMBDA = 1e-4


# ---------- Network modules (pure-parameter nn.Modules for clean vmap/stack_module_state) ----------

class BareVNet(nn.Module):
    """One plain net V(s, h) = h * f_V(norm(s), h / H_EP), identically 0 at h = 0."""

    def __init__(self, obs_dim: int = 17, width: int = 256):
        super().__init__()
        self.net = make_mlp(obs_dim + 1, (width, width, width), 1, zero_last=True)

    def forward(self, ns: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        # ns: (..., obs_dim), h: (..., 1) in [0, H_EP]
        x = torch.cat((ns, h / float(H_EP)), dim=-1)
        return (h * self.net(x)).squeeze(-1)


class BareVANet(nn.Module):
    """Bare V(s, h) + minimal linear-in-(a - m) consistency act term g_A(norm(s), h/H) . (a - m)."""

    def __init__(self, obs_dim: int = 17, act_dim: int = 6, width: int = 256):
        super().__init__()
        self.v_net = make_mlp(obs_dim + 1, (width, width, width), 1, zero_last=True)
        self.a_net = make_mlp(obs_dim + 1, (width, width, width), act_dim, zero_last=True)

    def value(self, ns: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        x = torch.cat((ns, h / float(H_EP)), dim=-1)
        return (h * self.v_net(x)).squeeze(-1)

    def delta_a(self, ns: torch.Tensor, h: torch.Tensor, da: torch.Tensor) -> torch.Tensor:
        x = torch.cat((ns, h / float(H_EP)), dim=-1)
        return (h * (self.a_net(x) * da).sum(dim=-1, keepdim=True)).squeeze(-1)


class FullCriticNet(nn.Module):
    """Full proposal (3b598e21):
       V(s, h) = h * rho(ns) + (1 - exp(-c_h * h)) * (u . s_unclipped) + (g_res(ns, h/H) - g_res(ns, 0))
       A(s, a, h) = h * a_rate(ns, a) + eps_A * mask * a_trans(ns, a, h/H), eps_A = 0.1.
    """

    def __init__(self, obs_dim: int = 17, act_dim: int = 6, width: int = 256, eps_a: float = 0.1):
        super().__init__()
        self.eps_a = eps_a
        self.rho = make_mlp(obs_dim, (width, width), 1, zero_last=True)
        self.g_res = make_mlp(obs_dim + 1, (width, width), 1, zero_last=True)
        self.u = nn.Parameter(torch.zeros(obs_dim))
        self.raw_c = nn.Parameter(torch.tensor([-3.0]))  # softplus(-3) ~= 0.049 (~20-turn init)
        self.a_rate = make_mlp(obs_dim + act_dim, (128, 128), 1, zero_last=True)
        self.a_trans = make_mlp(obs_dim + act_dim + 1, (128, 128), 1, zero_last=True)

    def value(self, ns: torch.Tensor, s_unclipped: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        u_h = h / float(H_EP)
        zeros = torch.zeros_like(u_h)
        c_h = F.softplus(self.raw_c)
        rate = self.rho(ns)
        lin = (1.0 - torch.exp(-c_h * h)) * (s_unclipped * self.u).sum(dim=-1, keepdim=True)
        trans = self.g_res(torch.cat((ns, u_h), dim=-1)) - self.g_res(torch.cat((ns, zeros), dim=-1))
        return (h * rate + lin + trans).squeeze(-1)

    def adv_raw(self, ns: torch.Tensor, a: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        u_h = h / float(H_EP)
        mask = h.clamp(max=1.0)
        sa = torch.cat((ns, a), dim=-1)
        ar = self.a_rate(sa)
        at = self.a_trans(torch.cat((sa, u_h), dim=-1))
        return (h * ar + self.eps_a * mask * at).squeeze(-1)


class AffineBodyNet(nn.Module):
    """Control-affine-skip 1-step body: ds = d(s) + B(s) a + g_s(s, a), r = g_r(s, a)."""

    def __init__(self, obs_dim: int = 17, act_dim: int = 6):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.affine = make_mlp(obs_dim, (256, 256), obs_dim + obs_dim * act_dim, zero_last=True)
        self.res = make_mlp(obs_dim + act_dim, (512, 512), obs_dim + 1, zero_last=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ns, a = x[..., : self.obs_dim], x[..., self.obs_dim :]
        aff = self.affine(ns)
        d = aff[..., : self.obs_dim]
        B = aff[..., self.obs_dim :].unflatten(-1, (self.obs_dim, self.act_dim))
        ds_lin = d + torch.einsum("...oa,...a->...o", B, a)
        out_res = self.res(x)
        return torch.cat((ds_lin + out_res[..., : self.obs_dim], out_res[..., self.obs_dim :]), dim=-1)


def adam_step(params, grads, m1, m2, t, lr, grad_clip=10.0):
    norm = sum(g.reshape(g.shape[0], -1).square().sum(1) for g in grads.values()).sqrt() + 1e-8
    cut = (grad_clip / norm).clamp(max=1.0)
    b1, b2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
    for k, g in grads.items():
        g = g * cut.view(-1, *([1] * (g.dim() - 1)))
        m1[k].lerp_(g, 0.1)
        m2[k].lerp_(g * g, 0.001)
        params[k].sub_(lr * (m1[k] / b1) / ((m2[k] / b2).sqrt() + 1e-8))


# ---------- Synthetic Deterministic Unit Tests (UT1-UT2) ----------

def run_unit_tests():
    """UT1: Two-basin deterministic MDP (transient + 500-turn fall + stale-policy rows).
       UT2: Exact Astra telescoping identity for time-indexed V(s, h) with V(., 0) = 0.
    """
    t0 = time.time()
    torch.manual_seed(7)
    # UT1: obs_dim=2: s0=speed transient, s1 in {0=upright, 1=trapped back}; act_dim=1.
    # Upright: s0' = 0.9*s0 + 0.1 + 0.5*a, r = 5.0 + s0 - 0.1*a^2.
    # Back (s1=1): s0' = 0.0, s1' = 1.0, r = -0.15 forever.
    # Current policy m(s) = +0.4 everywhere.
    # Closed-form V^m(s_up, h): s_eq = 1.0 + 5*0.4 = 3.0; r_eq = 5.0 + 3.0 - 0.016 = 7.984;
    #   V^m((s0, 0), h) = 7.984*h + 10*(1 - 0.9^h)*(s0 - 3.0).
    #   V^m((0, 1), h)  = -0.15*h.
    H = H_EP
    n_ep = 24
    S_l, A_l, R_l, Sn_l, Ht_l = [], [], [], [], []
    for ep in range(n_ep):
        s0, s1 = float(torch.empty(1).uniform_(-0.5, 1.5)), 0.0
        old_pol = ep < 10
        fall_ep = ep >= 18
        for t in range(H):
            h = H - t
            if fall_ep and t == 200:
                a = -0.5  # flip action (old/off-policy)
                s0n, s1n, r = 0.0, 1.0, -0.5
            elif s1 > 0.5:
                # On back: lived acts are scattered around -0.3 (current m=+0.4 is NEVER lived on back!)
                a = float(torch.empty(1).uniform_(-0.6, 0.0))
                s0n, s1n, r = 0.0, 1.0, -0.15
            else:
                base_a = -0.4 if old_pol else 0.4
                a = max(-1.0, min(1.0, base_a + 0.1 * float(torch.randn(1))))
                s0n = 0.9 * s0 + 0.1 + 0.5 * a
                s1n = 0.0
                r = 5.0 + s0 - 0.1 * a * a
            S_l.append([s0, s1])
            A_l.append([a])
            R_l.append(r)
            Sn_l.append([s0n, s1n])
            Ht_l.append(float(h))
            s0, s1 = s0n, s1n
    S = torch.tensor(S_l, device=DEV)[None]
    A = torch.tensor(A_l, device=DEV)[None]
    R = torch.tensor(R_l, device=DEV)[None]
    Sn = torch.tensor(Sn_l, device=DEV)[None]
    Ht = torch.tensor(Ht_l, device=DEV)[None, :, None]
    Hn = Ht - 1.0
    om, os_ = S.mean(1, True), S.std(1, keepdim=True).clamp(min=1e-3)
    ns_all = ((S - om) / os_).clamp(-10, 10)
    nsn_all = ((Sn - om) / os_).clamp(-10, 10)
    su_all = (S - om) / os_
    sun_all = (Sn - om) / os_
    m_cur = torch.full_like(A, 0.4)
    N = S.shape[1]

    # Exact targets at test states
    s_up_test = torch.tensor([[[3.0, 0.0]]], device=DEV)
    s_up_plus = torch.tensor([[[3.5, 0.0]]], device=DEV)
    s_bk_test = torch.tensor([[[0.0, 1.0]]], device=DEV)
    true_up_1000 = 7.984 * 1000.0
    true_fall_500 = (-0.15 - 7.984) * 500.0  # -4067.0
    true_slope_s0 = 10.0 * (1.0 - 0.9 ** 500)  # +10.0

    # Train BareV, BareVA (2-sided & 1-sided), Full (2-sided & 1-sided) on UT1
    ut_steps = 3000
    b_noA = BareVNet(2, 64).to(DEV)
    b_va = BareVANet(2, 1, 64).to(DEV)
    b_1s = BareVANet(2, 1, 64).to(DEV)
    f_net = FullCriticNet(2, 1, 64, eps_a=0.1).to(DEV)
    f_1s = FullCriticNet(2, 1, 64, eps_a=0.1).to(DEV)
    def train_ut(mod, kind):
        P = {k: v.detach().clone() for k, v in stack_module_state([mod])[0].items()}
        M1 = {k: torch.zeros_like(v) for k, v in P.items()}
        M2 = {k: torch.zeros_like(v) for k, v in P.items()}
        def loss_fn(p, ns, nsn, su, sun, a, mc, r, ht, hn):
            if kind == "bare_noA":
                vt = functional_call(mod, (p, {}), (ns, ht))
                vn = functional_call(mod, (p, {}), (nsn, hn))
                res = vt - r - vn
                reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
                return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg
            elif kind in ("bare", "bare_1side"):
                v_p = {k[len("v_net."):]: v for k, v in p.items() if k.startswith("v_net.")}
                a_p = {k[len("a_net."):]: v for k, v in p.items() if k.startswith("a_net.")}
                vt = (ht * functional_call(mod.v_net, (v_p, {}), (torch.cat((ns, ht / H), -1),))).squeeze(-1)
                vn = (hn * functional_call(mod.v_net, (v_p, {}), (torch.cat((nsn, hn / H), -1),))).squeeze(-1)
                if kind == "bare_1side":
                    vn = vn.detach()
                g_a = functional_call(mod.a_net, (a_p, {}), (torch.cat((ns, ht / H), -1),))
                da = (ht * (g_a * (a - mc)).sum(-1, keepdim=True)).squeeze(-1)
                res = vt + da - r - vn
                reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
                return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg
            else:
                vt = full_value_fn(mod, p, ns, su, ht)
                vn = full_value_fn(mod, p, nsn, sun, hn)
                if kind == "full_1side":
                    vn = vn.detach()
                da = full_adv_fn(mod, p, ns, a, ht) - full_adv_fn(mod, p, ns, mc, ht)
                res = vt + da - r - vn
                reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
                return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg
        grad_fn = vmap(torch.func.grad(loss_fn))
        lane = torch.arange(1, device=DEV)[:, None]
        for t in range(1, ut_steps + 1):
            at = torch.randint(N, (1, 512), device=DEV)
            lr = 2e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / ut_steps)) + 1e-5
            g = grad_fn(P, ns_all[lane, at], nsn_all[lane, at], su_all[lane, at], sun_all[lane, at],
                        A[lane, at], m_cur[lane, at], R[lane, at], Ht[lane, at], Hn[lane, at])
            adam_step(P, g, M1, M2, t, lr, grad_clip=10.0)
        return P

    P_noA = train_ut(b_noA, "bare_noA")
    P_va = train_ut(b_va, "bare")
    P_1s = train_ut(b_1s, "bare_1side")
    P_full = train_ut(f_net, "full")
    P_f1s = train_ut(f_1s, "full_1side")

    def eval_ut(kind, mod, P, s_raw, h_val):
        ns = ((s_raw - om) / os_).clamp(-10, 10)
        su = (s_raw - om) / os_
        ht = torch.full((1, 1, 1), float(h_val), device=DEV)
        p0 = {k: v[0] for k, v in P.items()}
        if kind == "bare_noA":
            return float(functional_call(mod, (p0, {}), (ns[0], ht[0])).item())
        elif kind in ("bare", "bare_1side"):
            v_p = {k[len("v_net."):]: v for k, v in p0.items() if k.startswith("v_net.")}
            return float((ht[0] * functional_call(mod.v_net, (v_p, {}), (torch.cat((ns[0], ht[0] / H), -1),))).item())
        else:
            return float(full_value_fn(mod, p0, ns[0], su[0], ht[0]).item())

    print(f"[UT1] True: V_up(1000)={true_up_1000:.0f}, fall(500)={true_fall_500:.0f}, dV/ds0(500)={true_slope_s0:+.2f}")
    ut_res = {}
    for kind, mod, P in (("bare_noA", b_noA, P_noA), ("bare", b_va, P_va), ("bare_1side", b_1s, P_1s), ("full", f_net, P_full), ("full_1side", f_1s, P_f1s)):
        v1000 = eval_ut(kind, mod, P, s_up_test, 1000)
        v500_up = eval_ut(kind, mod, P, s_up_test, 500)
        v500_up2 = eval_ut(kind, mod, P, s_up_plus, 500)
        v500_bk = eval_ut(kind, mod, P, s_bk_test, 500)
        v0 = eval_ut(kind, mod, P, s_up_test, 0)
        fall500 = v500_bk - v500_up
        slope = (v500_up2 - v500_up) / 0.5
        ut_res[kind] = (v1000, fall500, slope, v0)
        print(f"  {kind:10s}: V_up(1000)={v1000:7.0f} ({v1000/true_up_1000:.2f}x) | fall(500)={fall500:7.0f} ({fall500/true_fall_500:.2f}x) | dV/ds0={slope:+6.2f} | V(0)={v0:.1e}")
        assert abs(v0) < 1e-6, f"UT1 failed V(0)=0 for {kind}: {v0}"
        assert math.isfinite(v1000) and math.isfinite(fall500) and math.isfinite(slope)
    # Require one-sided bare_1side control to recover UT1 cleanly (2-sided failure on falls is recorded directly!)
    v1000_1s, fall_1s, slope_1s, _ = ut_res["bare_1side"]
    assert 0.90 <= v1000_1s / true_up_1000 <= 1.10, f"UT1 V_up(1000) off for bare_1side: {v1000_1s}"
    assert 0.90 <= fall_1s / true_fall_500 <= 1.10, f"UT1 fall(500) off for bare_1side: {fall_1s}"
    assert slope_1s > 2.0, f"UT1 slope too small for bare_1side: {slope_1s}"

    # UT2: Exact Astra telescoping identity with time-dependent V(s, h), V(., 0) = 0
    T_ut = 20
    # Deterministic body s' = 0.8*s + a, r = s - 0.1*a^2; two policies p(s)=0.2, q(s)=0.5; arbitrary V(s, h)=h*(0.7*s+0.3)
    V_ut = lambda s, h: h * (0.7 * s + 0.3)
    s0_ut = 0.5
    def roll_ut(pol_a):
        s, G = s0_ut, 0.0
        xs = []
        for t in range(T_ut):
            xs.append(s)
            r = s - 0.1 * pol_a ** 2
            s = 0.8 * s + pol_a
            G += r
        return G, xs
    Gp, xp = roll_ut(0.2)
    Gq, xq = roll_ut(0.5)
    D_fn = lambda s, t: ((s - 0.1 * 0.5 ** 2) + V_ut(0.8 * s + 0.5, T_ut - 1 - t)) - ((s - 0.1 * 0.2 ** 2) + V_ut(0.8 * s + 0.2, T_ut - 1 - t))
    m_fn = lambda s, t: (s - 0.1 * 0.2 ** 2) + V_ut(0.8 * s + 0.2, T_ut - 1 - t) - V_ut(s, T_ut - t)
    prom = sum(D_fn(xp[t], t) for t in range(T_ut))
    p_x_p = sum(D_fn(xq[t], t) - D_fn(xp[t], t) for t in range(T_ut))
    p_x_m = sum(m_fn(xq[t], t) - m_fn(xp[t], t) for t in range(T_ut))
    err_id = abs((Gq - Gp) - (prom + p_x_p + p_x_m))
    assert err_id < 1e-6, f"UT2 telescoping failed: err={err_id}"
    print(f"[UT2] Exact finite-horizon Astra identity verified (err={err_id:.2e}) in {time.time() - t0:.1f}s")


# ---------- Functional helpers for vmap ----------

def full_value_fn(mod: FullCriticNet, p: dict, ns: torch.Tensor, su: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    u_h = h / float(H_EP)
    zeros = torch.zeros_like(u_h)
    rho_p = {k[len("rho."):]: v for k, v in p.items() if k.startswith("rho.")}
    gres_p = {k[len("g_res."):]: v for k, v in p.items() if k.startswith("g_res.")}
    c_h = F.softplus(p["raw_c"])
    rate = functional_call(mod.rho, (rho_p, {}), (ns,))
    lin = (1.0 - torch.exp(-c_h * h)) * (su * p["u"]).sum(dim=-1, keepdim=True)
    trans = (functional_call(mod.g_res, (gres_p, {}), (torch.cat((ns, u_h), dim=-1),))
             - functional_call(mod.g_res, (gres_p, {}), (torch.cat((ns, zeros), dim=-1),)))
    return (h * rate + lin + trans).squeeze(-1)


def full_adv_fn(mod: FullCriticNet, p: dict, ns: torch.Tensor, a: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    u_h = h / float(H_EP)
    mask = h.clamp(max=1.0)
    ar_p = {k[len("a_rate."):]: v for k, v in p.items() if k.startswith("a_rate.")}
    at_p = {k[len("a_trans."):]: v for k, v in p.items() if k.startswith("a_trans.")}
    sa = torch.cat((ns, a), dim=-1)
    ar = functional_call(mod.a_rate, (ar_p, {}), (sa,))
    at = functional_call(mod.a_trans, (at_p, {}), (torch.cat((sa, u_h), dim=-1),))
    return (h * ar + mod.eps_a * mask * at).squeeze(-1)


def bare_va_value_fn(mod: BareVANet, p: dict, ns: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    v_p = {k[len("v_net."):]: v for k, v in p.items() if k.startswith("v_net.")}
    return (h * functional_call(mod.v_net, (v_p, {}), (torch.cat((ns, h / float(H_EP)), dim=-1),))).squeeze(-1)


def bare_va_da_fn(mod: BareVANet, p: dict, ns: torch.Tensor, h: torch.Tensor, da: torch.Tensor) -> torch.Tensor:
    a_p = {k[len("a_net."):]: v for k, v in p.items() if k.startswith("a_net.")}
    g_a = functional_call(mod.a_net, (a_p, {}), (torch.cat((ns, h / float(H_EP)), dim=-1),))
    return (h * (g_a * da).sum(dim=-1, keepdim=True)).squeeze(-1)


@torch.no_grad()
def main():
    t_start = time.time()
    configure_runtime()
    age_str = sys.argv[1]
    assert age_str in ("39", "49"), f"Expected arg 39 or 49, got {age_str}"
    if "--run-ut" in sys.argv[2:]:
        run_unit_tests()

    # Load all qualifying lives (exact filter of does_settling_keep_promises.py -> 23 old + 16 natural = 39)
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39)]
        if any(k in bn for k in SKIP) or not all(map(os.path.exists, cks)):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        er = np.asarray(D["ep_returns"], float)
        C = [torch.load(c, map_location=DEV, weights_only=False) for c in cks]
        if len(er) < 95 or er[45:50].mean() < 2000 or C[0]["args"]["act_width"] != 128:
            continue
        nets = []
        for c in C:
            a = ActorNet(17, 6, 128).to(DEV)
            a.load_state_dict(c["actor"])
            nets.append(a.net)
        qs = []
        for c in C:
            q = WorthNet(17, 6, c["args"]["q_width"]).to(DEV)
            q.load_state_dict(c["worth"])
            qs.append(q.requires_grad_(False))
        n = [int(c["step"]) for c in C]
        lives.append(dict(
            name=short_life_name(bn),
            is_nat=("natural" in bn),
            nets=nets,
            om=[c["obs_mean"].float() for c in C],
            os=[c["obs_std"].float() for c in C],
            q=qs,
            n=n,
            g=C[0]["args"].get("gamma") or 1.0,
            er=er,
            rows=[D[k].float() for k in ("S", "A", "R", "Sn")],
        ))
    J = len(lives)
    idx_nat = np.array([L["is_nat"] for L in lives], bool)
    idx_old = ~idx_nat
    print(f"Loaded J={J} lives ({idx_old.sum()} old + {idx_nat.sum()} natural) for ep {age_str}")

    one = lives[0]["nets"][0]
    P_act = [stack_module_state([L["nets"][k] for L in lives])[0] for k in (0, 1)]
    call_act = vmap(lambda p, x: functional_call(one, (p, {}), (x,)))
    om = [torch.stack([L["om"][k] for L in lives])[:, None] for k in (0, 1)]
    os_ = [torch.stack([L["os"][k] for L in lives])[:, None] for k in (0, 1)]
    norm = lambda s, k: ((s - om[k]) / os_[k]).clamp(-10, 10)
    norm_unclipped = lambda s, k: (s - om[k]) / os_[k]
    rule = lambda s, k: call_act(P_act[k], norm(s, k)).clamp(-1, 1)

    i = {"39": 1, "49": 0}[age_str]
    ep_num = int(age_str)
    oneq = lives[0]["q"][i].net
    Q0 = {k: v.detach() for k, v in stack_module_state([L["q"][i].net for L in lives])[0].items()}
    worth_saved = vmap(lambda p, x: functional_call(oneq, (p, {}), (x,)))
    disc = torch.tensor([L["g"] for L in lives], device=DEV)[:, None]

    N = lives[0]["n"][i]
    assert all(L["n"][i] == N for L in lives)
    tS, tA, tR, tN = (torch.stack([L["rows"][k][: N + 2000] for L in lives]).to(DEV) for k in range(4))
    tR = tR.reshape(J, -1)
    assert tR.shape == (J, N + 2000), f"Unexpected tR shape {tR.shape}"
    tNS = norm(tS, i)
    tNSn = norm(tN, i)
    tSU = norm_unclipped(tS, i)
    tSUn = norm_unclipped(tN, i)
    x_all = torch.cat((tNS, tA), 2)
    y_all = torch.cat((tN - tS, tR.view(J, -1, 1)), 2)
    y0, y1 = y_all[:, :N].mean(1, True), y_all[:, :N].std(1, keepdim=True)
    y_all = (y_all - y0) / y1
    lane = torch.arange(J, device=DEV)[:, None]

    # Exact standing policy action m(s_t) on all causal rows 0..N-1 (chunked to keep VRAM flat)
    m_rows = torch.cat([rule(tS[:, k : k + 5000], i) for k in range(0, N, 5000)], dim=1)
    h_idx = torch.arange(N, device=DEV) % H_EP
    Ht_all = (H_EP - h_idx).float()[None, :, None].expand(J, N, 1)
    Hn_all = Ht_all - 1.0

    # --- 1. Fit Plain Body AND Control-Affine Body SEQUENTIALLY (keeps peak VRAM < 2.5 GB) ---
    t_b0 = time.time()
    torch.manual_seed(1)
    with torch.enable_grad():
        plain_nets = [make_mlp(23, (512, 512), 18, zero_last=True).to(DEV) for _ in range(J)]
        aff_nets = [AffineBodyNet(17, 6).to(DEV) for _ in range(J)]
    F_plain = {k: v.detach().clone() for k, v in stack_module_state(plain_nets)[0].items()}
    F_aff = {k: v.detach().clone() for k, v in stack_module_state(aff_nets)[0].items()}
    tpl_plain, tpl_aff = plain_nets[0], aff_nets[0]
    del plain_nets, aff_nets
    torch.cuda.empty_cache()

    says_plain = lambda p, x: functional_call(tpl_plain, (p, {}), (x,))
    says_aff = lambda p, x: functional_call(tpl_aff, (p, {}), (x,))
    grad_plain = vmap(torch.func.grad(lambda p, x, y: (says_plain(p, x) - y).square().mean()))
    def loss_aff(p, x, y):
        mse = (says_aff(p, x) - y).square().mean()
        reg = sum(v.square().sum() for k, v in p.items() if k.startswith("res.") and k.endswith(".weight") and v.ndim >= 2)
        return mse + 1e-5 * reg
    grad_aff = vmap(torch.func.grad(loss_aff))

    for F_dict, g_fn in ((F_plain, grad_plain), (F_aff, grad_aff)):
        M1 = {k: torch.zeros_like(v) for k, v in F_dict.items()}
        M2 = {k: torch.zeros_like(v) for k, v in F_dict.items()}
        gen_b = torch.Generator(device=DEV).manual_seed(11)
        for t in range(1, BODY_STEPS + 1):
            at = torch.randint(N, (J, BATCH), generator=gen_b, device=DEV)
            lr = 1e-3 * (1.0 - (t - 1) / BODY_STEPS)
            gb = g_fn(F_dict, x_all[lane, at], y_all[lane, at])
            b1, b2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
            for k, x in gb.items():
                M1[k].lerp_(x, 0.1); M2[k].lerp_(x * x, 0.001)
                F_dict[k] -= lr * (M1[k] / b1) / ((M2[k] / b2).sqrt() + 1e-8)
        del M1, M2
        torch.cuda.empty_cache()

    body_plain = lambda x: vmap(says_plain)(F_plain, x) * y1 + y0
    body_aff = lambda x: vmap(says_aff)(F_aff, x) * y1 + y0
    for bname, bfn in (("plain", says_plain), ("affine", says_aff)):
        Fp = F_plain if bname == "plain" else F_aff
        miss = (vmap(bfn)(Fp, x_all[:, N:]) - y_all[:, N:]).square().mean(1)
        fit = 1.0 - miss / y_all[:, N:].var(1)
        print(f"body[{bname:6s}] next-2000 R^2: ds {fit[:, :17].mean():.4f} (worst {fit[:, :17].mean(0).min():.4f}), pay {fit[:, 17].mean():.4f}")
    del grad_plain, grad_aff
    torch.cuda.empty_cache()
    print(f"  bodies trained in {time.time() - t_b0:.1f}s")

    # --- 2. Fit Critic Arms SEQUENTIALLY (low peak VRAM, identical independent fits on 0..N-1) ---
    t_c0 = time.time()
    torch.manual_seed(2)
    with torch.enable_grad():
        noA_list = [BareVNet(17, 256).to(DEV) for _ in range(J)]
        va_list = [BareVANet(17, 6, 256).to(DEV) for _ in range(J)]
        full_list = [FullCriticNet(17, 6, 256, eps_a=0.1).to(DEV) for _ in range(J)]
    P_noA = {k: v.detach().clone() for k, v in stack_module_state(noA_list)[0].items()}
    P_va = {k: v.detach().clone() for k, v in stack_module_state(va_list)[0].items()}
    P_1s = {k: v.detach().clone() for k, v in P_va.items()}
    P_full = {k: v.detach().clone() for k, v in stack_module_state(full_list)[0].items()}
    P_f1s = {k: v.detach().clone() for k, v in P_full.items()}
    tpl_noA, tpl_va, tpl_full = noA_list[0], va_list[0], full_list[0]
    del noA_list, va_list, full_list
    torch.cuda.empty_cache()

    def loss_noA(p, ns, nsn, r, ht, hn):
        vt = functional_call(tpl_noA, (p, {}), (ns, ht))
        vn = functional_call(tpl_noA, (p, {}), (nsn, hn))
        res = vt - r - vn
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg

    def loss_va(p, ns, nsn, a, mc, r, ht, hn):
        vt = bare_va_value_fn(tpl_va, p, ns, ht)
        vn = bare_va_value_fn(tpl_va, p, nsn, hn)
        da = bare_va_da_fn(tpl_va, p, ns, ht, a - mc)
        res = vt + da - r - vn
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg

    def loss_1s(p, ns, nsn, a, mc, r, ht, hn):
        vt = bare_va_value_fn(tpl_va, p, ns, ht)
        vn = bare_va_value_fn(tpl_va, p, nsn, hn).detach()
        da = bare_va_da_fn(tpl_va, p, ns, ht, a - mc)
        res = vt + da - r - vn
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg

    def loss_full(p, ns, nsn, su, sun, a, mc, z_ant, r, ht, hn):
        vt = full_value_fn(tpl_full, p, ns, su, ht)
        vn = full_value_fn(tpl_full, p, nsn, sun, hn)
        a_m = 0.5 * (full_adv_fn(tpl_full, p, ns, (mc + z_ant).clamp(-1, 1), ht)
                     + full_adv_fn(tpl_full, p, ns, (mc - z_ant).clamp(-1, 1), ht))
        da = full_adv_fn(tpl_full, p, ns, a, ht) - a_m
        res = vt + da - r - vn
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg

    def loss_f1s(p, ns, nsn, su, sun, a, mc, z_ant, r, ht, hn):
        vt = full_value_fn(tpl_full, p, ns, su, ht)
        vn = full_value_fn(tpl_full, p, nsn, sun, hn).detach()
        a_m = 0.5 * (full_adv_fn(tpl_full, p, ns, (mc + z_ant).clamp(-1, 1), ht)
                     + full_adv_fn(tpl_full, p, ns, (mc - z_ant).clamp(-1, 1), ht))
        da = full_adv_fn(tpl_full, p, ns, a, ht) - a_m
        res = vt + da - r - vn
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg

    def fit_one_critic(name, P_dict, kind):
        tc = time.time()
        g_fn = vmap(torch.func.grad(
            {"noA": loss_noA, "va": loss_va, "1s": loss_1s, "full": loss_full, "f1s": loss_f1s}[kind]
        ))
        M1 = {k: torch.zeros_like(v) for k, v in P_dict.items()}
        M2 = {k: torch.zeros_like(v) for k, v in P_dict.items()}
        gen = torch.Generator(device=DEV).manual_seed(17)
        for t in range(1, CRITIC_STEPS + 1):
            at = torch.randint(N, (J, CRITIC_BATCH), generator=gen, device=DEV)
            nsb, nsnb = tNS[lane, at], tNSn[lane, at]
            rb, htb, hnb = tR[lane, at], Ht_all[lane, at], Hn_all[lane, at]
            lr = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / CRITIC_STEPS)) + 1e-5
            if kind == "noA":
                g = g_fn(P_dict, nsb, nsnb, rb, htb, hnb)
            elif kind in ("va", "1s"):
                g = g_fn(P_dict, nsb, nsnb, tA[lane, at], m_rows[lane, at], rb, htb, hnb)
            else:
                zb = SIG * torch.randn((J, CRITIC_BATCH, 6), generator=gen, device=DEV)
                g = g_fn(P_dict, nsb, nsnb, tSU[lane, at], tSUn[lane, at], tA[lane, at], m_rows[lane, at], zb, rb, htb, hnb)
            adam_step(P_dict, g, M1, M2, t, lr, grad_clip=10.0)
        del M1, M2, g_fn
        torch.cuda.empty_cache()
        print(f"    fit[{name:10s}] {CRITIC_STEPS} steps (B={CRITIC_BATCH}) in {time.time() - tc:.1f}s")

    fit_one_critic("bare_noA", P_noA, "noA")
    fit_one_critic("bare", P_va, "va")
    fit_one_critic("bare_1side", P_1s, "1s")
    fit_one_critic("full", P_full, "full")
    fit_one_critic("full_1side", P_f1s, "f1s")
    print(f"  all 5 critics trained in {time.time() - t_c0:.1f}s")

    # Vectorized V evaluators (x: (J, M, 17), h: (J, M, 1) -> (J, M))
    v_noA_eval = vmap(lambda p, ns, h: functional_call(tpl_noA, (p, {}), (ns, h)))
    v_va_eval = vmap(lambda p, ns, h: bare_va_value_fn(tpl_va, p, ns, h))
    v_full_eval = vmap(lambda p, ns, su, h: full_value_fn(tpl_full, p, ns, su, h))

    # --- 3. Causal Offline Diagnostics: V(s0, 1000) calibration, Fall pricing (h=500), Held-out 2-ep residual & B/ret ---
    print("\n--- Offline diagnostics (strictly causal on 0..N-1; held-out on N..N+2000) ---")
    s0_last5 = tS[:, N - 5000 : N : H_EP]  # (J, 5, 17)
    ret_last5 = np.array([L["er"][ep_num - 4 : ep_num + 1].mean() for L in lives])
    h1000 = torch.full((J, 5, 1), float(H_EP), device=DEV)
    h500 = torch.full((J, 1, 1), 500.0, device=DEV)
    # Held-out next 2 episodes (N..N+2000)
    S_ho, R_ho, Sn_ho = tS[:, N : N + 2000], tR[:, N : N + 2000], tN[:, N : N + 2000]
    ho_ret = R_ho.view(J, 2, H_EP).sum(2).mean(1).cpu().numpy()
    h_ho = (H_EP - (torch.arange(2000, device=DEV) % H_EP)).float()[None, :, None].expand(J, 2000, 1)
    hn_ho = h_ho - 1.0

    # Fall spells on causal tape 0..N-1: |pitch| > 1.5 (s[..., 1] is rooty/pitch in HalfCheetah-v4)
    # HalfCheetah-v4 obs[1] is rooty (pitch angle in rad)
    pitch = tS[:, :N, 1].abs()
    has_fall = (pitch > 1.5).sum(1) >= 200  # lives with >=200 turns down

    def eval_V_arm(arm_name, x, h_t):
        if arm_name == "saved":
            m1, n1 = rule(x, i), norm(x, i)
            return disc * worth_saved(Q0, torch.cat((n1, m1), -1))[..., 0]
        elif arm_name == "bare_noA":
            return v_noA_eval(P_noA, norm(x, i), h_t)
        elif arm_name == "bare":
            return v_va_eval(P_va, norm(x, i), h_t)
        elif arm_name == "bare_1side":
            return v_va_eval(P_1s, norm(x, i), h_t)
        elif arm_name == "full":
            return v_full_eval(P_full, norm(x, i), norm_unclipped(x, i), h_t)
        elif arm_name == "full_1side":
            return v_full_eval(P_f1s, norm(x, i), norm_unclipped(x, i), h_t)

    for arm_name in ("saved", "bare_noA", "bare", "bare_1side", "full", "full_1side"):
        v0 = eval_V_arm(arm_name, s0_last5, h1000).mean(1).cpu().numpy()
        vt_ho = eval_V_arm(arm_name, S_ho, h_ho)
        vn_ho = eval_V_arm(arm_name, Sn_ho, hn_ho)
        if arm_name == "saved":
            res_ho = (R_ho + vn_ho - vt_ho).view(J, 2, H_EP)
            res_ho = res_ho - res_ho.mean(2, keepdim=True)  # remove rho constant for average-reward saved
        else:
            res_ho = (R_ho + vn_ho - vt_ho).view(J, 2, H_EP)
        e_rms = res_ho.square().mean((1, 2)).sqrt().cpu().numpy()
        b_over_ret = (res_ho.abs().sum(2).mean(1).cpu().numpy()) / np.maximum(np.abs(ho_ret), 100.0)
        # Fall pricing at h=500 across lives with falls
        fall_gaps = []
        for j in range(J):
            if has_fall[j]:
                idx_d = (pitch[j] > 1.5).nonzero(as_tuple=False).squeeze(-1)[:256]
                idx_u = (pitch[j] < 0.5).nonzero(as_tuple=False).squeeze(-1)[-256:]
                xd = tS[j : j + 1, idx_d]
                xu = tS[j : j + 1, idx_u]
                hd = torch.full((1, xd.shape[1], 1), 500.0, device=DEV)
                hu = torch.full((1, xu.shape[1], 1), 500.0, device=DEV)
                nd = ((xd - om[i][j : j + 1]) / os_[i][j : j + 1]).clamp(-10, 10)
                nu = ((xu - om[i][j : j + 1]) / os_[i][j : j + 1]).clamp(-10, 10)
                if arm_name == "saved":
                    vd = disc[j] * worth_saved({k: v[j : j + 1] for k, v in Q0.items()},
                                               torch.cat((nd, call_act({k: v[j : j + 1] for k, v in P_act[i].items()}, nd).clamp(-1, 1)), -1))[..., 0]
                    vu = disc[j] * worth_saved({k: v[j : j + 1] for k, v in Q0.items()},
                                               torch.cat((nu, call_act({k: v[j : j + 1] for k, v in P_act[i].items()}, nu).clamp(-1, 1)), -1))[..., 0]
                elif arm_name == "bare_noA":
                    vd = v_noA_eval({k: v[j : j + 1] for k, v in P_noA.items()}, nd, hd)
                    vu = v_noA_eval({k: v[j : j + 1] for k, v in P_noA.items()}, nu, hu)
                elif arm_name == "bare":
                    vd = v_va_eval({k: v[j : j + 1] for k, v in P_va.items()}, nd, hd)
                    vu = v_va_eval({k: v[j : j + 1] for k, v in P_va.items()}, nu, hu)
                elif arm_name == "bare_1side":
                    vd = v_va_eval({k: v[j : j + 1] for k, v in P_1s.items()}, nd, hd)
                    vu = v_va_eval({k: v[j : j + 1] for k, v in P_1s.items()}, nu, hu)
                elif arm_name == "full":
                    vd = v_full_eval({k: v[j : j + 1] for k, v in P_full.items()}, nd, (xd - om[i][j : j + 1]) / os_[i][j : j + 1], hd)
                    vu = v_full_eval({k: v[j : j + 1] for k, v in P_full.items()}, nu, (xu - om[i][j : j + 1]) / os_[i][j : j + 1], hu)
                else:
                    vd = v_full_eval({k: v[j : j + 1] for k, v in P_f1s.items()}, nd, (xd - om[i][j : j + 1]) / os_[i][j : j + 1], hd)
                    vu = v_full_eval({k: v[j : j + 1] for k, v in P_f1s.items()}, nu, (xu - om[i][j : j + 1]) / os_[i][j : j + 1], hu)
                fall_gaps.append(float((vd.mean() - vu.mean()).item()))
        fg = np.array(fall_gaps) if fall_gaps else np.array([np.nan])
        ratio_str = f"V0/ret={np.median(v0 / ret_last5):.2f} (mean {np.mean(v0 / ret_last5):.2f})" if arm_name != "saved" else f"V0={np.median(v0):+.1f}"
        print(f"  {arm_name:10s}: {ratio_str:28s} | fall@h500 med={np.median(fg):+7.0f} ({len(fall_gaps)} lives) | ho_e_rms med={np.median(e_rms):5.2f} | ho_B/ret med={np.median(b_over_ret):.2f}")

    # Extra check for full: sd(rho(s_up)) on calm upright states vs |rho_up - rho_down|
    rho_eval = vmap(lambda p, ns: functional_call(tpl_full.rho, ({k[len("rho."):]: v for k, v in p.items() if k.startswith("rho.")}, {}), (ns,))[..., 0])
    s_last5 = tS[:, N - 5000 : N]
    rho_last5 = rho_eval(P_full, norm(s_last5, i))
    up_mask = s_last5[:, :, 1].abs() < 0.5
    rho_sd_up = [float(rho_last5[j, up_mask[j]].std().item()) for j in range(J) if up_mask[j].sum() > 100]
    c_h_vals = F.softplus(P_full["raw_c"]).cpu().numpy()
    print(f"  full diag: med sd(rho_up)={np.median(rho_sd_up):.3f} | med c_h={np.median(c_h_vals):.4f} (1/c_h={1.0/np.median(c_h_vals):.1f} turns)")

    # --- 4. Exact `where_a_promise_goes` / `does_settling_keep_promises` Simulator Gate ---
    # Critics: 0=saved, 1=bare, 2=bare_1side, 3=full, 4=full_1side (.1 only), 5=bare_noA (.1 only)
    CRITICS = ("saved", "bare", "bare_1side", "full", "full_1side", "bare_noA")
    NC = len(CRITICS)

    def high(c, x, e1, h_next_scalar):
        if c == 0:
            m1, n1 = rule(x, i), norm(x, i)
            return disc * sum(worth_saved(Q0, torch.cat((n1, (m1 + z).clamp(-1, 1)), 2))[..., 0] for z in (e1, -e1)) / 2
        if h_next_scalar <= 0.0:
            return torch.zeros(x.shape[:2], device=DEV)
        ht = torch.full((*x.shape[:2], 1), h_next_scalar, device=DEV)
        if c == 1:
            return v_va_eval(P_va, norm(x, i), ht)
        elif c == 2:
            return v_va_eval(P_1s, norm(x, i), ht)
        elif c == 3:
            return v_full_eval(P_full, norm(x, i), norm_unclipped(x, i), ht)
        elif c == 4:
            return v_full_eval(P_f1s, norm(x, i), norm_unclipped(x, i), ht)
        else:
            return v_noA_eval(P_noA, norm(x, i), ht)

    def told(c, x, u, e1, h_next_scalar):
        bfn = body_aff if c in (3, 4) else body_plain
        y = bfn(torch.cat((norm(x, i), u.clamp(-1, 1)), 2))
        return y[..., 17] + high(c, x + y[..., :17], e1, h_next_scalar)

    def slope_one(c, x, m, e, h_next_tensor):
        g = 0
        for z in (e, -e):
            with torch.enable_grad():
                u = (m + z).requires_grad_()
                bfn = body_aff if c in (3, 4) else body_plain
                y = bfn(torch.cat((norm(x, i), u.clamp(-1, 1)), 2))
                x1 = x + y[..., :17]
                if c == 0:
                    m1, n1, e1 = rule(x1, i), norm(x1, i), e.roll(1, 1)
                    v = disc * sum(worth_saved(Q0, torch.cat((n1, (m1 + z1).clamp(-1, 1)), 2))[..., 0] for z1 in (e1, -e1)) / 2
                elif c == 1:
                    v = v_va_eval(P_va, norm(x1, i), h_next_tensor)
                elif c == 2:
                    v = v_va_eval(P_1s, norm(x1, i), h_next_tensor)
                elif c == 3:
                    v = v_full_eval(P_full, norm(x1, i), norm_unclipped(x1, i), h_next_tensor)
                elif c == 4:
                    v = v_full_eval(P_f1s, norm(x1, i), norm_unclipped(x1, i), h_next_tensor)
                else:
                    v = v_noA_eval(P_noA, norm(x1, i), h_next_tensor)
                g = g + torch.autograd.grad((y[..., 17] + v).sum(), u)[0] / 2
        return g

    # Normalize each critic's slope to rms 1 on the life's last 5,000 places (with exact per-row h_next!)
    S_cal = tS[:, N - 5000 : N]
    m_cal = rule(S_cal, i)
    h_cal = (H_EP - 1 - (torch.arange(5000, device=DEV) % H_EP)).float()[None, :, None].expand(J, 5000, 1)
    torch.manual_seed(101)
    e_cal = SIG * torch.randn_like(m_cal)
    g_cal = torch.stack([slope_one(c, S_cal, m_cal, e_cal, h_cal) for c in range(NC)])
    unit = 1.0 / g_cal.square().mean((2, 3), True).sqrt().clamp(min=1e-8)  # (NC, J, 1, 1)

    # Moves: k=0 standing; 1..3 saved; 4..6 bare; 7..9 bare_1side; 10..12 full; 13 full_1side(.1); 14 bare_noA(.1)
    moves = [(c, size) for c in (0, 1, 2, 3) for size in SIZES] + [(4, 0.1), (5, 0.1)]
    K = 1 + len(moves)  # 15
    lane_p1 = [2, 5, 8, 11, 13, 14]
    lane_p1_set = {km: ms for ms, km in enumerate(lane_p1)}

    # Use ONE compact (J * EPS = 936)-env pool looped over k = 0..K-1 (15x less RAM, zero swapping, bit-exact!)
    t_sim0 = time.time()
    env = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=4)
    seeds_je = [5000 + e for _ in range(J) for e in range(EPS)]
    Z = torch.randn(H_EP, 3, 1, EPS, 6, generator=torch.Generator(device=DEV).manual_seed(9), device=DEV) * SIG
    G = np.zeros((J, K), dtype=np.float64)
    at_p = torch.zeros(J, K, device=DEV)
    at_q = torch.zeros(J, K, device=DEV)
    ends = np.zeros((NC, J, K), dtype=np.float64)
    # Full NC x NC same-move cross-evaluation matrix at rms 0.1: [c_eval, move_src, J]
    mat_p = torch.zeros(NC, NC, J, device=DEV)
    mat_q = torch.zeros(NC, NC, J, device=DEV)

    # Pass 0: standing rule (k = 0) — record X0 (H_EP, J, EPS, 17) to compute at_p & mat_p cleanly!
    X0 = torch.empty(H_EP, J, EPS, 17, device=DEV)
    M0 = torch.empty(H_EP, J, EPS, 6, device=DEV)
    o = env.reset(seed=seeds_je)[0]
    g_acc = np.zeros(J * EPS, dtype=np.float64)
    for t in range(H_EP):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
        m = rule(x, i)
        X0[t], M0[t] = x, m
        z0 = Z[t, 0].expand(J, EPS, 6)
        a = (m + z0).clamp(-1, 1)
        o, pay, _, _, info = env.step(a.flatten(0, 1).cpu().numpy())
        g_acc += pay
    G[:, 0] = g_acc.reshape(J, EPS).mean(1)
    last0 = torch.from_numpy(np.asarray(np.stack(info["final_observation"]) if "final_observation" in info else o, np.float32)).to(DEV).view(J, EPS, 17)
    e1_end = Z[-1, 2].expand(J, EPS, 6)
    for ce in range(NC):
        ends[ce, :, 0] = high(ce, last0, e1_end, 0.0).mean(1).cpu().numpy()

    # Compute at_p for all moves and mat_p for all (ce, ms) on the saved standing trajectory X0 (batched in chunks of 20 turns)
    # Process one turn at a time on (J, EPS) = 936 rows (~1.5s total on GPU!)
    for t in range(H_EP):
        h_next = float(H_EP - 1 - t)
        x0, m0 = X0[t], M0[t]
        z0 = Z[t, 0].expand(J, EPS, 6)
        e0 = Z[t, 1].expand(J, EPS, 6)
        e1_0 = Z[t, 2].expand(J, EPS, 6)
        h_t = torch.full((J, EPS, 1), h_next, device=DEV)
        g_at0 = [slope_one(c, x0, m0, e0, h_t) * unit[c] for c in range(NC)]
        base_t = [told(ce, x0, m0 + z0, e1_0, h_next) for ce in range(NC)]
        for k, (c, size) in enumerate(moves, 1):
            to0 = (m0 + size * g_at0[c]).clamp(-1, 1)
            at_p[:, k] += (told(c, x0, to0 + z0, e1_0, h_next) - base_t[c]).mean(1)
        for ms in range(NC):
            to0_ms = (m0 + 0.1 * g_at0[ms]).clamp(-1, 1)
            for ce in range(NC):
                mat_p[ce, ms] += (told(ce, x0, to0_ms + z0, e1_0, h_next) - base_t[ce]).mean(1)
    del X0, M0
    torch.cuda.empty_cache()

    # Passes k = 1..K-1: roll out each move lane on the same 936-env pool!
    for k, (c, size) in enumerate(moves, 1):
        ms_idx = lane_p1_set.get(k, None)
        o = env.reset(seed=seeds_je)[0]
        g_acc = np.zeros(J * EPS, dtype=np.float64)
        for t in range(H_EP):
            h_next = float(H_EP - 1 - t)
            x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
            m = rule(x, i)
            z0 = Z[t, 0].expand(J, EPS, 6)
            e0 = Z[t, 1].expand(J, EPS, 6)
            e1_0 = Z[t, 2].expand(J, EPS, 6)
            h_t = torch.full((J, EPS, 1), h_next, device=DEV)
            gc = slope_one(c, x, m, e0, h_t) * unit[c]
            to = (m + size * gc).clamp(-1, 1)
            dq = (told(c, x, to + z0, e1_0, h_next) - told(c, x, m + z0, e1_0, h_next)).mean(1)
            at_q[:, k] += dq
            if ms_idx is not None:
                mat_q[c, ms_idx] += dq
                for ce in range(NC):
                    if ce != c:
                        mat_q[ce, ms_idx] += (told(ce, x, to + z0, e1_0, h_next)
                                              - told(ce, x, m + z0, e1_0, h_next)).mean(1)
            a = (to + z0).clamp(-1, 1)
            o, pay, _, _, info = env.step(a.flatten(0, 1).cpu().numpy())
            g_acc += pay
        G[:, k] = g_acc.reshape(J, EPS).mean(1)
        lastk = torch.from_numpy(np.asarray(np.stack(info["final_observation"]) if "final_observation" in info else o, np.float32)).to(DEV).view(J, EPS, 17)
        for ce in range(NC):
            ends[ce, :, k] = high(ce, lastk, e1_end, 0.0).mean(1).cpu().numpy()
    env.close()
    at_p, at_q = at_p.cpu().numpy(), at_q.cpu().numpy()
    mat_p, mat_q = mat_p.cpu().numpy(), mat_q.cpu().numpy()
    print(f"  simulator ({K} passes x {J * EPS} envs x 1000 steps) finished in {time.time() - t_sim0:.1f}s (total {time.time() - t_start:.1f}s)\n")

    def report_cohort(title, mask):
        n_c = int(mask.sum())
        say = lambda x: f"{x[mask].mean():+6.0f} ± {x[mask].std(ddof=1) / n_c ** 0.5:3.0f} ({np.median(x[mask]):+5.0f})"
        print(f"=== {title} (n={n_c}, rule of ep {age_str}, standing pay {G[mask, 0].mean():.0f}) ===")
        miss_by_arm, gain_by_arm, prom_by_arm = {}, {}, {}
        for k, (c, size) in enumerate(moves, 1):
            gain = G[:, k] - G[:, 0]
            dh = ends[c][:, k] - ends[c][:, 0]
            prom = at_p[:, k]
            pxp = at_q[:, k] - at_p[:, k]
            pxm = gain + dh - at_q[:, k]
            if abs(size - 0.1) < 1e-6:
                miss_by_arm[c] = pxm
                gain_by_arm[c] = gain
                prom_by_arm[c] = prom
            print(f"  {CRITICS[c]:10s} {size:.2f}: gain {say(gain)} | promise {say(prom)} | places x prom {say(pxp)} | places x old miss {say(pxm)} | dh {say(dh)}")
        m0, g0, p0 = miss_by_arm[0][mask], gain_by_arm[0][mask], prom_by_arm[0][mask]
        print(f"  -- Paired kill gate at rms 0.1 (own move) vs saved (mean |miss_saved|={np.abs(m0).mean():.0f}, mean miss_saved={m0.mean():+.0f}) --")
        for c in range(1, NC):
            mc, gc, pc = miss_by_arm[c][mask], gain_by_arm[c][mask], prom_by_arm[c][mask]
            ratio_mean = np.abs(mc.mean()) / max(np.abs(m0.mean()), 1.0)
            ratio_abs = np.abs(mc).mean() / max(np.abs(m0).mean(), 1.0)
            halved = int((np.abs(mc) < 0.5 * np.abs(m0)).sum())
            diff_abs = np.abs(mc) - np.abs(m0)
            diff_g = gc - g0
            prom_ratio = pc.mean() / max(p0.mean(), 1.0)
            print(f"  {CRITICS[c]:10s} vs saved: |mean_miss| ratio={ratio_mean:.2f} | mean(|miss|) ratio={ratio_abs:.2f} (d|miss| {diff_abs.mean():+6.0f} ± {diff_abs.std(ddof=1)/n_c**0.5:3.0f}, halved {halved}/{n_c}) | dGain {diff_g.mean():+6.0f} ± {diff_g.std(ddof=1)/n_c**0.5:3.0f} (up {(diff_g>0).sum()}/{n_c}) | prom_ratio={prom_ratio:.2f}")
        print(f"  -- Same-move cross-evaluation matrix at rms 0.1: places x old miss (promise) [rows=critic, cols=issued move] --")
        hdr = "  " + f"{'critic/move':12s}" + "".join(f"{CRITICS[ms]:>18s}" for ms in range(NC))
        print(hdr)
        for ce in range(NC):
            row_s = f"  {CRITICS[ce]:12s}"
            for ms in range(NC):
                km = lane_p1[ms]
                g_ms = G[:, km] - G[:, 0]
                dh_ce = ends[ce][:, km] - ends[ce][:, 0]
                miss_ce = g_ms + dh_ce - mat_q[ce, ms]
                prom_ce = mat_p[ce, ms]
                row_s += f"  {miss_ce[mask].mean():+6.0f} ({prom_ce[mask].mean():+5.0f})  "
            print(row_s)
        # Paired ratio on saved's EXACT .1 move (ms=0)
        g_sav = G[:, lane_p1[0]] - G[:, 0]
        m_sav_ref = (g_sav + (ends[0][:, lane_p1[0]] - ends[0][:, 0]) - mat_q[0, 0])[mask]
        print(f"  -- Paired on SAVED .1 move (fixed common move, mean |miss_saved|={np.abs(m_sav_ref).mean():.0f}, mean={m_sav_ref.mean():+.0f}) --")
        for ce in range(1, NC):
            m_ce = (g_sav - mat_q[ce, 0])[mask]
            p_ce = mat_p[ce, 0][mask]
            d_abs = np.abs(m_ce) - np.abs(m_sav_ref)
            halved = int((np.abs(m_ce) < 0.5 * np.abs(m_sav_ref)).sum())
            print(f"  {CRITICS[ce]:10s}: miss={m_ce.mean():+6.0f} (|mean| ratio={np.abs(m_ce.mean())/max(np.abs(m_sav_ref.mean()),1):.2f}, mean(|m|) ratio={np.abs(m_ce).mean()/max(np.abs(m_sav_ref).mean(),1):.2f}, d|m|={d_abs.mean():+6.0f} ± {d_abs.std(ddof=1)/n_c**0.5:3.0f}, halved {halved}/{n_c}) | prom={p_ce.mean():+5.0f}")
        print()

    report_cohort("OLD 23 LIVES (exact does_settling_keep_promises cohort)", idx_old)
    report_cohort("NATURAL 16 LIVES", idx_nat)
    report_cohort("ALL 39 LIVES", np.ones(J, bool))


if __name__ == "__main__":
    main()
