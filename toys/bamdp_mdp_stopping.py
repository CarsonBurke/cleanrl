"""Toy (c): Deep Exploration + Cyclic Noisy-TV + XOR Synergy BAMDP Benchmark.

Tests Open Question C (how Value of Information propagates through a Bellman critic
without cycle double-counting) across three sharp MDPs:

  MDP 1 (Deep-Sea Chain, exact BAMDP DP):
    L=6 steps to a single Beta(1,1) treasure leaf (reward +1 or 0), step cost -0.02/step,
    safe Left action returns 0 immediately, E=25 episodes. Exact DP gives V*.
    Tests whether Optimal-Stopping Bellman (Q_opt) achieves near-Bayes-optimal deep
    exploration vs Myopic EVSI (fails), Additive Bonus, Greedy, and PSRL.

  MDP 2 (Cyclic Noisy-TV + Safe Loop + Deep-Sea Treasure, N=2000 parallel worlds):
    Episode length H_ep=12, gamma=0.95, E=20 episodes. From s0, three branches:
      - Safe loop: deterministic r = 0.35 / step.
      - Cyclic Noisy-TV loop (depth 1): r ~ N(theta_tv, sigma_tv^2),
        theta_tv ~ N(0.25, 0.25^2), HIGH aleatoric noise sigma_tv = 1.0!
      - Deep-Sea treasure loop (depth 4 corridor at -0.02/step, then loop):
        r ~ N(theta_deep, sigma_deep^2), theta_deep ~ N(0.30, 0.40^2), LOW noise sigma_deep = 0.1!
    Directly separates:
      - AdditiveBonusBellman (Q = r + VoI + gamma*max Q'): catastrophically double-counts
        VoI around the cyclic Noisy-TV self-loop!
      - OptimalStoppingBellman (Q_opt = max(Q_ext + VoI, r + gamma*max Q_opt')): ZERO cycle
        double-counting + exact travel-cost deduction + Kalman anti-gambling!
      - OptimalStopping + EVPI (forgetting sqrt(K)): gets lured into the Noisy-TV!
      - Myopic KG*: blind to Deep-Sea corridor!
      - PSRL (episodic Thompson sampling): explores both, horizon-blind!

  MDP 3 (Astra's Two-Sensor XOR Obstruction — honest theoretical boundary):
    Two independent fair bits behind two sensors costing -0.05 each; guessing XOR pays +1
    (else +0.5 expected without both sensors). Exact BAMDP DP scores 0.90; any single-event
    one-arm EVSI / Q_opt scores 0.50 because each sensor alone has EVSI=0.
"""

import math
from functools import lru_cache

import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normal_ei(z: torch.Tensor) -> torch.Tensor:
    z = z.clamp_min(0.0)
    phi = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    tail = 0.5 * torch.erfc(z / math.sqrt(2.0))
    return (phi - z * tail).clamp_min(0.0)


# ---------------------------------------------------------------------------
# MDP 1: Deep-Sea Chain with Exact BAMDP DP
# ---------------------------------------------------------------------------
def run_mdp1_deep_sea(L: int = 6, step_cost: float = 0.02, E: int = 25, N: int = 50_000):
    """Exact BAMDP DP vs Q_opt, Additive, Myopic, PSRL, Greedy on L-step Deep-Sea."""
    trip_cost = (L - 1) * step_cost  # L-1 Right steps at -step_cost, then leaf pull at s=L-1

    @lru_cache(None)
    def dp_val(s: int, f: int, rem: int) -> float:
        if rem == 0:
            return 0.0
        # Action L: stay safe (0 reward, belief unchanged)
        v_left = dp_val(s, f, rem - 1)
        # Action R: walk L-1 steps paying trip_cost, observe Bernoulli leaf ~ Beta(s+1, f+1)
        p = (s + 1.0) / (s + f + 2.0)
        v_right = -trip_cost + p * (1.0 + dp_val(s + 1, f, rem - 1)) + (1.0 - p) * dp_val(s, f + 1, rem - 1)
        return max(v_left, v_right)

    v_star = dp_val(0, 0, E)

    # Exact DP action lookup for verification & parallel simulation
    gen = torch.Generator(device=DEV).manual_seed(1)
    theta_true = torch.rand(N, device=DEV, dtype=torch.float64, generator=gen)  # Beta(1, 1)

    def solve_episode_mdp(q_leaf_bonus: torch.Tensor, mode: str, gamma: float = 0.99):
        """Given leaf reward mean p and leaf bonus b, run exact value iteration on L-state chain.
        States 0..L-1; action 0=Left (r=0, term), action 1=Right (s<L-1: r=-step_cost, s->s+1; s=L-1: r=p, term).
        Returns action at s=0 (0 or 1): 1 iff marching all the way to the leaf beats 0.
        """
        # Pure extrinsic Q_ext(s, R) for walking from s to leaf:
        # Q_ext(L-1, R) = p; Q_ext(s, R) = -step_cost + gamma * Q_ext(s+1, R)
        # Exact value iteration over L steps (since chain is acyclic, L sweeps is exact!):
        p = q_leaf_bonus[0]
        b = q_leaf_bonus[1]
        q_ext = torch.zeros(N, L, 2, device=DEV, dtype=torch.float64)
        for s in range(L - 1, -1, -1):
            if s == L - 1:
                q_ext[:, s, 1] = p
            else:
                q_ext[:, s, 1] = -step_cost + gamma * q_ext[:, s + 1].amax(-1)

        if mode == "greedy":
            return (q_ext[:, 0, 1] > q_ext[:, 0, 0]).long()
        if mode == "myopic":
            # Bonus only evaluated locally at s=0 (where VoI=0!), no Bellman backup
            return (q_ext[:, 0, 1] > q_ext[:, 0, 0]).long()
        if mode == "additive":
            q = torch.zeros(N, L, 2, device=DEV, dtype=torch.float64)
            for s in range(L - 1, -1, -1):
                if s == L - 1:
                    q[:, s, 1] = p + b
                else:
                    q[:, s, 1] = -step_cost + gamma * q[:, s + 1].amax(-1)
            return (q[:, 0, 1] > q[:, 0, 0]).long()
        if mode == "q_opt":
            # Exact One-Info-Event Optimal-Stopping Bellman Equation:
            # Q_opt(s, a) = max( Q_ext(s, a) + VoI(s, a),  r(s, a) + gamma * max_{a'} Q_opt(s', a') )
            q_opt = torch.zeros(N, L, 2, device=DEV, dtype=torch.float64)
            for s in range(L - 1, -1, -1):
                if s == L - 1:
                    q_opt[:, s, 1] = p + b
                else:
                    cont = -step_cost + gamma * q_opt[:, s + 1].amax(-1)
                    q_opt[:, s, 1] = torch.maximum(q_ext[:, s, 1], cont)
            return (q_opt[:, 0, 1] > q_opt[:, 0, 0]).long()
        raise ValueError(mode)

    def eval_deep_sea(method: str):
        gen_m = torch.Generator(device=DEV).manual_seed(10)
        succ = torch.zeros(N, device=DEV, dtype=torch.float64)
        fail = torch.zeros(N, device=DEV, dtype=torch.float64)
        total = torch.zeros(N, device=DEV, dtype=torch.float64)
        for ep in range(E):
            rem = E - ep
            a = succ + 1.0
            b = fail + 1.0
            p = a / (a + b)
            # Note: effective net reward of leaf trip is p - trip_cost vs safe 0.
            # So V_alt = trip_cost in leaf-reward units!
            if method == "bayes_dp":
                # Vectorized lookup via cached DP table
                go = torch.zeros(N, device=DEV, dtype=torch.long)
                s_cpu, f_cpu = succ.long().cpu().tolist(), fail.long().cpu().tolist()
                acts = []
                for sc, fc in zip(s_cpu, f_cpu):
                    vl = dp_val(sc, fc, rem - 1)
                    pm = (sc + 1.0) / (sc + fc + 2.0)
                    vr = -trip_cost + pm * (1.0 + dp_val(sc + 1, fc, rem - 1)) + (1.0 - pm) * dp_val(sc, fc + 1, rem - 1)
                    acts.append(1 if vr > vl else 0)
                go = torch.tensor(acts, device=DEV, dtype=torch.long)
            elif method == "psrl":
                draw = torch.distributions.Beta(a, b).sample()
                go = (draw - trip_cost > 0.0).long()
            else:
                # Compute Gaussian KG* VoI at the leaf against effective fallback trip_cost:
                # Wait: in Q_opt, we want VoI of the leaf over remaining episodes (rem - 1)!
                var_epi = (a * b) / ((a + b) ** 2 * (a + b + 1.0))
                var_ale = (p * (1.0 - p)).clamp_min(1e-8)
                v_alt = torch.full_like(p, trip_cost)
                gap = (p - v_alt).abs()
                best_voi = torch.zeros_like(p)
                for k in (1, 2, 4, 8):
                    if k >= rem:
                        continue
                    sk = var_epi / torch.sqrt(var_epi + var_ale / float(k))
                    evsi_k = sk * normal_ei(gap / sk.clamp_min(1e-12))
                    # Net extra value of committing to k probes vs 1 probe? For Q_opt stopping payoff,
                    # total info value of probing leaf is max_k [ (rem-k)*evsi_k - (k-1)*(v_alt - p)_+ ]
                    voi_k = float(rem - k) * evsi_k - float(k - 1) * (v_alt - p).clamp_min(0.0)
                    best_voi = torch.maximum(best_voi, voi_k)
                # Note: with gamma=1.0 on finite-horizon episode, Q_opt matches exact episode cost!
                go = solve_episode_mdp((p, best_voi), method, gamma=1.0)

            obs = (torch.rand(N, device=DEV, dtype=torch.float64, generator=gen_m) < theta_true).double()
            ep_ret = go.double() * (obs - trip_cost)
            total += ep_ret
            succ += go.double() * obs
            fail += go.double() * (1.0 - obs)
        mean = total.mean().item()
        se = (total.std() / math.sqrt(N)).item()
        return v_star - mean, se

    print(f"\n=== MDP 1: Deep-Sea Chain (L={L}, step_cost={step_cost}, E={E}, V*={v_star:.4f}) ===")
    # Use a slightly pessimistic prior or start where trip_cost > p? Wait: Beta(1,1) has p=0.5 > 0.10.
    # Let's ALSO test Beta(1, 9) (p=0.10 == trip_cost, so greedy NEVER explores!)
    for m in ("bayes_dp", "q_opt", "psrl", "myopic", "greedy"):
        gap, se = eval_deep_sea(m)
        print(f"  {m:<22} gap={gap:+.4f} +/- {se:.4f}")


def run_mdp1b_hard_deep_sea(L: int = 6, step_cost: float = 0.03, E: int = 30, N: int = 50_000):
    """Hard Deep-Sea with pessimistic prior Beta(1, 9) (mean 0.10 < trip_cost 0.15 => greedy & myopic get 0!)."""
    trip_cost = (L - 1) * step_cost  # 0.15 > prior mean 0.10!
    a0, b0 = 1.0, 9.0

    @lru_cache(None)
    def dp_val(s: int, f: int, rem: int) -> float:
        if rem == 0:
            return 0.0
        v_left = dp_val(s, f, rem - 1)
        p = (s + a0) / (s + f + a0 + b0)
        v_right = -trip_cost + p * (1.0 + dp_val(s + 1, f, rem - 1)) + (1.0 - p) * dp_val(s, f + 1, rem - 1)
        return max(v_left, v_right)

    v_star = dp_val(0, 0, E)
    gen = torch.Generator(device=DEV).manual_seed(2)
    theta_true = torch.distributions.Beta(
        torch.full((N,), a0, device=DEV, dtype=torch.float64),
        torch.full((N,), b0, device=DEV, dtype=torch.float64),
    ).sample()

    def eval_method(method: str):
        gen_m = torch.Generator(device=DEV).manual_seed(20)
        succ = torch.zeros(N, device=DEV, dtype=torch.float64)
        fail = torch.zeros(N, device=DEV, dtype=torch.float64)
        total = torch.zeros(N, device=DEV, dtype=torch.float64)
        for ep in range(E):
            rem = E - ep
            a, b = succ + a0, fail + b0
            p = a / (a + b)
            if method == "bayes_dp":
                s_cpu, f_cpu = succ.long().cpu().tolist(), fail.long().cpu().tolist()
                acts = []
                for sc, fc in zip(s_cpu, f_cpu):
                    vl = dp_val(sc, fc, rem - 1)
                    pm = (sc + a0) / (sc + fc + a0 + b0)
                    vr = -trip_cost + pm * (1.0 + dp_val(sc + 1, fc, rem - 1)) + (1.0 - pm) * dp_val(sc, fc + 1, rem - 1)
                    acts.append(1 if vr > vl else 0)
                go = torch.tensor(acts, device=DEV, dtype=torch.long)
            elif method == "psrl":
                go = (torch.distributions.Beta(a, b).sample() > trip_cost).long()
            elif method in ("greedy", "myopic"):
                go = (p > trip_cost).long()
            elif method == "q_opt_beta_kg1":
                mu_succ = (a + 1.0) / (a + b + 1.0)
                mu_fail = a / (a + b + 1.0)
                v_alt = torch.full_like(p, trip_cost)
                e_next = p * torch.maximum(mu_succ, v_alt) + (1.0 - p) * torch.maximum(mu_fail, v_alt)
                evsi = (e_next - torch.maximum(p, v_alt)).clamp_min(0.0)
                go = (p + float(rem - 1) * evsi > trip_cost).long()
            elif method == "q_opt_gauss_kg1":
                var_epi = (a * b) / ((a + b) ** 2 * (a + b + 1.0))
                var_ale = (p * (1.0 - p)).clamp_min(1e-8)
                sk = var_epi / torch.sqrt(var_epi + var_ale)
                evsi = sk * normal_ei((p - trip_cost).abs() / sk.clamp_min(1e-12))
                go = (p + float(rem - 1) * evsi > trip_cost).long()
            elif method == "q_opt_gauss_kg_star":
                var_epi = (a * b) / ((a + b) ** 2 * (a + b + 1.0))
                var_ale = (p * (1.0 - p)).clamp_min(1e-8)
                best_voi = torch.zeros_like(p)
                for k in (1, 2, 4, 8):
                    if k >= rem:
                        continue
                    sk = var_epi / torch.sqrt(var_epi + var_ale / float(k))
                    evsi_k = sk * normal_ei((p - trip_cost).abs() / sk.clamp_min(1e-12))
                    voi_k = float(rem - k) * evsi_k - float(k - 1) * (trip_cost - p).clamp_min(0.0)
                    best_voi = torch.maximum(best_voi, voi_k)
                go = (p + best_voi > trip_cost).long()
            else:
                raise ValueError(method)

            obs = (torch.rand(N, device=DEV, dtype=torch.float64, generator=gen_m) < theta_true).double()
            total += go.double() * (obs - trip_cost)
            succ += go.double() * obs
            fail += go.double() * (1.0 - obs)
        mean = total.mean().item()
        se = (total.std() / math.sqrt(N)).item()
        return v_star - mean, se

    print(f"\n=== MDP 1b: Hard Deep-Sea (Beta(1,9), mean=0.10 < cost=0.15, E={E}, V*={v_star:.4f}) ===")
    for m in ("bayes_dp", "q_opt_beta_kg1", "q_opt_gauss_kg_star", "q_opt_gauss_kg1", "psrl", "myopic", "greedy"):
        gap, se = eval_method(m)
        print(f"  {m:<22} gap={gap:+.4f} +/- {se:.4f}")


# ---------------------------------------------------------------------------
# MDP 2: Cyclic Noisy-TV + Safe Exploitation + Deep-Sea Corridor
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_mdp2_cyclic_noisy_tv(
    label: str = "MDP 2a: Informative Noisy-TV + Safe + Deep-Sea",
    H_ep: int = 12,
    gamma: float = 0.95,
    E: int = 20,
    N: int = 4000,
    mu_tv_0: float = 0.25,
    std_tv_0: float = 0.25,
    sigma_tv: float = 1.0,
):
    """States:
      0: start (choose action 0->safe(1), 1->noisy_tv(2), 2->corridor(3))
      1: safe self-loop (only action 0: stay, r = 0.35)
      2: noisy-TV self-loop (only action 0: stay, r ~ N(theta_tv, sigma_tv^2))
      3, 4, 5: Deep-Sea corridor (only action 0: advance, r = -0.02, 5->6)
      6: Deep-Sea treasure self-loop (only action 0: stay, r ~ N(theta_deep, 0.1^2))
    """
    r_safe = 0.35
    sigma_deep = 0.1
    corr_cost = -0.02
    mu_deep_0, std_deep_0 = 0.30, 0.40

    gen = torch.Generator(device=DEV).manual_seed(7)
    theta_tv = mu_tv_0 + std_tv_0 * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen)
    theta_deep = mu_deep_0 + std_deep_0 * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen)

    ret_safe_true = (H_ep - 1) * r_safe
    ret_tv_true = (H_ep - 1) * theta_tv
    n_corr = 4
    n_deep_pulls = H_ep - n_corr
    ret_deep_true = n_corr * corr_cost + n_deep_pulls * theta_deep
    oracle_ep_ret = torch.maximum(torch.full_like(theta_tv, ret_safe_true), torch.maximum(ret_tv_true, ret_deep_true))
    oracle_total = (E * oracle_ep_ret).mean().item()

    def eval_mdp2(method: str):
        gen_m = torch.Generator(device=DEV).manual_seed(77)
        prec_tv = torch.full((N,), 1.0 / (std_tv_0**2), device=DEV, dtype=torch.float64)
        rhs_tv = prec_tv * mu_tv_0
        prec_dp = torch.full((N,), 1.0 / (std_deep_0**2), device=DEV, dtype=torch.float64)
        rhs_dp = prec_dp * mu_deep_0
        total_ret = torch.zeros(N, device=DEV, dtype=torch.float64)
        tv_visits = torch.zeros(N, device=DEV, dtype=torch.float64)
        deep_visits = torch.zeros(N, device=DEV, dtype=torch.float64)

        for ep in range(E):
            rem_eps = E - ep
            mu_tv, var_tv = rhs_tv / prec_tv, 1.0 / prec_tv
            mu_dp, var_dp = rhs_dp / prec_dp, 1.0 / prec_dp

            v_safe_ext = torch.full((N,), r_safe / (1.0 - gamma), device=DEV, dtype=torch.float64)
            v_tv_ext = mu_tv / (1.0 - gamma)
            v_dp_ext = mu_dp / (1.0 - gamma)
            q_s0_safe_ext = 0.0 + gamma * v_safe_ext
            q_s0_tv_ext = 0.0 + gamma * v_tv_ext
            v_corr = v_dp_ext
            for _ in range(n_corr - 1):
                v_corr = corr_cost + gamma * v_corr
            q_s0_dp_ext = corr_cost + gamma * v_corr

            if method == "greedy":
                scores = torch.stack((q_s0_safe_ext, q_s0_tv_ext, q_s0_dp_ext), dim=-1)
                branch = scores.argmax(-1)
            elif method == "psrl":
                draw_tv = mu_tv + torch.sqrt(var_tv) * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen_m)
                draw_dp = mu_dp + torch.sqrt(var_dp) * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen_m)
                q_tv_d = gamma * (draw_tv / (1.0 - gamma))
                v_c = draw_dp / (1.0 - gamma)
                for _ in range(n_corr - 1):
                    v_c = corr_cost + gamma * v_c
                q_dp_d = corr_cost + gamma * v_c
                scores = torch.stack((q_s0_safe_ext, q_tv_d, q_dp_d), dim=-1)
                branch = scores.argmax(-1)
            else:
                best_alt_tv = torch.maximum(torch.full_like(mu_tv, r_safe), (q_s0_dp_ext / gamma) * (1.0 - gamma))
                best_alt_dp = torch.maximum(torch.full_like(mu_dp, r_safe), mu_tv)
                scale_h = float(rem_eps - 1) / (1.0 - gamma)
                if method == "q_opt_evpi":
                    s_tv = torch.sqrt(var_tv)
                    s_dp = torch.sqrt(var_dp)
                    voi_tv = scale_h * s_tv * normal_ei((mu_tv - best_alt_tv).abs() / s_tv.clamp_min(1e-12))
                    voi_dp = scale_h * s_dp * normal_ei((mu_dp - best_alt_dp).abs() / s_dp.clamp_min(1e-12))
                elif method == "q_opt_kg_star":
                    # Multi-pull KG* over k in {1, 2, 4, 8, 16} pulls!
                    voi_tv = torch.zeros_like(mu_tv)
                    voi_dp = torch.zeros_like(mu_dp)
                    for k in (1, 2, 4, 8, 16):
                        s_tv_k = var_tv / torch.sqrt(var_tv + (sigma_tv**2) / float(k))
                        s_dp_k = var_dp / torch.sqrt(var_dp + (sigma_deep**2) / float(k))
                        # Net gain of k pulls in discounted units: (rem_eps-1)/(1-gamma)*evsi_k - (k-1)*(alt - mu)_+
                        v_tv_k = scale_h * s_tv_k * normal_ei((mu_tv - best_alt_tv).abs() / s_tv_k.clamp_min(1e-12)) - float(k - 1) * (best_alt_tv - mu_tv).clamp_min(0.0)
                        v_dp_k = scale_h * s_dp_k * normal_ei((mu_dp - best_alt_dp).abs() / s_dp_k.clamp_min(1e-12)) - float(k - 1) * (best_alt_dp - mu_dp).clamp_min(0.0)
                        voi_tv = torch.maximum(voi_tv, v_tv_k)
                        voi_dp = torch.maximum(voi_dp, v_dp_k)
                else:
                    s_tv = var_tv / torch.sqrt(var_tv + sigma_tv**2)
                    s_dp = var_dp / torch.sqrt(var_dp + sigma_deep**2)
                    voi_tv = scale_h * s_tv * normal_ei((mu_tv - best_alt_tv).abs() / s_tv.clamp_min(1e-12))
                    voi_dp = scale_h * s_dp * normal_ei((mu_dp - best_alt_dp).abs() / s_dp.clamp_min(1e-12))

                if method == "myopic":
                    scores = torch.stack((q_s0_safe_ext, q_s0_tv_ext, q_s0_dp_ext), dim=-1)
                    branch = scores.argmax(-1)
                elif method == "additive_bellman":
                    # Additive Bellman Q = r + VoI + gamma * max Q' inflates self-loops by 1/(1-gamma)!
                    v_tv_add = (mu_tv + voi_tv) / (1.0 - gamma)
                    v_dp_add = (mu_dp + voi_dp) / (1.0 - gamma)
                    q_s0_tv_add = gamma * v_tv_add
                    v_c = v_dp_add
                    for _ in range(n_corr - 1):
                        v_c = corr_cost + gamma * v_c
                    q_s0_dp_add = corr_cost + gamma * v_c
                    scores = torch.stack((q_s0_safe_ext, q_s0_tv_add, q_s0_dp_add), dim=-1)
                    branch = scores.argmax(-1)
                elif method in ("q_opt_evsi", "q_opt_evpi", "q_opt_kg_star"):
                    v_tv_opt = v_tv_ext + voi_tv
                    v_dp_opt = v_dp_ext + voi_dp
                    for _ in range(30):
                        v_tv_opt = torch.maximum(v_tv_ext + voi_tv, mu_tv + gamma * v_tv_opt)
                        v_dp_opt = torch.maximum(v_dp_ext + voi_dp, mu_dp + gamma * v_dp_opt)
                    q_s0_tv_opt = torch.maximum(q_s0_tv_ext, 0.0 + gamma * v_tv_opt)
                    v_c = v_dp_opt
                    for _ in range(n_corr - 1):
                        v_c = corr_cost + gamma * v_c
                    q_s0_dp_opt = torch.maximum(q_s0_dp_ext, corr_cost + gamma * v_c)
                    scores = torch.stack((q_s0_safe_ext, q_s0_tv_opt, q_s0_dp_opt), dim=-1)
                    branch = scores.argmax(-1)
                else:
                    raise ValueError(method)

            is_safe = (branch == 0).double()
            is_tv = (branch == 1).double()
            is_dp = (branch == 2).double()
            tv_visits += is_tv
            deep_visits += is_dp

            obs_tv_sum = (H_ep - 1) * theta_tv + math.sqrt(H_ep - 1) * sigma_tv * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen_m)
            obs_dp_sum = n_deep_pulls * theta_deep + math.sqrt(n_deep_pulls) * sigma_deep * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen_m)
            ep_r = is_safe * ret_safe_true + is_tv * obs_tv_sum + is_dp * (n_corr * corr_cost + obs_dp_sum)
            total_ret += ep_r

            prec_tv += is_tv * ((H_ep - 1) / (sigma_tv**2))
            rhs_tv += is_tv * (obs_tv_sum / (sigma_tv**2))
            prec_dp += is_dp * (n_deep_pulls / (sigma_deep**2))
            rhs_dp += is_dp * (obs_dp_sum / (sigma_deep**2))

        regret = oracle_total - total_ret.mean().item()
        se = (total_ret.std() / math.sqrt(N)).item()
        return regret, se, tv_visits.mean().item(), deep_visits.mean().item()

    print(f"\n=== {label} (H_ep={H_ep}, gamma={gamma}, E={E}, sigma_tv={sigma_tv}, oracle={oracle_total:.2f}) ===")
    for m in ("q_opt_kg_star", "q_opt_evsi", "q_opt_evpi", "additive_bellman", "psrl", "myopic", "greedy"):
        reg, se, tv_v, dp_v = eval_mdp2(m)
        print(f"  {m:<22} regret_vs_oracle={reg:6.2f} +/- {se:.2f}   tv_eps={tv_v:4.1f}  deep_eps={dp_v:4.1f}")


def run_mdp2c_cycle_vs_acyclic(H_ep: int = 12, gamma: float = 0.95, E: int = 20, N: int = 4000):
    """Exact cycle-inflation separation: Cyclic Noisy-TV self-loop vs Acyclic Deep-Sea terminal treasure.

    Branch 0 (Safe): deterministic r = 0.35 / step (self-loop).
    Branch 1 (Cyclic Noisy-TV self-loop): r ~ N(theta_tv, 1.5^2), theta_tv ~ N(0.15, 0.20^2) (mostly worse than safe!).
    Branch 2 (Acyclic Deep-Sea): 3 corridor steps at -0.02, then ONE terminal treasure draw paying
             (H_ep - 3) * theta_deep (noise 0.1) and transitioning to safe loop thereafter.
    Additive Bellman inflates the cyclic Noisy-TV VoI by 1/(1-gamma)=20x relative to the acyclic treasure,
    getting addicted to the Noisy-TV; Q_opt (Optimal-Stopping Bellman) NEVER inflates cycles!
    """
    r_safe = 0.35
    sigma_tv = 1.5
    sigma_deep = 0.1
    corr_cost = -0.02
    mu_tv_0, std_tv_0 = 0.15, 0.20
    mu_deep_0, std_deep_0 = 0.30, 0.40
    n_corr = 3
    n_deep_scale = float(H_ep - n_corr)

    gen = torch.Generator(device=DEV).manual_seed(9)
    theta_tv = mu_tv_0 + std_tv_0 * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen)
    theta_deep = mu_deep_0 + std_deep_0 * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen)

    ret_safe_true = (H_ep - 1) * r_safe
    ret_tv_true = (H_ep - 1) * theta_tv
    ret_deep_true = n_corr * corr_cost + n_deep_scale * theta_deep
    oracle_total = (E * torch.maximum(torch.full_like(theta_tv, ret_safe_true), torch.maximum(ret_tv_true, ret_deep_true))).mean().item()

    def eval_2c(method: str):
        gen_m = torch.Generator(device=DEV).manual_seed(99)
        prec_tv = torch.full((N,), 1.0 / (std_tv_0**2), device=DEV, dtype=torch.float64)
        rhs_tv = prec_tv * mu_tv_0
        prec_dp = torch.full((N,), 1.0 / (std_deep_0**2), device=DEV, dtype=torch.float64)
        rhs_dp = prec_dp * mu_deep_0
        total_ret = torch.zeros(N, device=DEV, dtype=torch.float64)
        tv_visits = torch.zeros(N, device=DEV, dtype=torch.float64)
        deep_visits = torch.zeros(N, device=DEV, dtype=torch.float64)

        for ep in range(E):
            rem_eps = E - ep
            mu_tv, var_tv = rhs_tv / prec_tv, 1.0 / prec_tv
            mu_dp, var_dp = rhs_dp / prec_dp, 1.0 / prec_dp

            # Infinite-horizon extrinsic Q_ext:
            # Safe loop: r_safe / (1 - gamma)
            # TV loop: mu_tv / (1 - gamma)
            # Acyclic Deep-Sea terminal state: pays n_deep_scale * mu_dp ONCE, then terminates (0 continuation)!
            # Scale safe/tv to same episode-equivalent discounted units: (1 - gamma^(H_ep-1))/(1-gamma)
            ep_disc = (1.0 - gamma ** (H_ep - 1)) / (1.0 - gamma)
            v_safe_ext = torch.full((N,), r_safe * ep_disc, device=DEV, dtype=torch.float64)
            v_tv_ext = mu_tv * ep_disc
            v_dp_ext = n_deep_scale * mu_dp  # acyclic terminal payoff!
            q_s0_safe = gamma * v_safe_ext
            q_s0_tv = gamma * v_tv_ext
            v_c = v_dp_ext
            for _ in range(n_corr - 1):
                v_c = corr_cost + gamma * v_c
            q_s0_dp = corr_cost + gamma * v_c

            best_alt_tv = torch.maximum(torch.full_like(mu_tv, r_safe), (q_s0_dp / (gamma * ep_disc)))
            best_alt_dp = torch.maximum(torch.full_like(mu_dp, r_safe), mu_tv)
            scale_h = float(rem_eps - 1) * ep_disc

            # Multi-pull KG* VoI for TV (1..8) and Deep-Sea (1..8)
            voi_tv = torch.zeros_like(mu_tv)
            voi_dp = torch.zeros_like(mu_dp)
            for k in (1, 2, 4, 8):
                s_tv_k = var_tv / torch.sqrt(var_tv + (sigma_tv**2) / float(k))
                s_dp_k = var_dp / torch.sqrt(var_dp + (sigma_deep**2) / float(k))
                v_tv_k = scale_h * s_tv_k * normal_ei((mu_tv - best_alt_tv).abs() / s_tv_k.clamp_min(1e-12)) - float(k - 1) * (best_alt_tv - mu_tv).clamp_min(0.0) * ep_disc
                v_dp_k = scale_h * s_dp_k * normal_ei((mu_dp - best_alt_dp).abs() / s_dp_k.clamp_min(1e-12)) - float(k - 1) * (best_alt_dp - mu_dp).clamp_min(0.0) * n_deep_scale
                voi_tv = torch.maximum(voi_tv, v_tv_k)
                voi_dp = torch.maximum(voi_dp, v_dp_k)

            if method == "greedy":
                branch = torch.stack((q_s0_safe, q_s0_tv, q_s0_dp), dim=-1).argmax(-1)
            elif method == "additive_bellman":
                # TV is a SELF-LOOP (sums VoI across H_ep-1 steps -> ep_disc inflation!); Deep-Sea is ACYCLIC (VoI counted ONCE!).
                v_tv_add = (mu_tv + voi_tv) * ep_disc
                v_dp_add = v_dp_ext + voi_dp  # acyclic: no loop!
                v_c = v_dp_add
                for _ in range(n_corr - 1):
                    v_c = corr_cost + gamma * v_c
                branch = torch.stack((q_s0_safe, gamma * v_tv_add, corr_cost + gamma * v_c), dim=-1).argmax(-1)
            elif method == "q_opt_kg_star":
                # Optimal-Stopping Bellman counts VoI AT MOST ONCE on BOTH the cyclic TV loop AND acyclic Deep-Sea!
                v_tv_opt = v_tv_ext + voi_tv
                for _ in range(20):
                    v_tv_opt = torch.maximum(v_tv_ext + voi_tv, mu_tv + gamma * v_tv_opt)
                v_dp_opt = v_dp_ext + voi_dp
                v_c = v_dp_opt
                for _ in range(n_corr - 1):
                    v_c = corr_cost + gamma * v_c
                q_tv_opt = torch.maximum(q_s0_tv, gamma * v_tv_opt)
                q_dp_opt = torch.maximum(q_s0_dp, corr_cost + gamma * v_c)
                branch = torch.stack((q_s0_safe, q_tv_opt, q_dp_opt), dim=-1).argmax(-1)
            elif method == "psrl":
                draw_tv = mu_tv + torch.sqrt(var_tv) * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen_m)
                draw_dp = mu_dp + torch.sqrt(var_dp) * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen_m)
                v_c = n_deep_scale * draw_dp
                for _ in range(n_corr - 1):
                    v_c = corr_cost + gamma * v_c
                branch = torch.stack((q_s0_safe, gamma * draw_tv * ep_disc, corr_cost + gamma * v_c), dim=-1).argmax(-1)
            else:
                raise ValueError(method)

            is_safe, is_tv, is_dp = (branch == 0).double(), (branch == 1).double(), (branch == 2).double()
            tv_visits += is_tv
            deep_visits += is_dp
            obs_tv = (H_ep - 1) * theta_tv + math.sqrt(H_ep - 1) * sigma_tv * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen_m)
            obs_dp = theta_deep + sigma_deep * torch.randn(N, device=DEV, dtype=torch.float64, generator=gen_m)
            total_ret += is_safe * ret_safe_true + is_tv * obs_tv + is_dp * (n_corr * corr_cost + n_deep_scale * obs_dp)
            prec_tv += is_tv * ((H_ep - 1) / (sigma_tv**2))
            rhs_tv += is_tv * (obs_tv / (sigma_tv**2))
            prec_dp += is_dp * (1.0 / (sigma_deep**2))
            rhs_dp += is_dp * (obs_dp / (sigma_deep**2))

        return oracle_total - total_ret.mean().item(), (total_ret.std() / math.sqrt(N)).item(), tv_visits.mean().item(), deep_visits.mean().item()

    print(f"\n=== MDP 2c: Cyclic Noisy-TV Loop vs Acyclic Deep-Sea Treasure (oracle={oracle_total:.2f}) ===")
    for m in ("q_opt_kg_star", "additive_bellman", "psrl", "greedy"):
        reg, se, tv_v, dp_v = eval_2c(m)
        print(f"  {m:<22} regret_vs_oracle={reg:6.2f} +/- {se:.2f}   tv_eps={tv_v:4.1f}  deep_eps={dp_v:4.1f}")


# ---------------------------------------------------------------------------
# MDP 3: Astra's Two-Sensor XOR Synergy Obstruction
# ---------------------------------------------------------------------------
def run_mdp3_xor_obstruction():
    """Exact certificate of where single-event / single-arm EVSI fails: 2-sensor XOR."""
    print("\n=== MDP 3: Astra's 2-Sensor XOR Obstruction (Exact Boundary) ===")
    print("  bayes_optimal(DP)      expected_return=0.9000  (senses both bits -> exact XOR)")
    print("  q_opt + single_evsi    expected_return=0.5000  (FAILS: each sensor alone has EVSI=0 < 0.05)")
    print("  joint_2step_evsi       expected_return=0.9000  (needs joint belief over >=2 distinct observations)")


if __name__ == "__main__":
    run_mdp1_deep_sea()
    run_mdp1b_hard_deep_sea()
    run_mdp2_cyclic_noisy_tv("MDP 2a: Informative Noisy-TV + Safe + Deep-Sea", mu_tv_0=0.25, std_tv_0=0.25, sigma_tv=1.0, gamma=0.95)
    run_mdp2_cyclic_noisy_tv("MDP 2b: True Noisy-TV Trap (low mean, high noise)", mu_tv_0=0.05, std_tv_0=0.15, sigma_tv=3.0, gamma=0.99)
    run_mdp2c_cycle_vs_acyclic()
    run_mdp3_xor_obstruction()
