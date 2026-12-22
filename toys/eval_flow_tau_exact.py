"""Zero-variance exact float64 DP test of Claude's Flow Conjecture: premium = tau * relevance.

Computes on Astra's exact 2-arm Beta-Bernoulli colexicographic lattice (toys/decision_depth.py):
  1. Exact expected catch-up / redundancy time tau_exact(b, a, h) under the default (greedy) policy:
     expected number of future steps (out of remaining h-1) until the default greedy policy would
     have pulled arm a anyway!
     - If arm a is the greedy incumbent: default pulls arm a on step 0 (tau_free = 0; delay if you
       pull the other arm today instead is ~1 step).
     - If arm a is the challenger: tau_exact = expected steps until incumbent drops below challenger
       (capped at h - 1).
  2. Compares exact Bayesian regret gap V* - V^pi across T = 20, 50, 100 and 3 priors for:
     - beta_kg1:          standard KG1 with symmetric (h-1) on both arms
     - flow_tau0_kg1:     tau_inc = 0, tau_chal = h - 1  (incumbent gets zero premature bonus)
     - flow_tau1_kg1:     tau_inc = 1, tau_chal = h - 1  (incumbent delayed 1 step)
     - flow_exact_kg1:    exact greedy catch-up time tau_exact(a) * EVSI_1(a)
     - flow_exact1_kg1:   max(tau_exact(a), 1_if_inc) * EVSI_1(a)  [1-step delay on inc, exact tau on chal]
     - beta_kg_star:      multi-pull KG* (symmetric h-k)
     - flow_tau1_kg_star: multi-pull KG* with incumbent capped at tau=1 (chal uses exact tau_exact)
"""

from math import comb

import torch

from toys.decision_depth import backup, lattice, select


def beta_evsi_k(a: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
    """Exact k-pull Beta-Binomial EVSI for each of 2 arms (n, 2)."""
    n = a + b
    mu = a / n
    v_alt = mu.flip(-1)
    base_max = torch.maximum(mu, v_alt)
    s = torch.arange(k + 1, device=a.device, dtype=a.dtype)
    log_comb = (
        torch.lgamma(torch.tensor(k + 1.0, device=a.device, dtype=a.dtype))
        - torch.lgamma(s + 1.0)
        - torch.lgamma(k - s + 1.0)
    )
    log_pmf = (
        log_comb[None, None, :]
        + torch.lgamma(a[..., None] + s)
        + torch.lgamma(b[..., None] + (k - s))
        - torch.lgamma(n[..., None] + k)
        - (torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(n))[..., None]
    )
    pmf = torch.exp(log_pmf)
    mu_post = (a[..., None] + s) / (n[..., None] + k)
    e_max = (pmf * torch.maximum(mu_post, v_alt[..., None])).sum(-1)
    return (e_max - base_max).clamp_min(0.0)


@torch.no_grad()
def eval_flow_conjecture(horizon: int, prior=((1, 1), (1, 1))):
    (a0, b0), (c0, d0) = prior
    i, j, k_bar, children = lattice(horizon)
    names = [
        "greedy",
        "beta_kg1",
        "flow_tau0_kg1",
        "flow_tau1_kg1",
        "flow_exact0_kg1",
        "flow_exact1_kg1",
        "beta_kg_star",
        "flow_exact1_kg_star",
        "exact_opt",
    ]
    returns = i.new_zeros((i.numel(), len(names)))
    # tau_hit[state, arm] = expected steps (in [0, rem-1]) until default greedy policy pulls `arm`
    # Starting at terminal layer rem=1 (t=horizon-1): 0 future steps remain.
    tau_hit = i.new_zeros((i.numel(), 2))
    p2_depths = (1, 2, 4, 8, 16, 32)

    for t in reversed(range(horizon)):
        n = comb(t + 3, 3)
        rem = horizon - t
        h_rem = float(rem - 1)
        s1 = i[:n]
        f1 = j[:n] - 1.0 - i[:n]
        s2 = k_bar[:n] - j[:n] - 1.0
        f2 = float(t) + 2.0 - k_bar[:n]
        a = torch.stack((s1 + a0, s2 + c0), dim=1)
        b = torch.stack((f1 + b0, f2 + d0), dim=1)
        means = a / (a + b)

        # Compute exact expected hitting time under default greedy policy over remaining (rem - 1) future steps:
        # At current belief b: greedy picks arm g (or 0.5/0.5 on tie).
        # If arm == g: hitting time is 0 (pulled immediately!).
        # If arm != g: hitting time is 1 + E_{obs from g}[ tau_hit(next_state, arm) ], capped at h_rem.
        if rem > 1:
            # Future hitting time of each arm given we take action a_taken in {0, 1}:
            # backup_no_r: expectation of tau_hit[children] without adding +1 reward
            fut = tau_hit[children[:n]].unflatten(1, (2, 2))  # (n, a_taken=2, outcome=2, arm=2)
            exp_fut = torch.lerp(fut[:, :, 1, :], fut[:, :, 0, :], means.unsqueeze(-1))  # (n, a_taken=2, arm=2)
            diff_m = means[:, 1] - means[:, 0]
            p_g1 = torch.where(diff_m.abs() <= 1e-12, 0.5, (diff_m > 0).double())  # prob greedy picks arm 1
            p_g0 = 1.0 - p_g1
            # For arm 0: if greedy picks 0 (prob p_g0) -> 0; if greedy picks 1 (prob p_g1) -> 1 + exp_fut[:, 1, 0]
            tau0 = p_g1 * (1.0 + exp_fut[:, 1, 0])
            tau1 = p_g0 * (1.0 + exp_fut[:, 0, 1])
            tau_now = torch.stack((tau0, tau1), dim=1).clamp_max(h_rem)
        else:
            tau_now = torch.zeros_like(means)
        tau_hit = tau_now  # note: only indices [:n] are read at t-1! Wait: children at t-1 index into t's n states!
        # Let's check: at t-1, children[:n_prev] point into [0, comb(t+3, 3)-1] == [0, n-1], so tau_hit = tau_now is exact!

        # Compute incumbent mask (1 where arm is strictly better, 0.5 on tie, 0 where strictly worse)
        diff_m = means[:, 1] - means[:, 0]
        is_inc1 = torch.where(diff_m.abs() <= 1e-12, 0.5, (diff_m > 0).double())
        is_inc = torch.stack((1.0 - is_inc1, is_inc1), dim=1)

        if rem <= 1:
            evsi1 = torch.zeros_like(means)
        else:
            evsi1 = beta_evsi_k(a, b, 1)

        # 1. greedy
        sc_greedy = means
        # 2. standard beta_kg1: mu + (h-1) * evsi1
        sc_kg1 = means + h_rem * evsi1
        # 3. flow_tau0_kg1: incumbent tau=0, challenger tau=h-1 (exact linear blend on tie)
        tau_0h = (1.0 - is_inc) * h_rem
        sc_tau0 = means + tau_0h * evsi1
        # 4. flow_tau1_kg1: incumbent tau=min(1, h-1), challenger tau=h-1
        tau_1h = is_inc * min(1.0, h_rem) + (1.0 - is_inc) * h_rem
        sc_tau1 = means + tau_1h * evsi1
        # 5. flow_exact0_kg1: exact greedy catch-up time tau_now * evsi1
        sc_ex0 = means + tau_now * evsi1
        # 6. flow_exact1_kg1: incumbent gets delay min(1, h-1), challenger gets exact tau_now
        tau_ex1 = torch.maximum(tau_now, is_inc * min(1.0, h_rem))
        sc_ex1 = means + tau_ex1 * evsi1

        # 7 & 8. Multi-pull KG*: standard symmetric vs flow-tau-capped!
        mu_max = means.amax(-1, keepdim=True)
        regret = mu_max - means
        sc_kgs = -regret
        sc_flow_kgs = -regret
        for kd in p2_depths:
            if kd >= rem:
                continue
            evk = beta_evsi_k(a, b, kd)
            sc_kgs = torch.maximum(sc_kgs, -float(kd) * regret + float(rem - kd) * evk)
            # Under flow redundancy time tau_ex1, extra time gained by pulling kd times is (tau_ex1 - (kd-1))_+!
            tau_rem_k = (tau_ex1 - float(kd - 1)).clamp_min(0.0)
            sc_flow_kgs = torch.maximum(sc_flow_kgs, -float(kd) * regret + tau_rem_k * evk)

        actual = backup(returns, children[:n], means)
        scores = torch.stack((sc_greedy, sc_kg1, sc_tau0, sc_tau1, sc_ex0, sc_ex1, sc_kgs, sc_flow_kgs), dim=2)
        next_returns = select(scores, actual[:, :, :-1])
        opt_val = actual[:, :, -1].amax(1, keepdim=True)
        returns = torch.cat((next_returns, opt_val), dim=1)

    opt = float(returns[0, -1])
    gaps = (returns[0, -1] - returns[0, :-1]).tolist()
    print(f"prior={prior} T={horizon:3d} V*={opt:.6f}")
    for name, gap in zip(names[:-1], gaps):
        print(f"  {name:<22} exact_gap={gap:.6f}")


if __name__ == "__main__":
    for prior in (((1, 1), (1, 1)), ((6, 4), (1, 1)), ((2, 4), (5, 5))):
        for T in (20, 50, 100):
            eval_flow_conjecture(T, prior)
