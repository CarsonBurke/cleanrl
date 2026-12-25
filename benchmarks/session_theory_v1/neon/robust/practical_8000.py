#!/usr/bin/env python3
"""
Practical regime analysis for N = 8000 episodes, sigma/Delta in [0.02, 0.05].

Computes exact proven guarantees (as a fraction of the trivial bound N * Delta = 8000 * Delta,
i.e., average per-episode regret normalized by Delta: Reg_N / (N * Delta)):
1. Our sharpened Misspecified OFUL threshold-split bound (machine-checked deterministic part
   + Abbasi-Yadkori self-normalized concentration).
2. Standard textbook Abbasi-Yadkori OFUL bound (for comparison).
3. Finite-action Phased Elimination / Kiefer-Wolfowitz bound (Lattimore-Szepesvari-Weisz 2020)
   for finite action spaces K = 100, 1000 (improves d*sqrt(N) -> sqrt(d*N*log K)).
4. Pure-misspecification (sigma=0) exact master bound (machine-checked).
5. Information-theoretic minimax lower bounds (Dani-Hayes-Kakade + LSW) to separate
   fundamental impossibility from proof-constant slack!
"""

import math
import numpy as np


def sharpened_oful_bound_ratio(d, eps_rel, sigma_rel, N=8000, SL_rel=1.0, delta=0.05):
    """
    Returns Reg_N / (N * Delta) from our machine-checked `misspecified_oful_regret_threshold_split`
    with Abbasi-Yadkori self-normalized radius, optimized over (lam, tau).
    Note: everything scales homogeneously in Delta, so we set Delta = 1, L = 1, S = SL_rel.
    """
    Delta = 1.0
    L = 1.0
    S = SL_rel
    eps = eps_rel
    sigma = sigma_rel

    ts = np.arange(N, dtype=float)
    best = float("inf")
    best_pt = None
    lams = np.geomspace(1e-4, 1e3, 45)
    taus = np.geomspace(0.05, 5.0, 35)
    for lv in lams:
        D_N = d * math.log(1.0 + N * L ** 2 / (d * lv))
        if sigma > 0:
            noise_rad = sigma * np.sqrt(d * np.log(1.0 + ts * L ** 2 / (d * lv)) + 2.0 * math.log(1.0 / delta))
        else:
            noise_rad = np.zeros(N)
        betas = math.sqrt(lv) * S + eps * np.sqrt(ts) + noise_rad
        sum_b2 = float(np.sum(betas ** 2))
        for tv in taus:
            A = Delta / math.log(1.0 + tv ** 2)
            B = 2.0 * math.sqrt((1.0 + 0.5 * tv ** 2) * sum_b2)
            if 2.0 * A * math.sqrt(D_N) <= B:
                core = B * math.sqrt(D_N)
            else:
                core = A * D_N + B ** 2 / (4.0 * A)
            val = (2.0 * eps * N + core) / (N * Delta)
            if val < best:
                best = val
                best_pt = (lv, tv, D_N, math.sqrt(sum_b2 / N))
    return best, best_pt


def textbook_oful_bound_ratio(d, eps_rel, sigma_rel, N=8000, SL_rel=1.0, delta=0.05, lam=1.0):
    """
    Textbook Abbasi-Yadkori (2011) OFUL bound (with standard factor sqrt(2) from u <= 2 log(1+u),
    constant beta_N instead of time-varying beta_t, and naive lam = 1):
      Reg_N <= 2*eps*N + 2*beta_N * sqrt(2 * N * d * log(1 + N*L^2/(d*lam)))  (capped by max(2*beta_N, Delta))
    """
    Delta = 1.0
    S = SL_rel
    L = 1.0
    D_N = d * math.log(1.0 + N * L ** 2 / (d * lam))
    beta_N = math.sqrt(lam) * S + eps_rel * math.sqrt(N) + sigma_rel * math.sqrt(D_N + 2.0 * math.log(1.0 / delta))
    reg = 2.0 * eps_rel * N + math.sqrt(N * max(4.0 * beta_N ** 2, Delta ** 2) * 2.0 * D_N)
    return reg / (N * Delta)


def phased_elim_finite_K_ratio(d, eps_rel, sigma_rel, K, N=8000, delta=0.05):
    """
    Phased Elimination with Kiefer-Wolfowitz G-optimal design (Lattimore-Szepesvari-Weisz 2020,
    Theorem 21.1 / Prop 4.2 of Lattimore & Szepesvari Bandit Algorithms) for FINITE action set |X|=K:
    With exact G-optimal design (g(pi) <= d), doubling phases l=0,1,...,L_ph:
      Reg_N <= C1 * sigma * sqrt(d * N * log(K * log2(N) / delta)) + C2 * eps * N * sqrt(d).
    Using the explicit constant from Lattimore & Szepesvari (2020) Ch. 22 (with exact KW support
    size d(d+1)/2 rounding overhead):
    In phase l of length m_l, with tolerance threshold 2^{-l}, each arm's estimation error is
    <= sigma * sqrt(2 * d * log(2 * K * L_ph / delta) / m_l) + eps * (1 + sqrt(d)).
    Let's compute the explicit clean upper bound (ignoring ceiling rounding of d(d+1)/2, which we report separately!):
      noise_part  = 4 * sigma * sqrt(2 * d * N * log(2 * K * ceil(log2 N) / delta))
      misspec_part = (2 + 4 * sqrt(d)) * eps * N   (exact LSW: 2*eps + 2*sqrt(d)*eps per active elimination step -> ~4*sqrt(d)*eps*N)
      overhead_part = (d * (d + 1) / 2) * ceil(log2(N)) * Delta  (rounding of KW design to integers!)
    Note: we return both without and with integer-rounding overhead!
    """
    L_ph = math.ceil(math.log2(N))
    noise = 4.0 * sigma_rel * math.sqrt(2.0 * d * N * math.log(2.0 * K * L_ph / delta))
    misspec = (2.0 + 4.0 * math.sqrt(d)) * eps_rel * N
    # Without rounding overhead (continuous/randomized KW) vs with deterministic rounding:
    return (noise + misspec) / N, (noise + misspec + 0.5 * d * (d + 1) * L_ph) / N


def minimax_lower_bound_ratio(d, eps_rel, sigma_rel, N=8000):
    """
    Information-theoretic lower bounds (as fraction of N * Delta):
    - Noise (continuous/hypercube, Dani-Hayes-Kakade 2008 / Lattimore & Szepesvari Thm 24.2):
      E[Reg_N] >= (1 / (8 * sqrt(2))) * sigma * d * sqrt(N)  (for d <= sqrt(N), Delta large enough;
      exact Bretagnolle-Huber constant on {-1,1}^d is exp(-1/2)/(4*sqrt(2)) ~ 0.107, or via Assouad ~ 1/(8*sqrt(2)) ~ 0.088)
      Using exact Assouad/Pinsker on hypercube: max_j KL = 2 N gamma^2 / (d sigma^2);
      optimal gamma gives E[Reg_N] >= (1 / (4 * sqrt(e))) * sigma * d * sqrt(N) * 0.5 ~ 0.0758 * sigma * d * sqrt(N)
      Wait: let's compute the EXACT Pinsker/Bretagnolle-Huber optimum!
      With delta_j = 2 * gamma / sqrt(d) (gap per coordinate), KL = N * delta_j^2 / (2 * sigma^2).
      By Bretagnolle-Huber, error prob >= (1/4) exp(-KL), so per-coordinate regret >= (N/2) * delta_j * (1/2) * exp(-N delta_j^2 / (2 sigma^2))
      Actually, for flipping theta_j in {-gamma, +gamma} with phi_j in {-1/sqrt(d), +1/sqrt(d)},
      each coordinate is played N times; regret when sign wrong is delta_j = 2*gamma/sqrt(d).
      E[Reg_N] >= d * (N/2) * delta_j * (1/2) * exp(-N * delta_j^2 / (2 * sigma^2))?
      Wait: KL between +gamma and -gamma is N * (delta_j)^2 / (2 * sigma^2) ONLY IF you observe each coordinate separately!
      Observing the sum R_t = sum_j phi_{t,j} theta_j + eta_t has:
      (R_+(x_t) - R_-(x_t))^2 = (2 * gamma / sqrt(d))^2 = delta_j^2!
      YES! Because flipping ONLY coordinate j changes the mean reward by EXACTLY +/- delta_j at every step!
      So KL(P_+, P_-) = N * delta_j^2 / (2 * sigma^2)!
      By Bretagnolle-Huber: P_+(N_j^- >= N/2) + P_-(N_j^+ >= N/2) >= (1/2) exp(-KL).
      Hence sum over 2^d hypercube corners gives:
      E[Reg_N] >= d * (N/2) * delta_j * (1/4) * exp(-N * delta_j^2 / (2 * sigma^2))
               = (d / 8) * N * delta_j * exp(-N * delta_j^2 / (2 * sigma^2)).
      Maximize x * exp(-x^2 / 2) at x = 1 => max is exp(-1/2) = 0.6065!
      Setting delta_j = sigma / sqrt(N) gives:
      E[Reg_N] >= (e^{-1/2} / 8) * sigma * d * sqrt(N) ≈ 0.0758 * sigma * d * sqrt(N)
      (valid whenever total range d * delta_j = d * sigma / sqrt(N) <= Delta, i.e. d <= sqrt(N) * Delta / sigma!).
    - Misspecification (LSW 2020 Thm F.1, k = 2*N arms):
      E[Reg_N] >= (1/2) * eps * N * max(1, sqrt((d - 1) / (8 * log(2 * N))))   (when Delta >= eps * sqrt((d-1)/(8 log(2N)))).
    """
    # Exact Bretagnolle-Huber hypercube lower bound:
    delta_j = min(sigma_rel / math.sqrt(N), 1.0 / d)
    lb_noise = (d / 8.0) * N * delta_j * math.exp(-N * delta_j ** 2 / (2.0 * sigma_rel ** 2)) / N if sigma_rel > 0 else 0.0
    # LSW misspecification lower bound:
    if eps_rel > 0:
        lsw_factor = math.sqrt(max(0.0, d - 1) / (8.0 * math.log(2.0 * N))) if d > 1 else 0.0
        lb_eps = 0.5 * eps_rel * max(1.0, lsw_factor)
        lb_eps = min(lb_eps, 0.5)  # capped by Delta/2
    else:
        lb_eps = 0.0
    return max(lb_noise, lb_eps), lb_noise, lb_eps


def main():
    N = 8000
    delta = 0.05
    print("=" * 92)
    print(f"PRACTICAL REGIME ANALYSIS: N = {N} episodes, delta = {delta}, normalized SL/Delta = 1.0")
    print("Values shown are Reg_N / (N * Delta) = guaranteed average per-episode regret as fraction of Delta.")
    print("(< 1.00 = non-vacuous; < 0.50 = informative; < 0.10 = practically strong)")
    print("=" * 92)

    for sigma_rel in [0.02, 0.03, 0.05]:
        print(f"\n--- Noise level: sigma / Delta = {sigma_rel:.2f} ---")
        header = f"{'d':>3} | {'eps=0 (ours)':>12} | {'eps=0 (textbk)':>14} | {'eps=1e-3':>9} | {'eps=5e-3':>9} | {'eps=1e-2':>9} | {'eps=2e-2':>9} | {'LB(eps=0)':>9}"
        print(header)
        print("-" * len(header))
        for d in [1, 2, 3, 5, 8, 10, 15, 20, 30]:
            r0, _ = sharpened_oful_bound_ratio(d, 0.0, sigma_rel, N=N, SL_rel=1.0, delta=delta)
            rt0 = textbook_oful_bound_ratio(d, 0.0, sigma_rel, N=N, SL_rel=1.0, delta=delta)
            r1e3, _ = sharpened_oful_bound_ratio(d, 1e-3, sigma_rel, N=N, SL_rel=1.0, delta=delta)
            r5e3, _ = sharpened_oful_bound_ratio(d, 5e-3, sigma_rel, N=N, SL_rel=1.0, delta=delta)
            r1e2, _ = sharpened_oful_bound_ratio(d, 1e-2, sigma_rel, N=N, SL_rel=1.0, delta=delta)
            r2e2, _ = sharpened_oful_bound_ratio(d, 2e-2, sigma_rel, N=N, SL_rel=1.0, delta=delta)
            lb0, _, _ = minimax_lower_bound_ratio(d, 0.0, sigma_rel, N=N)
            print(f"{d:3d} | {r0:12.3f} | {rt0:14.3f} | {r1e3:9.3f} | {r5e3:9.3f} | {r1e2:9.3f} | {r2e2:9.3f} | {lb0:9.3f}")

    # Find exact max d (for eps=0) and max eps/Delta (for each d) hitting thresholds 1.00, 0.50, 0.25, 0.10
    print("\n" + "=" * 92)
    print("EXACT THRESHOLD BOUNDARIES (Sharpened Misspecified OFUL, SL/Delta = 1.0, delta = 0.05)")
    print("=" * 92)
    for sigma_rel in [0.02, 0.03, 0.05]:
        print(f"\n  sigma / Delta = {sigma_rel:.2f}:")
        for thresh, label in [(1.0, "Non-vacuous (< 1.00 Delta)"),
                              (0.5, "Informative (< 0.50 Delta)"),
                              (0.25, "Useful      (< 0.25 Delta)"),
                              (0.10, "Strong      (< 0.10 Delta)")]:
            max_d = 0
            for d in range(1, 500):
                r, _ = sharpened_oful_bound_ratio(d, 0.0, sigma_rel, N=N, SL_rel=1.0, delta=delta)
                if r < thresh:
                    max_d = d
                else:
                    break
            # For d = 1, 2, 3, 5, 10 find max eps/Delta by bisection
            eps_strs = []
            for d_check in [1, 2, 3, 5, 10]:
                r0, _ = sharpened_oful_bound_ratio(d_check, 0.0, sigma_rel, N=N, SL_rel=1.0, delta=delta)
                if r0 >= thresh:
                    eps_strs.append(f"d={d_check}: none")
                else:
                    lo, hi = 0.0, 0.5
                    for _ in range(30):
                        mid = 0.5 * (lo + hi)
                        rm, _ = sharpened_oful_bound_ratio(d_check, mid, sigma_rel, N=N, SL_rel=1.0, delta=delta)
                        if rm < thresh:
                            lo = mid
                        else:
                            hi = mid
                    eps_strs.append(f"d={d_check}: {lo:.4f}")
            print(f"    {label}: max d (at eps=0) = {max_d:2d} | max eps/Delta: " + ", ".join(eps_strs))

    # Sensitivity to SL/Delta (1.0 vs 5.0 vs 10.0) and Finite-Action Phased Elimination (K=100, K=1000)
    print("\n" + "=" * 92)
    print("SENSITIVITY TO SL/Delta AND FINITE ACTION SET (K=100, K=1000 Phased Elimination)")
    print("=" * 92)
    for sigma_rel in [0.02, 0.05]:
        print(f"\n  sigma / Delta = {sigma_rel:.2f}, eps = 0:")
        print(f"  {'d':>3} | {'OFUL SL=1':>10} | {'OFUL SL=10':>10} | {'PE(K=100,rnd)':>13} | {'PE(K=100,det)':>13} | {'PE(K=1000,rnd)':>14} | {'Minimax LB':>10}")
        for d in [1, 2, 5, 10, 20, 50]:
            r1, _ = sharpened_oful_bound_ratio(d, 0.0, sigma_rel, N=N, SL_rel=1.0, delta=delta)
            r10, _ = sharpened_oful_bound_ratio(d, 0.0, sigma_rel, N=N, SL_rel=10.0, delta=delta)
            pe100_r, pe100_d = phased_elim_finite_K_ratio(d, 0.0, sigma_rel, K=100, N=N, delta=delta)
            pe1000_r, _ = phased_elim_finite_K_ratio(d, 0.0, sigma_rel, K=1000, N=N, delta=delta)
            lb, _, _ = minimax_lower_bound_ratio(d, 0.0, sigma_rel, N=N)
            print(f"  {d:3d} | {r1:10.3f} | {r10:10.3f} | {pe100_r:13.3f} | {pe100_d:13.3f} | {pe1000_r:14.3f} | {lb:10.3f}")

    # Pure misspecification (sigma=0) vs Noisy crossover at N=8000
    print("\n" + "=" * 92)
    print("COMPARISON WITH NOISELESS MISSPECIFIED REGIME (sigma=0, N=8000, SL/Delta=1.0)")
    print("=" * 92)
    for d in [1, 2, 5, 10, 20]:
        # Using OFUL with sigma=0 (exact eps*sqrt(t)) vs asymptotic 2(1+sqrt(d))*eps
        r_e3, _ = sharpened_oful_bound_ratio(d, 1e-3, 0.0, N=N, SL_rel=1.0, delta=delta)
        r_e2, _ = sharpened_oful_bound_ratio(d, 1e-2, 0.0, N=N, SL_rel=1.0, delta=delta)
        asym_e3 = 2.0 * (1.0 + math.sqrt(d)) * 1e-3
        asym_e2 = 2.0 * (1.0 + math.sqrt(d)) * 1e-2
        print(f"  d={d:2d} | eps=1e-3: OFUL-bnd={r_e3:.4f}, asymp={asym_e3:.4f} | eps=1e-2: OFUL-bnd={r_e2:.4f}, asymp={asym_e2:.4f}")


if __name__ == "__main__":
    main()
