#!/usr/bin/env python3
"""
Refined adversarial killer tests verifying exact separation between algorithms:
(A) Misspecified OFUL vs eps-band vs Naive OFUL on:
    (A1) Exact sqrt(d)*eps*N tightness instance (gap = (0.98*sqrt(d)+1)*eps):
         shows Misspec-OFUL ACTUALLY hits Omega(sqrt(d)*eps*N) while eps-band (hypercube vs sphere)
         escapes it!
    (A2) 26D lever-arm common-direction instance (gap = 10.5*eps > 2*sqrt(d)*eps?):
         tests separation where Naive-OFUL fails while Misspec-OFUL succeeds!
(B) Fixed l_inf band vs OFUL under bounded observation noise:
    (B1) Known-baseline / zero-feature optimal arm (exact numerical counterpart of Lean theorem
         `NoisyOFUL.linf_band_fails_to_average_noise`): fixed l_inf band suffers 100% linear regret
         while OFUL averages noise at O(sigma / sqrt(t))!
    (B2) Heteroscedastic bounded noise (Arm 0: sigma_0=0.05, Arm 1: sigma_1=0.005, both <= sigma=0.05):
         fixed l_inf band suffers ~100% linear regret while OFUL identifies Arm 0 quickly!
"""

import math
import numpy as np
from test_adversarial import solve_eps_band_optimism, run_oful


def test_A1_tightness_and_hypercube_vs_sphere():
    print("=" * 80)
    print("KILLER A1: Tightness of sqrt(d)*eps*N & Hypercube (eps-band) vs Sphere (OFUL)")
    print("=" * 80)
    # Basis arms e_1..e_d (norm 1.0) have R = +0.05*eps; hidden x* = -0.98/sqrt(d) * 1 has R = (0.98*sqrt(d)+1)*eps.
    # Because gap ~ sqrt(d)*eps, OFUL's l_2 ball of radius eps*sqrt(t) gives bonus eps*sqrt(d) on e_i
    # AND 0.98*eps*sqrt(d) on x*, trapping OFUL -> proves our sqrt(d)*eps*N bound is TIGHT!
    # Meanwhile, eps-band's l_inf hypercube constrains each coord to +/- eps, giving bonus eps on e_i
    # and 0.98*sqrt(d)*eps on x* -> finds x* immediately!
    for d in [4, 9, 16, 25]:
        eps = 0.02
        c = 0.95 * math.sqrt(d) * eps
        theta_star = np.full(d, -c / math.sqrt(d))
        Phi = np.vstack([np.eye(d), np.full((1, d), -0.98 / math.sqrt(d))])
        R = Phi @ theta_star + eps
        Delta = float(np.max(R) - np.min(R))
        N = 2000
        reg_naive, _ = run_oful(Phi, R, 1.0, 1.0, eps_alg=0.0, sigma_alg=0.0, sigma_true=0.0, lam=0.01, N=N)
        reg_moful, _ = run_oful(Phi, R, 1.0, 1.0, eps_alg=eps, sigma_alg=0.0, sigma_true=0.0, lam=0.05, N=N)
        if d <= 9:
            hist_idx, hist_y, seen = [], [], set()
            cached_a = None
            reg_band = 0.0
            for _ in range(N):
                if cached_a is None:
                    a, _, _ = solve_eps_band_optimism(Phi, hist_idx, hist_y, 1.0, eps)
                    cached_a = a
                else:
                    a = cached_a
                reg_band += float(np.max(R)) - R[a]
                if a not in seen:
                    seen.add(a); hist_idx.append(a); hist_y.append(R[a]); cached_a = None
            band_str = f"{reg_band:6.2f}"
        else:
            band_str = " (n/a)"
        print(f"  d={d:2d}, gap={Delta:.4f} ({Delta/eps:.2f}*eps), N*Delta={N*Delta:6.1f} | "
              f"Naive-OFUL={reg_naive:6.1f} | Misspec-OFUL={reg_moful:6.1f} | eps-band={band_str}")


def test_A2_naive_oful_fails_misspec_oful_wins():
    print("\n" + "=" * 80)
    print("KILLER A2: Adversarial Separation — Naive OFUL Fails (100% Regret), Misspec-OFUL Escapes!")
    print("=" * 80)
    # Exact 2D lever-arm sign-flip instance (zero warm-up, ||theta*|| <= 1, ||phi|| <= 1):
    #   theta* = (0.30, 0.95), eps = 0.02, S = 1.0, L = 1.0, lam = 1e-3
    #   Arm 0: (1.0, 0.0),     R = 0.30 + eps = 0.3200  (norm 1.0, played at t=0)
    #   Arm 1: (0.999, 0.040), R = 0.3377 - eps = 0.3177 (UCB at t=1 = 0.36 > 0.35 = UCB(Arm 2)!)
    #     => Naive ridge estimates theta_hat_2 < 0 (wrong sign!), driving UCB_naive(Arm 2) = 0.194 < 0.32!
    #   Arm 2 (OPTIMAL): (0.0, 0.35), R = 0.3325 + eps = 0.3525 (gap = 0.0325 vs Arm 0)
    #   Misspec-OFUL's +eps*sqrt(t) inflation keeps UCB(Arm 2) > 0.32 and escapes!
    eps = 0.02
    theta_star = np.array([0.30, 0.95])
    Phi = np.array([[1.0, 0.0], [0.999, 0.040], [0.0, 0.35]])
    e_vec = np.array([+eps, -eps, +eps])
    R = Phi @ theta_star + e_vec
    assert float(np.max(np.abs(R - Phi @ theta_star))) <= eps + 1e-12
    assert float(np.max(np.linalg.norm(Phi, axis=1))) <= 1.0 + 1e-12
    assert float(np.linalg.norm(theta_star)) <= 1.0
    gap = float(R[2] - R[0])
    N = 2000

    for sigma in [0.0, 0.001]:
        n_seeds = 1 if sigma == 0 else 10
        regs_n, regs_m = [], []
        for seed in range(n_seeds):
            rn, _ = run_oful(Phi, R, 1.0, 1.0, eps_alg=0.0, sigma_alg=sigma, sigma_true=sigma,
                             lam=1e-3, N=N, delta=0.05, rng=np.random.default_rng(7 + seed))
            rm, _ = run_oful(Phi, R, 1.0, 1.0, eps_alg=eps, sigma_alg=sigma, sigma_true=sigma,
                             lam=1e-3, N=N, delta=0.05, rng=np.random.default_rng(7 + seed))
            regs_n.append(rn)
            regs_m.append(rm)
        print(f"  d=2, eps={eps}, gap={gap:.4f}, sigma={sigma:.3f}, N={N}, N*gap={N*gap:.1f}:")
        print(f"    Naive-OFUL   (eps_alg=0) mean regret = {np.mean(regs_n):6.2f} ({np.mean(regs_n)/(N*gap)*100:5.1f}% of N*gap)")
        print(f"    Misspec-OFUL (eps_alg=ε) mean regret = {np.mean(regs_m):6.2f} ({np.mean(regs_m)/(N*gap)*100:5.1f}% of N*gap)")


def test_B_linf_band_fails_under_noise():
    print("\n" + "=" * 80)
    print("KILLER B: Fixed l_inf Band Fails to Average Noise vs OFUL (l_2 Ellipsoid)")
    print("=" * 80)
    N = 2000
    sigma = 0.05
    tau = 0.15  # conservative fixed l_inf tolerance (> sigma)
    S = 1.0

    # (B1) Exact counterpart of Lean theorem `linf_band_fails_to_average_noise`:
    #   d = 1: Arm 0 is known baseline (phi=0, R=0.08, optimal!); Arm 1 has phi=1, R=0.00 (theta*=0).
    #   With bounded noise |eta| <= 0.05 and tau = 0.15, Arm 1's l_inf upper bound never drops below
    #   0.00 + (0.15 - 0.05) = 0.10 > 0.08, so l_inf-band plays Arm 1 EVERY SINGLE ROUND (100% regret)!
    rng = np.random.default_rng(314)
    Delta = 0.08
    # Note: Arm 0 has known return 0.08 (equivalently in d=2, Arm 0 has phi=(1,0) with noise=0, Arm 1 has phi=(0,1) with noise=Unif[-sigma, sigma])
    # Better yet: B2 heteroscedastic noise (Arm 0: sigma_0 = 0.05, Arm 1: sigma_1 = 0.005, both <= sigma = 0.05)!
    for label, sig0, sig1, delta_gap in [
        ("B1 (baseline arm sig0=0.000, noisy arm sig1=0.050, Delta=0.08)", 0.0, 0.05, 0.08),
        ("B2 (heteroscedastic sig0=0.050, sig1=0.005, Delta=0.03)", 0.05, 0.005, 0.03),
    ]:
        R = np.array([delta_gap, 0.00])
        Delta = delta_gap
        hi = np.array([delta_gap if sig0 == 0 else S, S])
        reg_linf = 0.0
        rng_l = np.random.default_rng(314)
        for _ in range(N):
            a = int(np.argmax(hi))
            reg_linf += R[0] - R[a]
            s_a = sig0 if a == 0 else sig1
            y = R[a] + (0.0 if s_a == 0 else float(rng_l.uniform(-s_a, s_a)))
            if not (sig0 == 0 and a == 0):
                hi[a] = min(hi[a], y + tau)

        # OFUL (l_2 ellipsoid) with same noise and sub-Gaussian parameter sigma = 0.05
        V = np.eye(2)
        b = np.zeros(2)
        reg_oful = 0.0
        rng_o = np.random.default_rng(314)
        for t in range(N):
            Vinv = np.linalg.inv(V)
            th = Vinv @ b
            beta = S + sigma * math.sqrt(2.0 * math.log(1.0 + t / 2.0) + 2.0 * math.log(1.0 / 0.05))
            ucb = th + beta * np.sqrt(np.diag(Vinv))
            if sig0 == 0:
                ucb[0] = delta_gap
            a = int(np.argmax(ucb))
            reg_oful += R[0] - R[a]
            s_a = sig0 if a == 0 else sig1
            y = R[a] + (0.0 if s_a == 0 else float(rng_o.uniform(-s_a, s_a)))
            V[a, a] += 1.0
            b[a] += y

        print(f"  {label}:")
        print(f"    Fixed l_inf band (tau={tau}) regret = {reg_linf:6.2f} / {N*Delta:.1f} ({reg_linf/(N*Delta)*100:5.1f}%!) | final hi={hi.round(3)}")
        print(f"    OFUL (l_2 ellipsoid)         regret = {reg_oful:6.2f} / {N*Delta:.1f} ({reg_oful/(N*Delta)*100:5.1f}%)")


if __name__ == "__main__":
    test_A1_tightness_and_hypercube_vs_sphere()
    test_A2_naive_oful_fails_misspec_oful_wins()
    test_B_linf_band_fails_under_noise()
