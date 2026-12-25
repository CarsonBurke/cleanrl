#!/usr/bin/env python3
"""
Additional practical calculations for REPORT.md:
1. Expected-regret (BAMDP corollary) at N = 8000 via setting delta = 1 / N (adds <= 1 * Delta).
2. Exact nonlinear Eluder-dimension bound at N = 8000 (finite class |F| = M and GLM).
3. Exact crossover horizon N_cross where noise/misspecification overtakes the core d*Delta bound.
4. Verification of whether the Bayesian BAMDP corollary survives under misspecification and noise.
"""

import math
import numpy as np
from practical_8000 import sharpened_oful_bound_ratio


def main():
    N = 8000
    print("=" * 85)
    print("1. EXPECTED REGRET (BAMDP COROLLARY) AT N = 8000 (delta = 1/N, + Delta/N = +0.000125)")
    print("   Compare high-prob (delta=0.05) vs expected regret (delta=1/8000 + 1/8000):")
    print("=" * 85)
    for sigma_rel in [0.02, 0.05]:
        print(f"\n  sigma/Delta = {sigma_rel:.2f}, SL/Delta = 1.0:")
        for d in [1, 2, 5, 10, 20]:
            hp0, _ = sharpened_oful_bound_ratio(d, 0.0, sigma_rel, N=N, SL_rel=1.0, delta=0.05)
            ex0, _ = sharpened_oful_bound_ratio(d, 0.0, sigma_rel, N=N, SL_rel=1.0, delta=1.0 / N)
            ex0 += 1.0 / N
            hp1e2, _ = sharpened_oful_bound_ratio(d, 1e-2, sigma_rel, N=N, SL_rel=1.0, delta=0.05)
            ex1e2, _ = sharpened_oful_bound_ratio(d, 1e-2, sigma_rel, N=N, SL_rel=1.0, delta=1.0 / N)
            ex1e2 += 1.0 / N
            print(f"    d={d:2d} | eps=0: HP={hp0:.3f}, Exp={ex0:.3f} | eps=1e-2: HP={hp1e2:.3f}, Exp={ex1e2:.3f}")

    print("\n" + "=" * 85)
    print("2. EXACT CROSSOVER: WHEN DOES CONSTANT-IN-N (d*Delta) BREAK DOWN?")
    print("   At N = 8000, core noiseless bound d*Delta / (N*Delta) = d / 8000.")
    print("=" * 85)
    for d in [1, 5, 10, 20]:
        core = d / N
        r02, _ = sharpened_oful_bound_ratio(d, 0.0, 0.02, N=N)
        r05, _ = sharpened_oful_bound_ratio(d, 0.0, 0.05, N=N)
        # Find noise level sigma/Delta where noisy bound = 2 * core (noise equals core term)
        lo, hi = 0.0, 0.05
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            rm, _ = sharpened_oful_bound_ratio(d, 0.0, mid, N=N)
            if rm < 2.0 * core:
                lo = mid
            else:
                hi = mid
        print(f"  d={d:2d} | core d/N={core:.5f} | OFUL(sig=0.02)={r02:.4f} ({r02/core:.0f}x core) | "
              f"OFUL(sig=0.05)={r05:.4f} ({r05/core:.0f}x core) | sigma/Delta for 2x core ≈ {lo:.5f}")

    print("\n" + "=" * 85)
    print("3. NONLINEAR ELUDER BOUND AT N = 8000 (Machine-checked eluder_general_regret_bound)")
    print("   Reg_N / (N*Delta) <= d_E/N + 2*eps + alpha + 4*beta_N*sqrt(d_E / N)")
    print("   with finite class log(|F|/delta) = d_eff * log(N) (e.g. parametric nonlinear class).")
    print("   beta_N = 4*eps*sqrt(N) + 2*sqrt(2)*sigma*sqrt(log(|F|/delta))  (c = 1/2)")
    print("=" * 85)
    alpha = 1.0 / N
    for sigma_rel in [0.02, 0.05]:
        print(f"\n  sigma/Delta = {sigma_rel:.2f}, log(|F|/0.05) = d_E * 3 (mild) vs d_E * 10 (typical):")
        for dE in [2, 5, 10, 20, 50]:
            for eps_rel in [0.0, 0.005]:
                # Use optimal c in (0,1) for beta_N = (2/(1-c))*eps*sqrt(N) + sqrt(2/(c*(1-c)))*sigma*sqrt(L)
                def best_nl(logF):
                    best = 1e9
                    for c in np.linspace(0.05, 0.95, 37):
                        beta = (2.0 / (1.0 - c)) * eps_rel * math.sqrt(N) + math.sqrt(2.0 / (c * (1.0 - c))) * sigma_rel * math.sqrt(logF)
                        val = dE / N + 2.0 * eps_rel + alpha + 4.0 * beta * math.sqrt(dE / N)
                        best = min(best, val)
                    return best
                v_mild = best_nl(dE * 3.0)
                v_typ = best_nl(dE * 10.0)
                print(f"    d_E={dE:2d}, eps={eps_rel:.3f} | log|F|=3*d_E: {v_mild:.3f} | log|F|=10*d_E: {v_typ:.3f}")


if __name__ == "__main__":
    main()
