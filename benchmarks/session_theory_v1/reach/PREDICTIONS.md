Written before running reach.py. Per-step perturbation size s is identical in all three arms.

1. "feature" noise (one draw per rollout, read through the policy's own features) spreads returns more than "iid" noise.
2. "constant" noise (one draw per rollout, same push every step) spreads returns less than "feature" at small s.
3. For "feature", return is repeatable: the same draw scored on a second, fresh rollout correlates with the first.
4. Useful reach: draws ranked in the top 10% on rollout A beat the unperturbed policy on rollout B.

Against the theory: 1 or 3 fails. If 4 fails, coherent exploration reaches different behavior but not better behavior here.
