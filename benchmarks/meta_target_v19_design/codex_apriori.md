I would first build **larger-batch students with a freely scaled, regularized PG update**, then add occasional long meta-gradient windows. The strongest evidence points to unreliable update directions; increasing their magnitude cannot repair them.

1. **Improve each student’s evidence.** Use two independent students, each with 32 environments × 256 steps: 8192 samples per update, preserving the total 64 environments. Keep their data separate. The measured large-batch advantage makes this my highest-confidence intervention, although the different PPO implementation prevents attributing the entire gap to batch size. Compare at matched student environment steps and wall time; keep lifetime budgets defined in environment steps.

2. **Let return determine update size; give it better geometry.** [V18](/home/marvin/Documents/repositories/cleanrl/cleanrl/meta_target/ppo_continuous_action_meta_target_v18.py:599) combines an undamped sampled-score solve with compulsory KL expenditure. That can amplify poorly estimated directions and force movement when evidence is weak.

   Retain teacher-generated per-action credits, forming `g = mean(credit × policy score)`. Realize them through:

   `update = scale × solve(Fisher + damping × I, g)`

   Use the **analytic conditional Beta Fisher**, averaged over observed states, rather than sampled action-score outer products. This removes action-sampling noise from the curvature estimate, though state-sampling noise remains. Let the teacher learn scale and damping from return, with no KL normalization or fixed step ceiling.

   Give it state features, gradient agreement across independent trajectory groups, recent realized KL, policy concentration, and learning history. These expose whether evidence supports movement and where uncertainty is high. A first-order PG direction alone cannot identify an optimal finite distance. Learned credits determine direction; curvature, uncertainty, and meta-learned scale determine distance. My hypothesis is that this will outperform simply freeing the existing magnitude head.

3. **Provide actual delayed credit.** Mix ordinary 20-update windows with occasional checkpointed 128–256-update windows, holding teacher parameters fixed within each window. Backpropagate fresh student-return gradients through both student parameters and teacher memory. This lets useful representations receive credit after their initial cost. Longer windows reduce teacher-update frequency and may produce unstable derivatives; checkpointing saves memory, not computation.

   Crucially, differentiating through stored, detached rollouts still misses how earlier updates change subsequent training-data distributions. For exploration credit, add causal likelihood-ratio terms for **student actions**, weighted by subsequent measured student return, with history-conditioned baselines. These are analytic sampling gradients, not teacher perturbations. Their variance could defeat the proposal under this budget—a documented [meta-gradient difficulty](https://arxiv.org/abs/2209.11303).

   Make the objective explicitly expected raw episodic return at the chosen student training budget. Remove outer entropy and output-centering penalties; use the meta-critic for variance reduction. V18 currently grades normalized rewards and includes both penalties. For unbiased episodic grading, use completed-return targets; GAE introduces estimator bias.

4. **Run the cheapest discriminating sequence.**

   - Fixed rule: 2048 versus 8192 samples, otherwise matched. Does late performance recover?
   - Teacher versus fixed rule at 8192. Does its advantage persist?
   - Existing realization versus analytic Fisher with learned scale/damping. Does held-out improvement track update size?
   - Short versus mixed long windows, then add sampling corrections separately, matching wall time.

I would build the batch ablation first, followed by the new realization. The current evidence supports noisy estimation and short meta-credit as bottlenecks; it does not yet establish insufficient exploration as the dominant problem.