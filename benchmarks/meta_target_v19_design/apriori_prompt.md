You are an expert ML researcher. Work from first principles. This is a read-only design task: do not run training or GPU jobs, and do not modify files except your own output. Codebase: /home/marvin/Documents/repositories/cleanrl. The current system is cleanrl/meta_target/ppo_continuous_action_meta_target_v18.py. Read it (header, Args, teacher, student realization, meta-objective) to understand what exists, but do not treat its design choices as correct.

GOAL: maximize the HalfCheetah-v4 return reached by students trained with a meta-learned update rule. The rule is a "teacher" network that outputs per-action targets/credits that a PG-style student follows, trained by meta-gradients in the style of DiscoRL (Oh et al., Nature 2025).

HARD CONSTRAINTS from the project owner:
- Pure meta-RL with minimal hand design. The meta-objective must be the true return of the students.
- No evolution strategies or random-perturbation gradient estimators for the teacher, and no BMG / bootstrapped-target meta-gradients.
- The owner dislikes a fixed per-update step-size limit. Ideally the update should "move only what is most optimal, like normal PG".
- Compute is limited: one GPU, runs of about 30-40 minutes, about 50k env steps/s for the population.

FACTS (measured):
- Population: 8 students, each with 8 envs x 256 steps = 2048 samples per update.
- Lifetimes are 1M/2M/4M/8M steps, sampled uniformly. The meta-gradient backprops through disjoint 20-update windows. Rollout data is not differentiated through.
- The meta-loss is the policy gradient at the window-end student on its own fresh rollout, with advantages from a per-student meta-critic.
- With the step rescaled to a fixed predicted KL of 0.002 per update:
  - the teacher beats a fixed rule (credit = c*advantage, same KL) by about 800 at student age 490 updates;
  - the gain fades to about 0 by age 1500-2000 updates;
  - students plateau around 5-6k.
- A single PPO-like student with 16384 samples per update at the same KL reaches about 9.8k by 50M steps and 9k at 1953 updates. At 2048 samples per update the population fixed rule reaches 5.2k at 1953 updates.
- When the teacher controlled step magnitude freely, the requested per-update KL rose about 40x over meta-training (0.0005 -> 0.02+). Returns did not improve beyond the fixed-step version.

TASK: from first principles, propose the design you believe would most improve the students' performance under these constraints. Address at least:
- what should determine the size and shape of each student update;
- how the teacher can get useful credit for effects that play out over hundreds of updates;
- what most limits the students now;
- what you would build first, and why.
Be concrete and ambitious. Be honest about uncertainty. Give the cheapest discriminating experiments. Under 600 words.
