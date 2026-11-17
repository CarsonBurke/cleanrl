"""One-off generator: derives meta_target_control_v1 (v9 without meta-learning) from v9 (kept for provenance)."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


def cut(start, end, b=""):
    """Replace from the unique `start` up to (not including) the unique `end`."""
    global s
    assert s.count(start) == 1 and s.count(end) == 1, (start[:60], end[:60])
    i, j = s.index(start), s.index(end)
    assert i < j
    s = s[:i] + b + s[j:]


rep("# Meta-target v9: v7 with the student's", """# Meta-target control v1: v9 without meta-learning. Same student (one Gauss-Newton step realizing per-action, per-dim
# target log-ratios by CG), same critic, same target form as v9's odd teacher, but the target is a fixed rule:
# y_id = c * A_i, A the batch-standardized GAE advantage, broadcast over action dims (odd in the evidence, no common
# mode). --rule-step fixed keeps c = --rule-coef (0.15 matches the advantage-aligned slope v9 odd's teacher learned:
# credit rms ~0.18 x credit-advantage corr ~0.7); --rule-step kl adapts c x1.5 / /1.5 toward a per-update KL target,
# the V-MPO-style step control with nothing learned. Question: how much of v9 odd's 4998 (8M) is the teacher, and how
# much is the realization of an advantage-proportional log-ratio target?
#
# v9 header follows.
# Meta-target v9: v7 with the student's""")
cut("    # Rule\n", "    # Execution\n", '''    # Rule (fixed, no meta-learning)
    rule_step: Literal["fixed", "kl"] = "fixed"
    """fixed: c stays at rule_coef; kl: c adapts x1.5 / /1.5 per rollout toward rule_target_kl"""
    rule_coef: float = 0.15
    """target per-dim log-ratio per unit of standardized advantage (initial value under rule_step kl)"""
    rule_target_kl: float = 0.002
    """kl: per-update KL(pi_old || pi_new) that c adapts toward"""

''')
cut("def natural_score(", "class Critic(nn.Module):")
cut("def surrogate(", "def tangent_step(")
rep("from cleanrl.shared.linear_scan import reverse_linear_scan\n", "")
rep('''    if args.meta_splits < 2 or args.num_envs % args.meta_splits:
        raise ValueError("meta_splits must be at least 2 and divide num_envs")
''', "")
cut("        meta = MetaTarget(", "        critic_optimizer = optim.Adam(",
    "        coef = torch.tensor(args.rule_coef, device=device)\n")
rep("        memory = torch.zeros(1, args.lifetime_hidden, device=device)\n", "")
rep("        meta_steps = 0\n", "")
cut('            with timer.span("meta"):\n', '            with timer.span("update"):\n')
rep('''                with torch.no_grad():
                    credit, memory, info = meta(data, memory, progress, evidence_odd_fraction=True)''',
    '''                with torch.no_grad():
                    old_native = dim_logp + log_action_scale  # per-dim log-likelihood on the native [0, 1] scale
                    credit = coef * adv[..., None].expand_as(dim_logp)''')
rep('''                        "rule/log_step": (info["scale"] / args.output_scale).log().reshape(()),
''', '''                        "rule/coef": coef.clone(),
''')
rep('''                        "rule/evidence_odd_fraction": info.get("evidence_odd_fraction",
                                                               torch.ones((), device=device)),
                        "rule/memory_rms": memory.square().mean().sqrt(),
                    })
''', '''                    })
                    if args.rule_step == "kl":  # V-MPO-style step control, on device: no meta-learning
                        kl = named["update/kl_old_new"]
                        coef = torch.where(kl > 1.5 * args.rule_target_kl, coef / 1.5,
                                           torch.where(kl < args.rule_target_kl / 1.5, coef * 1.5, coef))
''')
rep('''            writer.add_scalar("meta/meta_steps", meta_steps, global_step)
''', "")
cut("        if args.teacher_save:\n", "    finally:\n")
rep('''                data = {"logits": logits, "native": native, "advantages": adv, "raw_advantages": raw_adv,
                        "deltas": deltas, "values": values, "next_values": next_values, "rewards": batch.rewards,
                        "terminations": batch.terminations, "truncations": batch.truncations,
                        "dim_logp": dim_logp}
''', "")
rep("            progress = torch.tensor((iteration - 1) / args.num_iterations, device=device)\n", "")
rep('''                next_values = torch.cat((values[1:], tail_value[None]))
                next_values = torch.where(batch.truncations.bool(), truncation_values, next_values)
                deltas = batch.rewards + args.gamma * (1.0 - batch.terminations) * next_values - values
''', "")
rep('"""lambda of the advantage the rule reads and the meta-objective uses"""', '"""GAE lambda of the advantage the rule reads"""')
rep('"""conjugate-gradient iterations of the student\'s Gauss-Newton solve, all differentiated by the meta-gradient"""',
    '"""conjugate-gradient iterations of the student\'s Gauss-Newton solve"""')
rep("                        # does the teacher\'s credit follow the evidence?\n", "")
open(dst, "w").write(s)
