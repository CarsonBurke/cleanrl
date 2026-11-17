"""One-off generator: derives meta_target_control_v2 (control_v1 with an Adam student) from control_v1."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


def cut(start, end, b=""):
    global s
    assert s.count(start) == 1 and s.count(end) == 1, (start[:60], end[:60])
    i, j = s.index(start), s.index(end)
    assert i < j
    s = s[:i] + b + s[j:]


rep("# Meta-target control v1: v9 without meta-learning.", """# Meta-target control v2: control v1 with the student's Gauss-Newton CG solve replaced by ordinary Adam on the same
# regression mean_i sum_d (log pi_d(a_i) - log pi_old,d(a_i) - y_id)^2: persistent moments across rollouts,
# --update-epochs full-batch steps per rollout, gradient-norm clip, nGPT renormalization after each step. With y = c A
# the GN solve is a truncated natural-gradient step, so control v1 confounds the rule with an NPG optimizer; the GN
# solve existed only because the meta-gradient needed a credit-independent, differentiable student, which a control
# does not. Question: does the log-ratio-regression rule need GN, or does it carry over to Adam (and so to LLM RL)?
#
# control v1 header follows.
# Meta-target control v1: v9 without meta-learning.""")
cut("    # Actor: realizes the rule's credit by one Gauss-Newton solve per rollout\n", "    max_grad_norm: float = 0.5\n",
    '''    # Actor: realizes the rule's credit by Adam on the likelihood regression
    actor_learning_rate: float = 0.0024
    """Adam learning rate of the actor (the sepclip control's)"""
    update_epochs: int = 10
    """full-batch Adam steps on the regression per rollout"""
''')
cut("def tangent_step(", "def validate_args(")
rep("from torch.func import functional_call, jvp, vjp\n", "")
rep("        params = {name: p.detach().clone() for name, p in actor.named_parameters()}\n",
    "        actor_optimizer = optim.Adam(actor.parameters(), lr=args.actor_learning_rate, eps=1e-5, fused=True)\n")
rep('''                with torch.no_grad():
                    old_native = dim_logp + log_action_scale  # per-dim log-likelihood on the native [0, 1] scale
                    credit = coef * adv[..., None].expand_as(dim_logp)
                    params, cg_residual = realize(actor, params, obs, native, old_native, credit,
                                                  args.student_cg_iterations, args.student_damping)
                    for name, parameter in actor.named_parameters():
                        parameter.copy_(params[name])
''', '''                old_native = dim_logp + log_action_scale  # per-dim log-likelihood on the native [0, 1] scale
                credit = coef * adv[..., None].expand_as(dim_logp)
                distil_losses = []
                for _ in range(args.update_epochs):
                    alpha, beta = beta_parameters(actor(obs))
                    logp = Beta(alpha, beta, validate_args=False).log_prob(native)
                    loss = (logp - old_native - credit).square().sum(-1).mean()
                    actor_optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm, foreach=True)
                    actor_optimizer.step()
                    normalize_module(actor)
                    distil_losses.append(loss.detach())
                with torch.no_grad():
''')
rep('''                        "update/cg_residual": cg_residual,
''', '''                        "update/distil_reduction": distil_losses[0] - distil_losses[-1],
''')
rep('''    if min(args.num_envs, args.num_steps, args.student_cg_iterations, args.critic_epochs) <= 0:
        raise ValueError("environment, rollout, iteration and epoch counts must be positive")
    if args.student_damping < 0:
        raise ValueError("student_damping must be nonnegative")
''', '''    if min(args.num_envs, args.num_steps, args.update_epochs, args.critic_epochs) <= 0:
        raise ValueError("environment, rollout and epoch counts must be positive")
''')
open(dst, "w").write(s)
