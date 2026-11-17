"""One-off generator: derives meta_target_v9 from v7 (kept for provenance).

python benchmarks/meta_target_v9/make_v9.py cleanrl/meta_target/ppo_continuous_action_meta_target_v7.py \
    cleanrl/meta_target/ppo_continuous_action_meta_target_v9.py
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep("# Meta-target v7: v6 with a student preconditioner", """# Meta-target v9: v7 with the student's regression solved by Gauss-Newton instead of 10 Adam steps. Measured
# (benchmarks/meta_target_v9/calibrate.py): v7's probe preconditioner is ~sqrt(N) too large, the regression loss rose
# 14x over the 10 steps, and even a correctly calibrated diagonal Adam either realized 28% of an achievable target or
# overshot it, depending on lr. The step the held-out objective graded was the optimizer's, not the credit's. v9
# linearizes log pi_d(a_i | normalize(params + delta)) at delta = 0 and solves the same regression
# mean_i sum_d (J delta - r)^2 by --student-cg-iterations of conjugate gradient (CGLS) from delta = 0, a minimum-norm
# step in the normalized manifold's tangent space; it is exactly homogeneous in the credit. Hypothesis: with the
# step realized faithfully, the held-out objective's preference over step size reflects the credit, not optimizer
# overshoot. Logged: update/realized_fraction, update/residual_ratio, update/cg_residual.
#
# v7 header follows.
# Meta-target v7: v6 with a student preconditioner""")
rep("from torch.func import functional_call\n", "from torch.func import functional_call, jvp, vjp\n")
rep('''    # Actor: distils the rule's targets
    actor_learning_rate: float = 0.0024
    """Adam learning rate of the actor (constant: any schedule is the rule's to learn)"""
    update_epochs: int = 10
    """full-batch Adam steps on KL(target || pi) per rollout, all differentiated by the meta-gradient"""
    max_grad_norm: float = 0.5
    """global gradient-norm clip of each actor step (differentiable)"""
''', '''    # Actor: realizes the rule's credit by one Gauss-Newton solve per rollout
    student_cg_iterations: int = 10
    """conjugate-gradient iterations of the student's Gauss-Newton solve, all differentiated by the meta-gradient"""
    student_damping: float = 0.0
    """Tikhonov damping of the solve, per sample: adds damping * ||delta||^2 to mean_i sum_d (J delta - r)^2"""
    max_grad_norm: float = 0.5
    """global gradient-norm clip of each critic step"""
''')
start = s.index("class StudentAdam:")
end = s.index("def surrogate(")
assert s.count("class StudentAdam:") == 1
s = s[:start] + s[end:]
start = s.index("def distil(")
end = s.index("def validate_args(")
s = s[:start] + '''def tangent_step(actor, params, obs, native, old_native, credit, iterations, damping=0.0):
    """The student's step, before renormalization: one Gauss-Newton step on the per-sample likelihood regression
    mean_i sum_d (f_id(delta) - old_id - y_id)^2 + damping ||delta||^2, f(delta) = log pi_d(a_i | normalize(params +
    delta)), linearized at delta = 0 and solved by `iterations` steps of CGLS from delta = 0, i.e. CG on the normal
    equations (J^T J / N + damping I) delta = J^T r / N, N samples, r = y - (f(0) - old).

    Composing with normalize_parameters puts the solve in the normalized manifold's tangent space: radial directions
    are J's null space and CG from 0 never leaves range(J^T), so with enough iterations it is the minimum-norm
    least-squares step. No outer re-linearization: the trust region keeps the credit's log-ratios small, where the
    linear model holds (update/residual_ratio reports when it does not), and a single linear solve keeps the step
    exactly homogeneous in the credit. damping is in the units of the per-sample regression so it does not depend
    on the batch size; it defaults to 0 because stopping CG after a few iterations already confines the step to the
    dominant curvature directions, the spectral regularization damping would add.

    J depends only on params (constants for the meta-gradient); the CG iterates are functions of the credit, and
    every op is differentiable in it. Returns delta (a dict like params) and the final normal-equation residual
    norm relative to the initial."""
    base = {name: value.detach() for name, value in params.items()}
    names, sizes = list(base), [value.numel() for value in base.values()]

    def moved(vector):
        return normalize_parameters({name: base[name] + chunk.view_as(base[name])
                                     for name, chunk in zip(names, vector.split(sizes))})

    def logp(vector):
        alpha, beta = beta_parameters(functional_call(actor, moved(vector), (obs,)))
        return Beta(alpha, beta, validate_args=False).log_prob(native)

    zero = torch.zeros(sum(sizes), dtype=credit.dtype, device=credit.device)
    current, pullback = vjp(logp, zero)
    count = native[..., 0].numel()
    tiny = torch.finfo(credit.dtype).tiny  # 0 / tiny = 0: a zero credit is a zero step, not 0 / 0

    def adjoint(residual):  # J^T u / N
        return pullback(residual)[0] / count

    residual = credit - (current.detach() - old_native)
    delta = torch.zeros_like(zero)
    gradient = adjoint(residual)
    direction, gamma = gradient, gradient.square().sum()
    initial = gamma
    for _ in range(iterations):
        image = jvp(logp, (zero,), (direction,))[1]  # J p
        step = gamma / (image.square().sum() / count + damping * direction.square().sum()).clamp_min(tiny)
        delta = delta + step * direction
        residual = residual - step * image
        gradient = adjoint(residual) - damping * delta
        new_gamma = gradient.square().sum()
        direction = gradient + new_gamma / gamma.clamp_min(tiny) * direction
        gamma = new_gamma
    delta = {name: chunk.view_as(base[name]) for name, chunk in zip(names, delta.split(sizes))}
    return delta, (gamma / initial.clamp_min(tiny)).sqrt().detach()


def realize(actor, params, obs, native, old_native, credit, iterations, damping=0.0):
    """The student's update: normalize_parameters(params + tangent_step(...)) and the relative CG residual.
    Differentiable in the credit; call under torch.no_grad() for the real update."""
    delta, cg_residual = tangent_step(actor, params, obs, native, old_native, credit, iterations, damping)
    return normalize_parameters({name: value.detach() + delta[name] for name, value in params.items()}), cg_residual


''' + s[end:]
rep('''    if min(args.num_envs, args.num_steps, args.update_epochs, args.critic_epochs) <= 0:
        raise ValueError("environment, rollout and epoch counts must be positive")''', '''    if min(args.num_envs, args.num_steps, args.student_cg_iterations, args.critic_epochs) <= 0:
        raise ValueError("environment, rollout, iteration and epoch counts must be positive")
    if args.student_damping < 0:
        raise ValueError("student_damping must be nonnegative")''')
rep('''        actor_optimizer = StudentAdam(params, args.actor_learning_rate, max_norm=args.max_grad_norm)
''', '')
rep('''                # Each split: a copy of the student distils the targets of the other groups and is graded on the''',
    '''                # Each split: a copy of the student realizes the credit of the other groups and is graded on the''')
rep('''                # The student's preconditioner for this rollout, from a credit-independent probe at the old policy.
                actor_optimizer.probe(actor, params, obs, native, args.update_epochs)
''', '')
rep('''                    leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
                    trial, _, _ = distil(actor, actor_optimizer, leaves, obs[:, train], native[:, train],
                                            old_native[:, train], credit[:, train], args.update_epochs)''',
    '''                    trial, _ = realize(actor, params, obs[:, train], native[:, train], old_native[:, train],
                                       credit[:, train], args.student_cg_iterations, args.student_damping)''')
rep('''                with torch.no_grad():
                    credit, memory, info = meta(data, memory, progress, evidence_odd_fraction=True)
                params, distil_losses, distil_norms = distil(
                    actor, actor_optimizer, params, obs, native, old_native, credit, args.update_epochs,
                    create_graph=False)
                with torch.no_grad():
                    params = {name: value.detach() for name, value in params.items()}
                    for name, parameter in actor.named_parameters():
                        parameter.copy_(params[name])
                    alpha_new, beta_new = beta_parameters(actor(obs))''', '''                with torch.no_grad():
                    credit, memory, info = meta(data, memory, progress, evidence_odd_fraction=True)
                    params, cg_residual = realize(actor, params, obs, native, old_native, credit,
                                                  args.student_cg_iterations, args.student_damping)
                    for name, parameter in actor.named_parameters():
                        parameter.copy_(params[name])
                    alpha_new, beta_new = beta_parameters(actor(obs))
                    # The realized step, nonlinear: the per-dim log-ratio the credit asked for vs. what it got.
                    realized = Beta(alpha_new, beta_new, validate_args=False).log_prob(native) - old_native
                    credit_energy = credit.square().sum().clamp_min(1e-30)''')
rep('''                        "update/distil_reduction": distil_losses[0] - distil_losses[-1],
                        "update/grad_norm": distil_norms.mean(),''', '''                        "update/realized_fraction": (realized * credit).sum() / credit_energy,
                        "update/residual_ratio": (realized - credit).square().sum() / credit_energy,
                        "update/cg_residual": cg_residual,''')
for dead in ("StudentAdam", "distil", "actor_optimizer", "update_epochs", "actor_learning_rate"):
    assert dead not in s.split("# v7 header follows.")[1].split("import os", 1)[1], dead
open(dst, "w").write(s)
