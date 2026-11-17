"""One-off generator: derives meta_target_v10 from v9 (kept for provenance).

python benchmarks/meta_target_v10/make_v10.py cleanrl/meta_target/ppo_continuous_action_meta_target_v9.py \
    cleanrl/meta_target/ppo_continuous_action_meta_target_v10.py
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep("# Meta-target v9: v7 with the student's regression", """# Meta-target v10: v9 with a Jacobi-preconditioned solve and --evidence-odd on by default. Measured (HalfCheetah
# 8M, seed 1): v9's update/cg_residual sat at 0.56-0.85 (>1 at times late) against 0.11 on the small test net,
# while per-update KL decayed from ~2e-3 to ~8e-4 with the teacher's credit rms flat at ~0.18. Policy sharpening
# widens the Fisher's dynamic range, so 10 plain CG iterations realize little of the credit and the teacher's
# step-size signal is filtered by the solver's conditioning. v10 runs preconditioned CGLS with M = diag(J^T J) / N +
# damping, diag estimated without the credit by --student-diag-probes Rademacher pullbacks (Hutchinson), so the step
# stays exactly homogeneous in the credit and M is a constant for the meta-gradient. The evidence-odd arm scored 4998
# vs 3915 for the base arm and is now the default (--no-evidence-odd restores the base). Hypothesis: a solve that
# realizes the credit lets the teacher's credit magnitude set the step, so KL no longer decays with sharpening.
# Logged: update/cg_residual (unpreconditioned, as v9) and update/pcg_residual (M^-1 norm).
#
# v9 header follows.
# Meta-target v9: v7 with the student's regression""")
rep('''    """Tikhonov damping of the solve, per sample: adds damping * ||delta||^2 to mean_i sum_d (J delta - r)^2"""
''', '''    """Tikhonov damping of the solve, per sample: adds damping * ||delta||^2 to mean_i sum_d (J delta - r)^2"""
    student_diag_probes: int = 8
    """Rademacher probes of the Hutchinson estimate of diag(J^T J), the solve's Jacobi preconditioner (0: plain CG)"""
''')
rep('''    evidence_odd: bool = False
''', '''    evidence_odd: bool = True
''')

start = s.index("def tangent_step(")
end = s.index("def validate_args(")
assert s.count("def tangent_step(") == 1 and s.count("def validate_args(") == 1
s = s[:start] + '''DIAGONAL_FLOOR = 1e-6
"""Floor of the Jacobi preconditioner, relative to the mean diagonal (see tangent_step)."""


def project_tangent(base, update):
    """Projection of a parameter-dict update onto the tangent space of the nGPT manifold at base: removes each
    normalized row's (column's) component along its base vector, the radial directions normalize_parameters'
    Jacobian annihilates. Unnormalized parameters pass through."""
    return {name: value - (value * base[name]).sum(NORMALIZED_AXES[name], keepdim=True)
            / base[name].square().sum(NORMALIZED_AXES[name], keepdim=True) * base[name]
            if name in NORMALIZED_AXES else value for name, value in update.items()}


def hutchinson_diagonal(pullback, outputs, probes):
    """Per-sample diag(J^T J) / N ~ mean_k (J^T s_k)^2 / N, s_k Rademacher shaped like the linearized outputs, N the
    number of samples (outputs' leading dims): one vmapped call of the vjp pullback of the outputs."""
    signs = 2.0 * torch.randint(0, 2, (probes,) + outputs.shape, device=outputs.device).to(outputs.dtype) - 1.0
    return vmap(pullback)(signs)[0].square().mean(0) / outputs[..., 0].numel()


def tangent_step(actor, params, obs, native, old_native, credit, iterations, damping=0.0, probes=8, diagonal=None):
    """The student's step, before renormalization: one Gauss-Newton step on the per-sample likelihood regression
    mean_i sum_d (f_id(delta) - old_id - y_id)^2 + damping ||delta||^2, f(delta) = log pi_d(a_i | normalize(params +
    delta)), linearized at delta = 0 and solved by `iterations` steps of Jacobi-preconditioned CGLS from delta = 0:
    PCG on the normal equations (J^T J / N + damping I) delta = J^T r / N, N samples, r = y - (f(0) - old).

    Form: CGLS (Bjorck), i.e. the data-space residual r is carried by the recurrence r <- r - a J p and the gradient is
    recomputed as J^T r / N - damping delta each iteration, never through an assembled J^T J. That is algebraically CG
    on the normal equations but avoids the drift of a recursively updated normal-equation residual, which squares
    cond(J). Preconditioning enters only through z = C g with C = P M^-1 P, P the tangent projection
    (project_tangent): it is right preconditioning of the least-squares problem (delta = M^-1/2 w, CGLS on J M^-1/2)
    restricted to the tangent space, so the iterates stay tangent as in v9 and a step moves no row's norm. On the
    tangent space C is SPD, so PCG converges to the same solution as v9's CG for damping > 0; for damping 0 and a
    full-row-rank J it converges to C J^T (J C J^T)^-1 r, the minimum-norm step in the metric C^+ rather than v9's
    Euclidean one. gamma = g^T C g is evaluated as sum M^-1 (P g)^2, nonnegative by construction, so roundoff near
    convergence cannot flip the sign of the conjugation coefficient. Early stopping now
    confines the step to the dominant curvature directions of the preconditioned problem.

    M = diag(J^T J) / N + damping + floor. diag is the exact `diagonal` if given (per sample, i.e. already / N), else
    a Hutchinson estimate from `probes` Rademacher vectors s_k: diag ~ mean_k (J^T s_k)^2, one vmapped pullback of the
    linearization's vjp. It never reads the credit, so the step stays exactly homogeneous of degree 1 in it, and it
    is detached: a constant of the meta-gradient (the draws come from the global RNG). floor = DIAGONAL_FLOOR *
    mean(diag): a coordinate with an exactly zero column of J has a zero gradient entry, so its M^-1 only multiplies
    0; the floor keeps that product finite and bounds M^-1 where the estimate undershoots a column whose energy sits
    in a few rows of similar magnitude (two such rows cancel in each probe with probability 1/2). A poor M only slows PCG: the step length is
    an exact line search on the true operator. probes = 0 and no diagonal: v9's plain CG.

    J depends only on params (constants for the meta-gradient); the iterates are functions of the credit, and every op
    is differentiable in it. Returns delta (a dict like params) and the final normal-equation residual relative to
    the initial, in the Euclidean norm ("cg_residual", v9's figure) and in the M^-1 norm ("pcg_residual")."""
    base = {name: value.detach() for name, value in params.items()}
    names, sizes = list(base), [value.numel() for value in base.values()]

    def unflatten(vector):
        return {name: chunk.view_as(base[name]) for name, chunk in zip(names, vector.split(sizes))}

    def moved(vector):
        return normalize_parameters({name: base[name] + value for name, value in unflatten(vector).items()})

    def logp(vector):
        alpha, beta = beta_parameters(functional_call(actor, moved(vector), (obs,)))
        return Beta(alpha, beta, validate_args=False).log_prob(native)

    zero = torch.zeros(sum(sizes), dtype=credit.dtype, device=credit.device)
    current, pullback = vjp(logp, zero)
    count = native[..., 0].numel()
    tiny = torch.finfo(credit.dtype).tiny  # 0 / tiny = 0: a zero credit is a zero step, not 0 / 0

    def adjoint(residual):  # J^T u / N
        return pullback(residual)[0] / count

    if diagonal is None and probes > 0:
        diagonal = hutchinson_diagonal(pullback, current, probes)
    if diagonal is None:
        def precondition(gradient):  # (C g, g^T C g)
            return gradient, gradient.square().sum()
    else:
        diagonal = diagonal.detach()
        inverse = 1.0 / (diagonal + damping + DIAGONAL_FLOOR * diagonal.mean() + tiny)

        def project(vector):
            projected = project_tangent(base, unflatten(vector))
            return torch.cat([projected[name].flatten() for name in names])

        def precondition(gradient):  # (C g, g^T C g), C = P M^-1 P
            tangent = project(gradient)
            return project(inverse * tangent), (inverse * tangent.square()).sum()

    residual = credit - (current.detach() - old_native)
    delta = torch.zeros_like(zero)
    gradient = adjoint(residual)
    direction, gamma = precondition(gradient)
    initial, initial_gamma = gradient.square().sum(), gamma
    for _ in range(iterations):
        image = jvp(logp, (zero,), (direction,))[1]  # J p
        step = gamma / (image.square().sum() / count + damping * direction.square().sum()).clamp_min(tiny)
        delta = delta + step * direction
        residual = residual - step * image
        gradient = adjoint(residual) - damping * delta
        preconditioned, new_gamma = precondition(gradient)
        direction = preconditioned + new_gamma / gamma.clamp_min(tiny) * direction
        gamma = new_gamma
    residuals = {"cg_residual": (gradient.square().sum() / initial.clamp_min(tiny)).sqrt().detach(),
                 "pcg_residual": (gamma / initial_gamma.clamp_min(tiny)).sqrt().detach()}
    return unflatten(delta), residuals


def realize(actor, params, obs, native, old_native, credit, iterations, damping=0.0, probes=8, diagonal=None):
    """The student's update: normalize_parameters(params + tangent_step(...)) and the solve's relative residuals.
    Differentiable in the credit; call under torch.no_grad() for the real update."""
    delta, residuals = tangent_step(actor, params, obs, native, old_native, credit, iterations, damping, probes,
                                    diagonal)
    return normalize_parameters({name: value.detach() + delta[name] for name, value in params.items()}), residuals


''' + s[end:]
rep("from torch.func import functional_call, jvp, vjp\n", "from torch.func import functional_call, jvp, vjp, vmap\n")
rep('''    if args.student_damping < 0:
        raise ValueError("student_damping must be nonnegative")''', '''    if args.student_damping < 0 or args.student_diag_probes < 0:
        raise ValueError("student_damping and student_diag_probes must be nonnegative")''')
rep('''                    trial, _ = realize(actor, params, obs[:, train], native[:, train], old_native[:, train],
                                       credit[:, train], args.student_cg_iterations, args.student_damping)''',
    '''                    trial, _ = realize(actor, params, obs[:, train], native[:, train], old_native[:, train],
                                       credit[:, train], args.student_cg_iterations, args.student_damping,
                                       args.student_diag_probes)''')
rep('''                    params, cg_residual = realize(actor, params, obs, native, old_native, credit,
                                                  args.student_cg_iterations, args.student_damping)''',
    '''                    params, solve = realize(actor, params, obs, native, old_native, credit,
                                            args.student_cg_iterations, args.student_damping, args.student_diag_probes)''')
rep('''                        "update/cg_residual": cg_residual,''', '''                        "update/cg_residual": solve["cg_residual"],
                        "update/pcg_residual": solve["pcg_residual"],''')
assert "cg_residual," not in s
open(dst, "w").write(s)
