"""One-off generator: derives meta_target_v7 from v6 (kept for provenance)."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep("# Meta-target v6: pure meta-learning with per-action credit.", """# Meta-target v7: v6 with a student preconditioner that never depends on the teacher's output. v6 seeded and refreshed
# Adam's second moment from the distillation gradients, i.e. from the teacher's own credit. Initial credits were at
# noise level, so the step's sensitivity to the credit, lr / sqrt(v), was enormous: first-update KL 0.56 (odd arm:
# 1.9), a first meta-gradient of 2e3 (odd: 1e7) against ~0.1 after, and meta-Adam's second moment for the
# teacher saturated for the lifetime (b2 = 0.999). Both teachers froze after one meta-step (v3's failure again),
# the odd arm with credit rms 0.004 and per-update KL 1e-5. v7 refreshes v each rollout from a probe: the
# likelihood-regression gradient of a random +-1 credit. The student's step is then linear in the credit at a fixed
# scale (a unit credit moves it about lr per step), and the teacher sets the step size through its credit
# magnitude. The trust region defaults to clip-higher: v6's adaptive KL coefficient halved every rollout while the
# teacher was small and reached 1e-35, so it could never bind later.
#
# v6 header follows.
# Meta-target v6: pure meta-learning with per-action credit.""")
rep('''    meta_trust: Literal["kl", "clip"] = "kl"''', '''    meta_trust: Literal["kl", "clip"] = "clip"''')
rep('''class StudentAdam:
    """Adam with fresh momentum each rollout and a second moment refreshed between rollouts. Within an unroll the
    preconditioner is constant, so the unroll is exactly differentiable in the credit, and each rollout's movement
    is the teacher's alone."""''', '''class StudentAdam:
    """Adam with fresh momentum each rollout and a second moment refreshed between rollouts from a credit-independent
    probe. Within an unroll the preconditioner is constant, so the unroll is exactly differentiable in the credit,
    and each rollout's movement is the teacher's alone."""''')
rep('''    def preconditioner(self, grads):
        """1 / (sqrt(v_hat) + eps), seeded from these (clipped) gradients when there is no history yet."""
        if self.count == 0:
            self.refresh([{name: g.detach().square() for name, g in grads.items()}])
        correction''', '''    def preconditioner(self):
        """1 / (sqrt(v_hat) + eps); needs at least one refresh."""
        assert self.count > 0, "refresh the preconditioner before the first unroll"
        correction''')
rep('''    def refresh(self, squares):
        """Fold an unroll's squared gradients into the second moment, one Adam step each."""''', '''    def probe(self, actor, params, obs, native, steps):
        """Refresh v with `steps` Adam steps of squared likelihood-regression gradients at params, each under an
        independent random +-1 credit: the gradient scale of a unit credit. Independent draws matter: one draw's
        square is chi-square(1) per coordinate, near zero for a few percent of them, whose 1 / sqrt(v) then blows
        up."""
        leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
        alpha, beta = beta_parameters(functional_call(actor, leaves, (obs,)))
        logp = Beta(alpha, beta, validate_args=False).log_prob(native)
        signs = torch.randint(0, 2, (steps, *native.shape), device=native.device).mul(2).sub(1).to(native.dtype)
        # d/dparams of 2 * mean_i sum_d s_id log pi_d(a_i) for each draw, in one batched backward.
        grads = torch.autograd.grad(logp, list(leaves.values()), grad_outputs=signs * (2.0 / native[..., 0].numel()),
                                    is_grads_batched=True)
        self.refresh([{name: g[k].square() for name, g in zip(leaves, grads)} for k in range(steps)])

    def refresh(self, squares):
        """Fold squared gradients into the second moment, one Adam step each."""''')
rep('''    Differentiable in the credit when create_graph. Returns the new parameters, per-epoch losses, gradient norms and
    the squared clipped gradients (for optimizer.refresh)."""
    b1 = optimizer.betas[0]
    losses, norms, squares = [], [], []
    momentum = preconditioner = None''', '''    Differentiable in the credit when create_graph. Returns the new parameters, per-epoch losses and gradient
    norms."""
    b1 = optimizer.betas[0]
    losses, norms = [], []
    momentum, preconditioner = None, optimizer.preconditioner()''')
rep('''        if preconditioner is None:
            preconditioner = optimizer.preconditioner(grads)
''', '')
rep('''        norms.append(norm.detach())
        squares.append({name: g.detach().square() for name, g in grads.items()})
    return params, torch.stack(losses), torch.stack(norms), squares''', '''        norms.append(norm.detach())
    return params, torch.stack(losses), torch.stack(norms)''')
rep('''                credit, _, info = meta(data, memory, progress)
                old_logp = dim_logp.sum(-1)''', '''                # The student's preconditioner for this rollout, from a credit-independent probe at the old policy.
                actor_optimizer.probe(actor, params, obs, native, args.update_epochs)
                credit, _, info = meta(data, memory, progress)
                old_logp = dim_logp.sum(-1)''')
rep('''                    trial, _, _, _ = distil(''', '''                    trial, _, _ = distil(''')
rep('''                params, distil_losses, distil_norms, squares = distil(
                    actor, actor_optimizer, params, obs, native, old_native, credit, args.update_epochs,
                    create_graph=False)
                actor_optimizer.refresh(squares)''', '''                params, distil_losses, distil_norms = distil(
                    actor, actor_optimizer, params, obs, native, old_native, credit, args.update_epochs,
                    create_graph=False)''')
open(dst, "w").write(s)
