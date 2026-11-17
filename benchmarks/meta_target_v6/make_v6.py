"""One-off generator: derives meta_target_v6 from v5 (kept for provenance)."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


def cut(start, end, new):
    global s
    a = s.index(start)
    b = s.index(end, a)
    s = s[:a] + new + s[b:]


cut("", "import os", '''# Meta-target v6: pure meta-learning with per-action credit. The teacher reads the rollout and emits, for every taken
# action and action dim, a credit y: the log-likelihood change it wants for that action. The student regresses
# log pi(a_i) - log pi_old(a_i) onto y (10 full-batch steps); no PPO surrogate, no built-in rule.
# Why (FAMILY.md, v3-v5): with per-state targets in (alpha, beta), the meta-gradient on state i's target is
# F_i J_i P g', the next policy gradient's effect at state i. It depends on the state alone, never on (a_i, A_i).
# The task information sits in the product A_i x (direction of a_i), which a free teacher must discover; it
# learned only self-transforms (sharpening, which pays as control cost). DiscoRL avoids this: its targets are
# per-action logits fed per-action advantages. Here the direction comes from the loss, d(log pi(a_i))/d theta, and
# the meta-gradient on y_i is the next policy gradient's change of log pi(a_i | s_i): action-specific, so
# "follow the evidence" is a first-order map from the teacher's inputs.
# The student's optimizer is Adam with fresh momentum each rollout and a preconditioner refreshed between rollouts.
# Inside an unroll it is constant, so the meta-gradient is exact: v4/v5's per-step detached second moment gave a
# hypergradient with cosine 0.69 to the true one. Every movement is then the teacher's: carried momentum
# alone moved the student by KL ~1e-3.
# Grading as v5: --meta-splits held-out env groups per rollout, -E[A ratio] there, plus an adaptive KL or
# clip-higher trust region. --evidence-odd makes y odd in the evidence inputs (advantages, TD errors): no evidence,
# no update, the property that keeps PPO from sharpening without cause. --teacher-load / --teacher-save chain
# lifetimes: the teacher keeps learning across them.
# Hypothesis: with per-action credit the teacher learns evidence-following updates within one lifetime.
''')
cut('    head_init_std: float', '    meta_learning_rate', '''    head_init_std: float = 0.005
    """std of the teacher head's initial weights: initial credits of ~1e-2, at noise level for the student"""
    output_scale: float = 1.0
    """scale of the teacher's credit (a parameterization, like an output std)"""
''')
cut('    meta_objective: Literal', '    meta_splits: int', '')
cut('    head: Literal["free", "basis"]', '    # Execution', '''    evidence_odd: bool = False
    """make the credit odd in the evidence inputs (advantages, TD errors): no evidence, no update"""
    teacher_load: str = ""
    """load the teacher and its optimizer from this checkpoint (a previous lifetime)"""
    teacher_save: str = ""
    """save the teacher and its optimizer here at the end of the lifetime"""

''')
rep('''    def __init__(self, hidden, lifetime_hidden, output_scale, head_init_std, head="free"):
        super().__init__()
        self.basis = head == "basis"''', '''    def __init__(self, hidden, lifetime_hidden, output_scale, head_init_std, evidence_odd=False):
        super().__init__()
        self.evidence_odd = evidence_odd''')
rep('''        # the (alpha, beta) shift, or coefficients on the unit, score and natural-score directions
        self.out = nn.Linear(hidden, 4 if self.basis else 2)''', '''        self.out = nn.Linear(hidden, 1)  # the credit of this action dim''')
rep('''    def forward(self, data, memory, progress):
        """data: time-major (T, E, ...) rollout tensors; memory (1, H). Returns the target (alpha, beta), each (T, E, D),
        the new memory and diagnostics. Everything is differentiable in the rule's parameters; the data is not."""''',
    '''    def forward(self, data, memory, progress, evidence_odd_fraction=False):
        """data: time-major (T, E, ...) rollout tensors; memory (1, H). Returns the credit y (T, E, D), the new memory
        and diagnostics. Everything is differentiable in the rule's parameters; the data is not."""
        y, new_memory, info = self.trunk(data, memory, progress, 1.0)
        if self.evidence_odd or evidence_odd_fraction:
            negated, _, _ = self.trunk(data, memory, progress, -1.0)
            odd, even = 0.5 * (y - negated), 0.5 * (y + negated)
            if self.evidence_odd:
                y = odd
            else:
                info["evidence_odd_fraction"] = odd.norm() / (odd.norm() + even.norm() + 1e-12)
        return y, new_memory, info

    def trunk(self, data, memory, progress, evidence_sign):
        """The credit with the evidence inputs (advantage, raw advantage, TD error) multiplied by evidence_sign."""''')
rep('''        per_step = torch.stack((adv, sign_log(data["raw_advantages"]), sign_log(data["deltas"]),''',
    '''        per_step = torch.stack((evidence_sign * adv, evidence_sign * sign_log(data["raw_advantages"]),
                                evidence_sign * sign_log(data["deltas"]),''')
cut('''        scale = self.output_scale * self.log_step(memory[0]).exp()''', '''class Critic''',
    '''        scale = self.output_scale * self.log_step(memory[0]).exp()
        y = scale * self.out(hidden)[..., 0]
        return y, memory, {"scale": scale}


''')
cut('class DifferentiableAdam:', 'def surrogate(', '''class StudentAdam:
    """Adam with fresh momentum each rollout and a second moment refreshed between rollouts. Within an unroll the
    preconditioner is constant, so the unroll is exactly differentiable in the credit, and each rollout's movement
    is the teacher's alone."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-5, max_norm=0.5):
        self.lr, self.betas, self.eps, self.max_norm = lr, betas, eps, max_norm
        self.v = {name: torch.zeros_like(value) for name, value in params.items()}
        self.count = 0

    def preconditioner(self, grads):
        """1 / (sqrt(v_hat) + eps), seeded from these (clipped) gradients when there is no history yet."""
        if self.count == 0:
            self.refresh([{name: g.detach().square() for name, g in grads.items()}])
        correction = 1.0 - self.betas[1] ** self.count
        return {name: 1.0 / ((v / correction).sqrt() + self.eps) for name, v in self.v.items()}

    def refresh(self, squares):
        """Fold an unroll's squared gradients into the second moment, one Adam step each."""
        b2 = self.betas[1]
        for square in squares:
            self.count += 1
            for name in self.v:
                self.v[name] = b2 * self.v[name] + (1.0 - b2) * square[name]


''')
cut('def bootstrap_target(', 'def bregman_distillation(', '')
cut('def bregman_distillation(', 'def validate_args', '''def distil(actor, optimizer, params, obs, native, old_logp, credit, epochs, create_graph=True):
    """The student's whole update: `epochs` clipped Adam steps, fresh momentum and the optimizer's current
    preconditioner, on the per-sample likelihood regression mean_i sum_d (log pi_d(a_i) - log pi_old,d(a_i) - y_id)^2.
    Differentiable in the credit when create_graph. Returns the new parameters, per-epoch losses, gradient norms and
    the squared clipped gradients (for optimizer.refresh)."""
    b1 = optimizer.betas[0]
    losses, norms, squares = [], [], []
    momentum = preconditioner = None
    for k in range(1, epochs + 1):
        if not create_graph:
            params = {name: value.detach().requires_grad_() for name, value in params.items()}
        alpha, beta = beta_parameters(functional_call(actor, params, (obs,)))
        logp = Beta(alpha, beta, validate_args=False).log_prob(native)
        loss = (logp - old_logp - credit).square().sum(-1).mean()
        grads = torch.autograd.grad(loss, list(params.values()), create_graph=create_graph)
        # +1e-30 keeps the backward of the norm finite when every gradient is exactly zero.
        norm = (torch.stack([g.square().sum() for g in grads]).sum() + 1e-30).sqrt()
        coef = (optimizer.max_norm / (norm + 1e-6)).clamp(max=1.0)
        grads = {name: g * coef for name, g in zip(params, grads)}
        if preconditioner is None:
            preconditioner = optimizer.preconditioner(grads)
        momentum = grads if momentum is None else {
            name: b1 * momentum[name] + (1.0 - b1) * grads[name] for name in grads}
        params = normalize_parameters({
            name: value - optimizer.lr * momentum[name] / (1.0 - b1 ** k) * preconditioner[name]
            for name, value in params.items()})
        losses.append(loss.detach())
        norms.append(norm.detach())
        squares.append({name: g.detach().square() for name, g in grads.items()})
    return params, torch.stack(losses), torch.stack(norms), squares


''')
rep('''        meta = MetaTarget(args.meta_hidden, args.lifetime_hidden, args.output_scale, args.head_init_std,
                          args.head).to(device)''', '''        meta = MetaTarget(args.meta_hidden, args.lifetime_hidden, args.output_scale, args.head_init_std,
                          args.evidence_odd).to(device)''')
rep('''        meta_optimizer = optim.Adam(meta.parameters(), lr=args.meta_learning_rate, eps=1e-8)''',
    '''        meta_optimizer = optim.Adam(meta.parameters(), lr=args.meta_learning_rate, eps=1e-8)
        if args.teacher_load:
            checkpoint = torch.load(args.teacher_load, map_location=device)
            meta.load_state_dict(checkpoint["meta"])
            meta_optimizer.load_state_dict(checkpoint["meta_optimizer"])''')
rep('''        actor_optimizer = DifferentiableAdam(params, args.actor_learning_rate, max_norm=args.max_grad_norm)
        pg_optimizer = DifferentiableAdam(params, args.actor_learning_rate, max_norm=args.max_grad_norm)''',
    '''        actor_optimizer = StudentAdam(params, args.actor_learning_rate, max_norm=args.max_grad_norm)''')
cut('''                target, _, info = meta(data, memory, progress)
                old_logp = dim_logp.sum(-1)''', '''                grad_norm = torch.stack(''', '''                credit, _, info = meta(data, memory, progress)
                old_logp = dim_logp.sum(-1)
                old_native = dim_logp + log_action_scale  # per-dim log-likelihood on the native [0, 1] scale
                groups = torch.randperm(E, device=device).view(args.meta_splits, -1)
                meta_optimizer.zero_grad(set_to_none=True)
                objectives, kls = [], []
                for k in range(args.meta_splits):
                    held = groups[k]
                    train = torch.cat([groups[j] for j in range(args.meta_splits) if j != k])
                    leaves = {name: value.detach().requires_grad_() for name, value in params.items()}
                    trial, _, _, _ = distil(actor, actor_optimizer, leaves, obs[:, train], native[:, train],
                                            old_native[:, train], credit[:, train], args.update_epochs)
                    h_obs, h_native, h_adv = obs[:, held], native[:, held], adv[:, held]
                    objective, alpha, beta = surrogate(actor, trial, h_obs, h_native, old_logp[:, held], h_adv,
                                                       log_action_scale, clip)
                    kl = beta_kl(alpha_old[:, held], beta_old[:, held], alpha, beta).sum(-1).mean()
                    loss = objective + kl_coef * kl
                    if args.meta_ent_coef:
                        entropy = Beta(alpha, beta, validate_args=False).entropy().sum(-1).mean()
                        loss = loss - args.meta_ent_coef * entropy
                    (loss / args.meta_splits).backward(retain_graph=k < args.meta_splits - 1)
                    objectives.append(objective.detach())
                    kls.append(kl.detach())
''')
rep('''                if distances:
                    named["meta/bmg_distance"] = torch.stack(distances).mean()
''', '')
cut('''                with torch.no_grad():
                    target, memory, info = meta(data, memory, progress)''', '''            logged = gather_metrics(named)''',
    '''                with torch.no_grad():
                    credit, memory, info = meta(data, memory, progress, evidence_odd_fraction=True)
                params, distil_losses, distil_norms, squares = distil(
                    actor, actor_optimizer, params, obs, native, old_native, credit, args.update_epochs,
                    create_graph=False)
                actor_optimizer.refresh(squares)
                with torch.no_grad():
                    params = {name: value.detach() for name, value in params.items()}
                    for name, parameter in actor.named_parameters():
                        parameter.copy_(params[name])
                    alpha_new, beta_new = beta_parameters(actor(obs))
                    step_credit = credit.sum(-1).flatten()
                    named.update({
                        "update/kl_old_new": beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean(),
                        "update/distil_reduction": distil_losses[0] - distil_losses[-1],
                        "update/grad_norm": distil_norms.mean(),
                        "rule/log_step": (info["scale"] / args.output_scale).log().reshape(()),
                        "rule/credit_rms": credit.square().mean().sqrt(),
                        "rule/credit_mean": credit.mean(),
                        # does the teacher's credit follow the evidence?
                        "rule/credit_advantage_corr": torch.corrcoef(torch.stack((step_credit, adv.flatten())))[0, 1],
                        "rule/evidence_odd_fraction": info.get("evidence_odd_fraction",
                                                               torch.ones((), device=device)),
                        "rule/memory_rms": memory.square().mean().sqrt(),
                    })

''')
rep('''            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
    finally:''', '''            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
        if args.teacher_save:
            os.makedirs(os.path.dirname(os.path.abspath(args.teacher_save)), exist_ok=True)
            torch.save({"meta": meta.state_dict(), "meta_optimizer": meta_optimizer.state_dict()}, args.teacher_save)
    finally:''')
open(dst, "w").write(s)
