"""One-off generator: derives meta_target_v11 from v9 (kept for provenance).

python benchmarks/meta_target_v11/make_v11.py cleanrl/meta_target/ppo_continuous_action_meta_target_v9.py \
    cleanrl/meta_target/ppo_continuous_action_meta_target_v11.py
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep("# Meta-target v9: v7 with the student's regression", """\
# Meta-target v11: v9 (--evidence-odd now default) plus a learning-time meta-critic used pathwise, DDPG at the meta
# level. v9's teacher is graded one update ahead, so nothing rewards keeping the policy learnable: the base arm
# sharpened to Beta concentration ~30 by 2M and stalled; the odd arm (4998 at 8M) sharpened slowly with flat KL. v11
# treats each rollout k as a meta-MDP step: context c_k (progress, normalized raw reward per step R_k, entropy, mean
# log concentration, critic EV, previous meta-action), meta-action a_k = (KL(old || new), entropy change, change of
# mean log(alpha + beta)) of the update, reward r_k = R_{k+1} - R_k. Q_m(c, a) is fit by SARSA with a Polyak target on
# the lifetime's transitions (gamma 0.98: ~50 rollouts, as sharpening plays out over ~120).
# Identification: the real tangent step is scaled by lambda = exp(sigma * eps), so the un-jittered a0_k is known
# exactly. eps is the only randomized part of a_k and moves it only along the step-scale curve a(lambda); everything
# else in a_k is the teacher's response to the rollout, confounded with it.
# Gate: Q_m's predicted jitter effect is recorded before it fits the transition; beta_eff is the one-sided lower
# confidence bound, in [0, 1], of the instrumental-variable slope of the realized H-rollout discounted return (no
# bootstrap) on that prediction, the instrument odd in eps (MetaCritic docstring), over the recent holdout: the
# shrinkage Q_m's action effect deserves. Anything eps does not cause (the context's share of the rewards, a trend,
# the confounded a0) has zero covariance with the instrument, so a reward predictable from the context alone keeps
# the gate shut, and with no bootstrap a Q_target misreading the jitter's consequences cannot open it.
# Gradient: dQ/da is taken at the trial's in-sample meta-action (the statistic a_k stores, measured on the trial's
# (K - 1) / K of the envs: an estimate of a0_k, the centre of the data the jitter makes at this context; not the
# held-out statistic, which Q_m never saw) and projected on the jitter tangent da/dlog(lambda) there, the one
# direction the gate certifies. The teacher's loss subtracts beta_eff * gain_scale * that gradient . a_trial, which
# flows through the CG solve into the credit. Hypothesis: a critic of learning-time improvement steers the teacher
# away from steps that buy surrogate now at the price of learnability.
#
# v9 header follows.
# Meta-target v9: v7 with the student's regression""")
rep("import os\nimport random\n", "import copy\nimport math\nimport os\nimport random\n")
rep("from torch.utils.tensorboard import SummaryWriter\n",
    "from scipy.stats import t as student_t\nfrom torch.utils.tensorboard import SummaryWriter\n")
rep('''    evidence_odd: bool = False
    """make the credit odd in the evidence inputs (advantages, TD errors): no evidence, no update"""
    teacher_load: str = ""
    """load the teacher and its optimizer from this checkpoint (a previous lifetime)"""
    teacher_save: str = ""
    """save the teacher and its optimizer here at the end of the lifetime"""
''', '''    evidence_odd: bool = True
    """make the credit odd in the evidence inputs (advantages, TD errors): no evidence, no update"""
    teacher_load: str = ""
    """load the teacher, the meta-critic and their optimizers from this checkpoint (a previous lifetime; a v9
    checkpoint loads the teacher only)"""
    teacher_save: str = ""
    """save the teacher, the meta-critic and their optimizers here at the end of the lifetime"""

    # Meta-critic: Q_m(context, meta-action) of learning-time improvement, used pathwise by the teacher
    meta_critic_coef: float = 1.0
    """weight of Q_m / q_scale in the teacher's loss, in units of the running held-out surrogate gain: 1 trades one
    std of Q_m against one typical gain of an update"""
    meta_critic_gamma: float = 0.98
    """discount of the meta-MDP, per rollout: horizon ~50 rollouts (~800k env steps), since v9 base's sharpening
    played out over ~120 rollouts and 0.95's ~20-rollout horizon would not see it"""
    meta_explore_sigma: float = 0.2
    """the real update's tangent step is multiplied by exp(sigma * eps), eps ~ N(0, 1); trials are un-jittered"""
    meta_critic_hidden: int = 64
    """width of Q_m's two SiLU layers"""
    meta_critic_learning_rate: float = 1e-3
    """Adam learning rate of Q_m"""
    meta_critic_steps: int = 10
    """full-batch Adam steps of Q_m per rollout, each followed by a Polyak update of its target"""
    meta_critic_tau: float = 0.01
    """Polyak rate of Q_m's target per Adam step (~0.1 per rollout)"""
    meta_critic_holdout: float = 0.2
    """the gate (and the logged R^2_val) use this most recent fraction of the prequentially scored transitions"""
    meta_critic_min_scored: int = 10
    """beta_eff is 0 until this many transitions are scored; also the minimum window"""
    meta_critic_gate_horizon: int = 50
    """the gate's outcome is the realized discounted return over this many rollouts, without a bootstrap (~1 / (1 -
    gamma)); an effect that plays out later is under-certified, never over-certified"""
    meta_critic_gate_confidence: float = 0.95
    """beta_eff is the one-sided lower confidence bound of the jitter slope at this level (Student t, HC1 errors)"""
''')
rep('''class Critic(nn.Module):''', '''\
CONTEXT_FEATURES = 8  # progress, R_k, entropy, mean log concentration, critic EV, previous meta-action (3)
ACTION_FEATURES = 3  # KL(old || new), entropy change, change of mean log(alpha + beta)


def meta_action(alpha_old, beta_old, alpha_new, beta_new):
    """The meta-action of an update on a set of states: (KL(old || new), H(new) - H(old), change of mean
    log(alpha + beta)), each a mean over states (the per-state sums over action dims for KL and entropy).
    Differentiable in the new policy's parameters (twice: beta_kl and the Beta entropy are smooth)."""
    kl = beta_kl(alpha_old, beta_old, alpha_new, beta_new).sum(-1).mean()
    entropy_change = (Beta(alpha_new, beta_new, validate_args=False).entropy()
                      - Beta(alpha_old, beta_old, validate_args=False).entropy()).sum(-1).mean()
    concentration_change = (alpha_new + beta_new).log().mean() - (alpha_old + beta_old).log().mean()
    return torch.stack((kl, entropy_change, concentration_change))


def scaled_parameters(params, delta, scale):
    """normalize_parameters(params + scale * delta): the student moved by a multiple of a tangent step."""
    return normalize_parameters({name: value.detach() + scale * delta[name] for name, value in params.items()})


def jitter_tangent(actor, params, delta, obs, alpha_old, beta_old):
    """d meta_action / d log(lambda) at lambda = 1 for the student at scaled_parameters(params, delta, lambda) on
    obs, by forward-mode AD: the one direction in which the meta-exploration jitter moves the meta-action. Detached."""
    delta = {name: value.detach() for name, value in delta.items()}

    def action(log_scale):
        new = scaled_parameters(params, delta, log_scale.exp())
        return meta_action(alpha_old, beta_old, *beta_parameters(functional_call(actor, new, (obs,))))

    zero = torch.zeros((), device=obs.device, dtype=obs.dtype)
    return jvp(action, (zero,), (torch.ones_like(zero),))[1].detach()


class RunningMoments(nn.Module):
    """Detached running mean and variance (Chan's merge), in buffers so they checkpoint with the meta-critic."""

    def __init__(self, size):
        super().__init__()
        self.register_buffer("count", torch.zeros(()))
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("m2", torch.zeros(size))

    @torch.no_grad()
    def update(self, values):
        values = values.reshape(-1, self.mean.numel())
        n = values.shape[0]
        batch_mean = values.mean(0)
        total = self.count + n
        shift = batch_mean - self.mean
        self.m2.add_((values - batch_mean).square().sum(0) + shift.square() * self.count * n / total)
        self.mean.add_(shift * n / total)
        self.count.copy_(total)

    def std(self):
        return torch.where(self.count > 1, (self.m2 / self.count.clamp_min(1.0)).sqrt(),
                           torch.ones_like(self.m2)).clamp_min(1e-8)

    def normalize(self, values):
        """Affine in values with detached statistics; clamped at 10 std."""
        return ((values - self.mean) / self.std()).clamp(-10.0, 10.0)


def iv_slope(outcome, regressor, instrument, confidence):
    """Instrumental-variable slope with intercept, b = cov(outcome, z) / cov(regressor, z), and its one-sided lower
    confidence bound: heteroskedasticity-robust (HC1) errors, as the outcome's variance moves with the context, and a
    Student t quantile, as the window can be 10. Both 0 while cov(regressor, z) <= 0 (no consistent prediction)."""
    count, zero = outcome.numel(), outcome.new_zeros(())
    outcome, regressor, instrument = (value - value.mean() for value in (outcome, regressor, instrument))
    cross = (regressor * instrument).sum()
    valid = cross > 0
    cross = torch.where(valid, cross, torch.ones_like(cross))
    slope = (outcome * instrument).sum() / cross
    spread = (instrument * (outcome - slope * regressor)).square().sum() * count / (count - 2)
    lower = slope - float(student_t.ppf(confidence, count - 2)) * spread.sqrt() / cross
    return torch.where(valid, slope, zero), torch.where(valid, lower, zero)


class MetaCritic(nn.Module):
    """Q_m(c, a) of discounted learning-time improvement, fit by SARSA on one lifetime's transitions.

    Rollout k contributes c_k and R_k (`observe`, before the teacher's step) and, after the real update, a_k with
    the two counterfactuals of its jitter lambda_k: a0_k (lambda = 1) and the mirror am_k (lambda = 1 / lambda_k)
    (`act`). `act` completes transition j = k - 1: (c_j, a_j, r_j = R_{j+1} - R_j, c_{j+1}, a_{j+1}) and, before
    Q_m ever trains on it, records Q_m's predictions for it. Scores over the most recent `holdout` fraction are a true
    holdout (each prediction was made before its transition was fit) while Q_m still trains on every transition.

    The gate (`jitter_slope`) uses only the randomized part of a_j, and no bootstrap. Q_m's predicted jitter effect
    is d_j = Q_m(c_j, a_j) - Q_m(c_j, a0_j) and the instrument z_j = (Q_m(c_j, a_j) - Q_m(c_j, am_j)) / 2; the
    outcome is the realized return G_j = sum_{i < H} gamma^i r_{j+i}, known H rollouts later. b = cov(G, z) /
    cov(d, z) is the instrumental-variable slope of G on d. z is odd in eps_j with coefficients fixed before eps_j
    was drawn, so cov(f, z) = 0 in expectation for any f that eps_j does not cause: the context's share of the
    rewards, a trend, the teacher's confounded a0. b is 1 for a calibrated Q_m whose effect plays out within H, the
    fraction of d that is real when part of it is noise, less when the effect comes later (conservative), and 0 in
    expectation when the action does nothing. Two weaker tests fail that null: OLS of G on d, since log-normal
    lambda gives d an even part ~ sigma^2 eps^2 / 2 that picks up G's mean; and a one-step TD outcome r + gamma
    Q_target(c', a'), since eps moves c' (entropy, concentration) and a Q_target that misreads those moves hands Q_m
    an eps-dependent target that Q_m then predicts, certifying itself.

    Overall R^2 of the implied reward (`r2`) is logged but gates nothing: the context alone can make it high.
    Contexts, actions and rewards are stored raw and normalized at use with the current running statistics, so
    every refit sees one normalization."""

    def __init__(self, capacity, hidden=64, gamma=0.98, learning_rate=1e-3, steps=10, tau=0.01, holdout=0.2,
                 min_scored=10, gate_horizon=50, gate_confidence=0.95):
        super().__init__()
        self.gamma, self.steps, self.tau, self.holdout, self.min_scored = gamma, steps, tau, holdout, min_scored
        self.gate_horizon, self.gate_confidence = gate_horizon, gate_confidence
        self.q = nn.Sequential(nn.Linear(CONTEXT_FEATURES + ACTION_FEATURES, hidden), nn.SiLU(),
                               nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.target = copy.deepcopy(self.q).requires_grad_(False)
        self.context_moments = RunningMoments(CONTEXT_FEATURES)
        self.action_moments = RunningMoments(ACTION_FEATURES)
        self.reward_moments = RunningMoments(1)
        self.register_buffer("q_scale", torch.ones(()))
        self.register_buffer("gain_scale", torch.zeros(()))  # running |held-out surrogate gain| of an update
        self.register_buffer("gain_count", torch.zeros(()))
        # The lifetime's transitions: not checkpointed (a new lifetime starts a new buffer).
        self.register_buffer("contexts", torch.zeros(capacity, CONTEXT_FEATURES), persistent=False)
        self.register_buffer("actions", torch.zeros(capacity, ACTION_FEATURES), persistent=False)
        self.register_buffer("unjittered", torch.zeros(capacity, ACTION_FEATURES), persistent=False)
        self.register_buffer("mirrored", torch.zeros(capacity, ACTION_FEATURES), persistent=False)
        self.register_buffer("levels", torch.zeros(capacity), persistent=False)
        # Prequential scores, in raw reward units: r and the implied reward (R^2), and d, z (the gate).
        self.register_buffer("scored_reward", torch.zeros(capacity), persistent=False)
        self.register_buffer("scored_implied", torch.zeros(capacity), persistent=False)
        self.register_buffer("scored_effect", torch.zeros(capacity), persistent=False)
        self.register_buffer("scored_instrument", torch.zeros(capacity), persistent=False)
        self.observed = self.acted = 0
        self.optimizer = optim.Adam(self.q.parameters(), lr=learning_rate)

    def features(self, contexts, actions):
        return torch.cat((self.context_moments.normalize(contexts), self.action_moments.normalize(actions)), -1)

    def bonus(self, context, action):
        """Q_m(c, a) / q_scale with Q_m's parameters detached: the teacher's gradient reaches only the action."""
        frozen = {name: value.detach() for name, value in self.q.named_parameters()}
        return functional_call(self.q, frozen, (self.features(context, action),))[..., 0] / self.q_scale

    def bonus_gradient(self, context, action):
        """d bonus / d a in units of a's running std (the derivative per typical change of each component)."""
        action = action.detach().requires_grad_()
        with torch.enable_grad():
            (gradient,) = torch.autograd.grad(self.bonus(context.detach(), action), action)
        return gradient * self.action_moments.std()

    def identified_gradient(self, context, action, tangent):
        """The part of d bonus / d a at (context, action) the data identifies, and d bonus / d log(lambda).

        The jitter randomizes a only along the tangent t = da/dlog(lambda), so only g . t is identified (the gate
        certifies exactly Q_m's variation along that curve); g's other components are fit to the teacher's own,
        confounded, variation. Returns (g . t_hat) t_hat, the minimum-norm gradient in the normalized action space
        that agrees with g along t, mapped to raw action units so that its dot with a raw meta-action is the
        linearized bonus; and g . t. Detached."""
        std = self.action_moments.std()
        tangent = tangent / std
        unit = tangent / tangent.norm().clamp_min(torch.finfo(tangent.dtype).tiny)  # no step: no direction
        gradient = self.bonus_gradient(context, action)
        return (gradient * unit).sum() * unit / std, (gradient * tangent).sum()

    @torch.no_grad()
    def observe(self, context, level):
        self.contexts[self.observed] = context
        self.levels[self.observed] = level
        self.context_moments.update(context)
        self.observed += 1

    @torch.no_grad()
    def update_gain(self, gain, decay=0.95):
        self.gain_scale.copy_(torch.where(self.gain_count > 0, decay * self.gain_scale + (1 - decay) * gain, gain))
        self.gain_count.add_(1.0)

    def td_targets(self, count):
        """r_j / std(r) + gamma Q_target(c_{j+1}, a_{j+1}) for the first `count` transitions."""
        with torch.no_grad():
            rewards = (self.levels[1:count + 1] - self.levels[:count]) / self.reward_moments.std()
            following = self.target(self.features(self.contexts[1:count + 1], self.actions[1:count + 1]))[..., 0]
            return rewards + self.gamma * following

    def act(self, action, unjittered, mirrored):
        """Store a_k and its jitter's counterfactuals a0_k (un-jittered) and am_k (mirrored); score and then fit the
        transition this completes. Returns (td_loss, q_mean) or None."""
        with torch.no_grad():
            self.actions[self.acted] = action
            self.unjittered[self.acted] = unjittered
            self.mirrored[self.acted] = mirrored
            self.action_moments.update(action)
            self.acted += 1
            count = self.acted - 1  # complete transitions: j < acted - 1 needs a_{j+1}
            if count < 1:
                return None
            j = count - 1
            reward = self.levels[j + 1] - self.levels[j]
            self.reward_moments.update(reward)
            scale = self.reward_moments.std()[0]
            here = self.q(self.features(self.contexts[j].expand(3, -1),
                                        torch.stack((self.actions[j], self.unjittered[j], self.mirrored[j]))))[:, 0]
            following = self.target(self.features(self.contexts[j + 1], self.actions[j + 1]))[0]
            self.scored_reward[j] = reward
            self.scored_implied[j] = scale * (here[0] - self.gamma * following)
            self.scored_effect[j] = scale * (here[0] - here[1])
            self.scored_instrument[j] = scale * 0.5 * (here[0] - here[2])
        return self.fit(count)

    def fit(self, count):
        inputs = self.features(self.contexts[:count], self.actions[:count]).detach()
        for _ in range(self.steps):
            targets = self.td_targets(count)
            values = self.q(inputs)[..., 0]
            loss = 0.5 * (values - targets).square().mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(self.target.parameters()), list(self.q.parameters()), self.tau)
        with torch.no_grad():
            if count > 1:
                self.q_scale.copy_(targets.std().clamp_min(0.1))
            return loss.detach(), values.detach().mean()

    def holdout_window(self, ready):
        """The most recent max(holdout, min_scored) of the first `ready` transitions; None while fewer are ready."""
        if ready < self.min_scored:
            return None
        return slice(ready - max(math.ceil(self.holdout * ready), self.min_scored), ready)

    def r2(self):
        """Prequential R^2 of the implied reward on the holdout (diagnostic only: context alone can make it high)."""
        window, zero = self.holdout_window(max(self.acted - 1, 0)), torch.zeros((), device=self.levels.device)
        if window is None:
            return zero
        reward, implied = self.scored_reward[window], self.scored_implied[window]
        total = (reward - reward.mean()).square().sum()
        return torch.where(total > 0, 1.0 - (reward - implied).square().sum() / total.clamp_min(1e-30), zero)

    def returns(self, window):
        """G_j = sum_{i < H} gamma^i (R_{j+i+1} - R_{j+i}) for j in window: realized, no bootstrap."""
        start = torch.arange(window.start, window.stop, device=self.levels.device)[:, None]
        steps = torch.arange(self.gate_horizon, device=self.levels.device)
        rewards = self.levels[start + steps + 1] - self.levels[start + steps]
        return (rewards * self.gamma ** steps.float()).sum(-1)

    def jitter_slope(self):
        """(b, its one-sided lower confidence bound) on the holdout of transitions whose H-rollout return is complete
        (class docstring). Both 0 until min_scored are complete."""
        ready = min(self.acted - 1, self.observed - self.gate_horizon)  # predicted, and G_j needs R_{j+H}
        window = self.holdout_window(max(ready, 0))
        if window is None:
            zero = torch.zeros((), device=self.levels.device)
            return zero, zero
        return iv_slope(self.returns(window), self.scored_effect[window], self.scored_instrument[window],
                        self.gate_confidence)

    def beta_eff(self, coef):
        """coef times the lower bound of the jitter slope in [0, 1]: closed until the action effect Q_m predicts is
        significantly real, and at most Q_m's face value."""
        return coef * self.jitter_slope()[1].clamp(0.0, 1.0)


def save_teacher(path, meta, meta_optimizer, meta_critic):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"meta": meta.state_dict(), "meta_optimizer": meta_optimizer.state_dict(),
                "meta_critic": meta_critic.state_dict(),
                "meta_critic_optimizer": meta_critic.optimizer.state_dict()}, path)


def load_teacher(path, meta, meta_optimizer, meta_critic):
    """Loads a v11 checkpoint, or a v9/v10 one (teacher and its optimizer only). Through the host: load_state_dict
    places each tensor on its parameter's device, and Adam's step counters stay on the host as in a fresh one."""
    checkpoint = torch.load(path, map_location="cpu")
    meta.load_state_dict(checkpoint["meta"])
    meta_optimizer.load_state_dict(checkpoint["meta_optimizer"])
    if "meta_critic" in checkpoint:
        meta_critic.load_state_dict(checkpoint["meta_critic"])
        meta_critic.optimizer.load_state_dict(checkpoint["meta_critic_optimizer"])


class Critic(nn.Module):''')
rep('''    if args.meta_splits < 2 or args.num_envs % args.meta_splits:
        raise ValueError("meta_splits must be at least 2 and divide num_envs")
''', '''    if args.meta_splits < 2 or args.num_envs % args.meta_splits:
        raise ValueError("meta_splits must be at least 2 and divide num_envs")
    if not 0.0 <= args.meta_critic_gamma < 1.0 or not 0.0 < args.meta_critic_tau <= 1.0:
        raise ValueError("meta_critic_gamma must be in [0, 1) and meta_critic_tau in (0, 1]")
    if not 0.0 < args.meta_critic_holdout <= 1.0 or args.meta_critic_min_scored < 2 or args.meta_critic_steps < 1:
        raise ValueError("meta_critic_holdout must be in (0, 1], min_scored at least 2, steps at least 1")
    if args.meta_explore_sigma < 0 or args.meta_critic_coef < 0:
        raise ValueError("meta_explore_sigma and meta_critic_coef must be nonnegative")
    if not 0.5 <= args.meta_critic_gate_confidence < 1.0 or args.meta_critic_gate_horizon < 1:
        raise ValueError("meta_critic_gate_confidence must be in [0.5, 1) and meta_critic_gate_horizon positive")
''')
rep('''        meta_optimizer = optim.Adam(meta.parameters(), lr=args.meta_learning_rate, eps=1e-8)
        if args.teacher_load:
            checkpoint = torch.load(args.teacher_load, map_location=device)
            meta.load_state_dict(checkpoint["meta"])
            meta_optimizer.load_state_dict(checkpoint["meta_optimizer"])
''', '''        meta_optimizer = optim.Adam(meta.parameters(), lr=args.meta_learning_rate, eps=1e-8)
        meta_critic = MetaCritic(args.num_iterations, args.meta_critic_hidden, args.meta_critic_gamma,
                                 args.meta_critic_learning_rate, args.meta_critic_steps, args.meta_critic_tau,
                                 args.meta_critic_holdout, args.meta_critic_min_scored,
                                 args.meta_critic_gate_horizon, args.meta_critic_gate_confidence).to(device)
        if args.teacher_load:
            load_teacher(args.teacher_load, meta, meta_optimizer, meta_critic)
        previous_action = torch.zeros(ACTION_FEATURES, device=device)
''')
rep('''            bootstraps.reset()
            host_actor.refresh()
            for step in range(T):''', '''            bootstraps.reset()
            host_actor.refresh()
            raw_reward_sum = 0.0  # R_k: raw env reward (before VectorRewardNorm) per env step of this rollout
            for step in range(T):''')
rep('''                    reward = rew_norm.normalize(raw_reward, terms)
''', '''                    raw_reward_sum += float(np.sum(raw_reward))
                    reward = rew_norm.normalize(raw_reward, terms)
''')
rep('''            named = {"policy/concentration": (alpha_old + beta_old).mean(),
                     "policy/entropy": (Beta(alpha_old, beta_old, validate_args=False).entropy()
                                        + log_action_scale).sum(-1).mean(),
                     "critic/explained_variance": explained_variance(values.flatten(), returns.flatten())}
''', '''            named = {"policy/concentration": (alpha_old + beta_old).mean(),
                     "policy/entropy": (Beta(alpha_old, beta_old, validate_args=False).entropy()
                                        + log_action_scale).sum(-1).mean(),
                     "critic/explained_variance": explained_variance(values.flatten(), returns.flatten())}
            with torch.no_grad():  # the meta-MDP's context c_k, all detached
                level = torch.tensor(raw_reward_sum / (T * E), device=device, dtype=torch.float32)
                context = torch.cat((torch.stack((progress.float(), level, named["policy/entropy"],
                                                  (alpha_old + beta_old).log().mean(),
                                                  named["critic/explained_variance"].nan_to_num(0.0).float())),
                                     previous_action))
                meta_critic.observe(context, level)
                # Pathwise weight on Q_m: gated by the randomized test of its action effect (MetaCritic docstring),
                # in units of the surrogate's typical gain. R^2_val is logged only.
                r2_val, (jitter_slope, jitter_lower) = meta_critic.r2(), meta_critic.jitter_slope()
                beta_eff = meta_critic.beta_eff(args.meta_critic_coef)
                critic_weight = beta_eff * meta_critic.gain_scale
''')
rep('''                objectives, kls = [], []
                for k in range(args.meta_splits):''', '''\
                objectives, kls, queries, slopes, gains = [], [], [], [], []
                for k in range(args.meta_splits):''')
rep('''                    trial, _ = realize(actor, params, obs[:, train], native[:, train], old_native[:, train],
                                       credit[:, train], args.student_cg_iterations, args.student_damping)
''', '''                    delta, _ = tangent_step(actor, params, obs[:, train], native[:, train], old_native[:, train],
                                            credit[:, train], args.student_cg_iterations, args.student_damping)
                    trial = scaled_parameters(params, delta, 1.0)  # = realize(...)
''')
rep('''                    kl = beta_kl(alpha_old[:, held], beta_old[:, held], alpha, beta).sum(-1).mean()
                    loss = objective + kl_coef * kl
''', '''                    kl = beta_kl(alpha_old[:, held], beta_old[:, held], alpha, beta).sum(-1).mean()
                    # Q_m's gradient is taken where its data is. Q_m is fit on a_k, the in-sample meta-action of the
                    # full-batch step jittered along a(lambda); the trial's in-sample meta-action on its own training
                    # envs is the same statistic for the un-jittered step on (K - 1) / K of the envs, an estimate of
                    # a0_k, the centre of the data this context will add. The held-out statistic measures how the
                    # step generalizes, a different quantity Q_m never saw. There dQ/da is kept only along the
                    # jitter tangent, the direction the gate certifies, and enters linearly: d loss / d credit =
                    # -w (g . t_hat) t_hat da / dcredit. meta_critic/query_offset logs the query's distance from the
                    # realized a0_k.
                    t_obs, t_alpha, t_beta = obs[:, train], alpha_old[:, train], beta_old[:, train]
                    query = meta_action(t_alpha, t_beta, *beta_parameters(functional_call(actor, trial, (t_obs,))))
                    tangent = jitter_tangent(actor, params, delta, t_obs, t_alpha, t_beta)
                    direction, dq_dlogscale = meta_critic.identified_gradient(context, query.detach(), tangent)
                    loss = objective + kl_coef * kl - critic_weight * (direction * query).sum()
''')
rep('''                    objectives.append(objective.detach())
                    kls.append(kl.detach())
''', '''                    objectives.append(objective.detach())
                    kls.append(kl.detach())
                    queries.append(query.detach())
                    slopes.append(dq_dlogscale)
                    gains.append((-h_adv.mean() - objective.detach()).abs())  # at r = 1 the surrogate is -E[A]
''')
rep('''                heldout_kl = torch.stack(kls).mean()
''', '''                heldout_kl = torch.stack(kls).mean()
                query_action = torch.stack(queries).mean(0)
                dq_da = torch.stack([meta_critic.bonus_gradient(context, a) for a in queries]).mean(0)
                meta_critic.update_gain(torch.stack(gains).mean())
                named.update({"meta_critic/r2_val": r2_val, "meta_critic/beta_eff": beta_eff,
                              "meta_critic/jitter_slope": jitter_slope, "meta_critic/jitter_lower": jitter_lower,
                              "meta_critic/gain_scale": meta_critic.gain_scale.clone(),
                              "meta_critic/q_scale": meta_critic.q_scale.clone(),
                              "meta_critic/dq_dlogscale": torch.stack(slopes).mean(),
                              "meta_critic/dq_da_kl": dq_da[0], "meta_critic/dq_da_dentropy": dq_da[1],
                              "meta_critic/dq_da_dlogconc": dq_da[2],
                              "meta/query_kl": query_action[0], "meta/query_dentropy": query_action[1],
                              "meta/query_dlogconc": query_action[2]})
''')
rep('''                    credit, memory, info = meta(data, memory, progress, evidence_odd_fraction=True)
                    params, cg_residual = realize(actor, params, obs, native, old_native, credit,
                                                  args.student_cg_iterations, args.student_damping)
                    for name, parameter in actor.named_parameters():
                        parameter.copy_(params[name])
                    alpha_new, beta_new = beta_parameters(actor(obs))
''', '''                    credit, memory, info = meta(data, memory, progress, evidence_odd_fraction=True)
                    # Meta-exploration: the real tangent step is scaled by lambda = exp(sigma * eps). Scaling the
                    # step, not the credit, makes the jitter's counterfactuals exact (the solve's offset f(0) - old
                    # does not scale) at one forward each: a0_k at lambda = 1 and am_k at 1 / lambda, for the gate.
                    jitter = args.meta_explore_sigma * torch.randn((), device=device)
                    delta, cg_residual = tangent_step(actor, params, obs, native, old_native, credit,
                                                      args.student_cg_iterations, args.student_damping)
                    alpha_0, beta_0 = beta_parameters(functional_call(actor, scaled_parameters(params, delta, 1.0),
                                                                      (obs,)))
                    unjittered_action = meta_action(alpha_old, beta_old, alpha_0, beta_0)
                    alpha_m, beta_m = beta_parameters(functional_call(
                        actor, scaled_parameters(params, delta, (-jitter).exp()), (obs,)))
                    mirrored_action = meta_action(alpha_old, beta_old, alpha_m, beta_m)
                    params = scaled_parameters(params, delta, jitter.exp())
                    credit = credit * jitter.exp()  # the request the jittered step realizes, to first order
                    for name, parameter in actor.named_parameters():
                        parameter.copy_(params[name])
                    alpha_new, beta_new = beta_parameters(actor(obs))
                    previous_action = meta_action(alpha_old, beta_old, alpha_new, beta_new)
                    action_std = meta_critic.action_moments.std()
''')
rep('''                        "rule/memory_rms": memory.square().mean().sqrt(),
                    })
''', '''                        "rule/memory_rms": memory.square().mean().sqrt(),
                        "meta/explore_jitter": jitter,
                        "meta_action/kl": previous_action[0],
                        "meta_action/dentropy": previous_action[1],
                        "meta_action/dlogconc": previous_action[2],
                        # in units of a's running std: the jitter's spread, and the query's distance from a0_k
                        "meta_action/jitter_offset": ((previous_action - unjittered_action) / action_std).norm(),
                        "meta_critic/query_offset": ((query_action - unjittered_action) / action_std).norm(),
                    })

            with timer.span("meta_critic"):
                fitted = meta_critic.act(previous_action, unjittered_action, mirrored_action)
                if fitted is not None:
                    named.update({"meta_critic/td_loss": fitted[0], "meta_critic/q_mean": fitted[1]})
''')
rep('''        if args.teacher_save:
            os.makedirs(os.path.dirname(os.path.abspath(args.teacher_save)), exist_ok=True)
            torch.save({"meta": meta.state_dict(), "meta_optimizer": meta_optimizer.state_dict()}, args.teacher_save)
''', '''        if args.teacher_save:
            save_teacher(args.teacher_save, meta, meta_optimizer, meta_critic)
''')
open(dst, "w").write(s)
