"""The shadow pipeline: form steps on one env half, judge them with the other half's untouched returns, then learn.

v2: solves preconditioned by a dense inverse from an earlier rollout (v1's adjoint solve stopped early) and three positive controls.

Row order everywhere here is half-major: rows [0, N/2) are env half A, rows [N/2, N) half B."""
import math
from dataclasses import dataclass

import torch

from cleanrl.hindsight_writer.hw_core_v1 import (
    ActionGradient,
    FisherSystems,
    LaggedScales,
    Writer,
    beta_fisher,
    exact_kl,
    expected_action_gradient,
    judge_cotangent,
    lambda_returns,
    normalized_score,
    policy_shapes,
    score_adjoint,
    split_step,
    sym_apply,
    sym_inverse,
    sym_sqrt,
    to_logit_cotangent,
    write,
    writer_features,
)

LAGS = (1, 2, 4, 10)
PLANTS = ("flip", "swamp", "clean")
"""flip: the critic's cotangent has the wrong sign wherever the policy mean is positive. swamp: an additive push of
planted_size RMS along tanh(3 mean). Both learn from the real returns. clean: flip again, but its writer is taught by
the other half's unplanted critic instead of returns, so it tests the pipeline without return noise."""


def by_half(x, steps, envs):
    """[T * E, ...] in (step, env) order to half-major rows; inside a half the order stays (step, env)."""
    return x.view(steps, 2, envs // 2, *x.shape[1:]).movedim(1, 0).flatten(0, 2)


@dataclass
class Rollout:
    """Everything of one rollout the shadow needs, half-major. ``observations`` are the exact policy inputs."""
    number: int
    weights: tuple
    observations: torch.Tensor
    zs: torch.Tensor
    raw: torch.Tensor
    native: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    rewards: torch.Tensor  # raw environment units, [N]
    terminations: torch.Tensor
    truncations: torch.Tensor
    next_raw: torch.Tensor
    next_observations: torch.Tensor
    systems: FisherSystems = None
    judges: torch.Tensor = None  # [2, 2, n]: this half's g_real at (lambda .97, lambda 1)
    reference: torch.Tensor = None  # ordinary scores under those judges
    small_reference: torch.Tensor = None


class Shadow:
    def __init__(self, args, encoder_zs, device):
        self.args, self.device, self.encoder_zs = args, device, encoder_zs
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed + 60013)
            self.writer = Writer().to(device)
            self.planted_writers = {name: Writer().to(device) for name in PLANTS}
        self.optimizer = torch.optim.Adam(self.writer.parameters(), lr=args.writer_lr)
        self.planted_optimizers = {k: torch.optim.Adam(w.parameters(), lr=args.writer_lr) for k, w in self.planted_writers.items()}
        self.scales, self.planted_scales = LaggedScales(), {name: LaggedScales() for name in PLANTS}
        self.clean_scale, self.clean_weight = 0.0, 0.0
        self.gain = torch.zeros((), device=device, dtype=torch.float64, requires_grad=True)
        self.gain_optimizer = torch.optim.Adam([self.gain], lr=args.writer_lr)
        self.judge_scale, self.judge_weight = 0.0, 0.0
        self.generator = torch.Generator(device=device)
        self.inverse, self.inverse_stale = None, True
        self.solver = dict(tolerance=args.solver_tolerance, max_iterations=args.solver_iterations, natural=True)
        self.adjoint_solver = dict(tolerance=args.adjoint_tolerance, max_iterations=args.adjoint_iterations, natural=True)
        self.ring = {}
        self.pending_features = None

    # ------------------------------------------------------------ building blocks
    def seed(self, number, stream):
        self.generator.manual_seed(self.args.seed * 1_000_003 + 101 * number + stream)
        return self.generator

    def action_gradient(self, snapshot, raw, alpha, beta, number, stream=0) -> ActionGradient:
        """grad E_a Q under a frozen critic; the same rollout and stream always reuse the same action draws."""
        states = snapshot.normalize(raw)
        return expected_action_gradient(
            lambda a: snapshot.q_and_grad(states, a), alpha, beta, self.args.gradient_draws, self.seed(number, stream))

    @torch.no_grad()
    def successor_values(self, roll, snapshot, values):
        """V(s') [2, T, E/2] on CPU: the next row's value, or a fresh evaluation of the true successor where the row is
        a time limit or the rollout's last step."""
        T, H = self.args.num_steps, self.args.num_envs // 2
        shaped = values.view(2, T, H)
        cut = roll.truncations.view(2, T, H) > 0.5
        cut[:, -1] = True
        following = torch.cat((shaped[:, 1:], shaped[:, -1:]), 1).clone()
        rows = cut.flatten().nonzero().squeeze(-1)
        observations = roll.next_observations[rows]
        alpha, beta = policy_shapes(roll.weights, observations, self.encoder_zs(observations))
        states = snapshot.normalize(roll.next_raw[rows])
        tail = expected_action_gradient(
            lambda a: snapshot.q_and_grad(states, a), alpha, beta, 64, self.seed(roll.number, 3), chunk=64).value
        following.view(-1)[rows] = tail
        return following.double().cpu(), cut.cpu()

    @torch.no_grad()
    def judge(self, roll, snapshot, gradient):
        """Per-state g_real integrands [N, d, 2] at lambda .97 and 1 (the latter for the segment starts only)."""
        T, H, gamma = self.args.num_steps, self.args.num_envs // 2, self.args.gamma
        following, cut = self.successor_values(roll, snapshot, gradient.value)
        rewards, ends = (x.view(2, T, H).double().cpu() for x in (roll.rewards, roll.terminations))
        q_taken = snapshot.q_and_grad(snapshot.normalize(roll.raw), (2 * roll.native - 1)[None], need_grad=False)[0][0].mean(-1)
        out = []
        for lam in (self.args.judge_lambda, 1.0):
            returns = torch.stack([lambda_returns(rewards[h], following[h], ends[h], cut[h], gamma, lam) for h in range(2)])
            out.append(judge_cotangent(roll.alpha, roll.beta, roll.native, returns.to(self.device).flatten(), q_taken, gradient.u0))
        # lambda = 1 is audited on the first half of each segment, so every return holds at least T/2 real rewards
        # (fewer only when a time limit falls inside, where it bootstraps on V_old of the final observation).
        early = (torch.arange(T, device=self.device) < T // 2).repeat_interleave(H).repeat(2)
        out[1] = out[1] * (2.0 * early)[:, None, None]
        return out

    @torch.no_grad()
    def block_shuffle(self, cotangent, number):
        """Permute 32-step blocks within each half; and, separately, give each block a random sign."""
        T, H, span = self.args.num_steps, self.args.num_envs // 2, 32
        blocks = cotangent.view(2, T // span, span, H, -1).movedim(3, 2).flatten(1, 2)  # [2, blocks, span, F]
        generator, count = self.seed(number, 5), blocks.shape[1]
        order = torch.stack([torch.randperm(count, device=self.device, generator=generator) for _ in range(2)])
        signs = 2.0 * torch.randint(2, (2, count, 1, 1), device=self.device, generator=generator) - 1

        def restore(x):
            return x.view(2, T // span, H, span, -1).movedim(2, 3).reshape(cotangent.shape)

        permuted = torch.gather(blocks, 1, order[:, :, None, None].expand_as(blocks))
        return restore(permuted), restore(blocks * signs)

    def _features(self, now, before, alpha, beta, metric):
        return writer_features(now, before.u0, alpha, beta, metric)

    def _plant(self, name, white, features):
        """A known critic error, in whitened units, that is a function of the writer's own inputs."""
        mean = features[..., 5]
        if name == "swamp":
            size = self.args.planted_size * self.scales.u_scale * torch.tanh(3 * mean)
            return torch.stack((size, -size), -1)
        return -2 * white * (mean > 0)[..., None]

    # ------------------------------------------------------------ one shadow rollout
    def run(self, roll, now, before, small):
        """Judge, log, then learn from rollout ``roll``. ``now`` is the critic trained on earlier rollouts only."""
        args, S = self.args, 2
        M = args.batch_size // 2
        with torch.no_grad():
            systems = roll.systems = FisherSystems.build(roll.weights, roll.observations, roll.zs, args.relative_damping, systems=S)
            systems.dense = self.inverse  # from an earlier rollout, so it cannot carry anything between the halves
            gradient = self.action_gradient(now, roll.raw, roll.alpha, roll.beta, roll.number)
            previous = self.action_gradient(before, roll.raw, roll.alpha, roll.beta, roll.number)
            metric = beta_fisher(roll.alpha, roll.beta)
            root, whiten = sym_sqrt(metric), sym_inverse(sym_sqrt(metric))
            features = self._features(gradient, previous, roll.alpha, roll.beta, metric)
            judges = self.judge(roll, now, gradient)
        self.roll_gradient, self.roll_judge = gradient, judges[0]
        self.pending_features = features
        if not self.scales.ready:
            self.refresh_inverse(systems)
            self.end_rollout()
            return None
        cot = lambda u: to_logit_cotangent(systems.slopes, u.to(systems.slopes[0].dtype)).view(S, M, -1)  # noqa: E731
        u0 = gradient.u0.double()
        m, r = self.writer(self.scales.apply(features))
        written = write(u0, m, r, root, self.scales.u_scale)
        cots, planted_features = [cot(u0), cot(written)], {}
        for name in PLANTS:
            now_error = self._plant(name, features[..., :2], features)
            before_error = self._plant(name, features[..., 7:], features)
            planted = planted_features[name] = torch.cat((features[..., :2] + now_error, features[..., 2:7], features[..., 7:] + before_error), -1)
            scales = self.planted_scales[name]
            if not scales.ready:
                scales.update(planted)
            planted_u0 = u0 + sym_apply(root, now_error)
            cots += [cot(planted_u0), cot(write(planted_u0, *self.planted_writers[name](scales.apply(planted)), root, scales.u_scale))]
        columns = ["ordinary", "writer", *(f"{name}_{kind}" for name in PLANTS for kind in ("ordinary", "writer"))]
        with torch.no_grad():
            if small is not None and small.ready:
                small_u = expected_action_gradient(small.q_and_grad(now.normalize(roll.raw)), roll.alpha, roll.beta,
                                                   args.gradient_draws, self.seed(roll.number, 0)).u0
                cots.append(cot(small_u))
                columns.append("small")
            rhs = systems.vjp(torch.stack([c.detach() for c in cots], 2))
            step, residual, iterations = systems.solve(rhs, **self.solver)
            quadratic = systems.quadratic(step)
            judge_c = [cot(c) for c in judges]
            shuffled = self.block_shuffle(judge_c[0], roll.number)
            own = systems.vjp(torch.stack([*judge_c, *shuffled], 2))  # [2 halves, 4 judges, n]
            other = own.flip(0)  # half A's steps meet half B's returns
            scores = torch.stack([normalized_score(step, other[:, j : j + 1], quadratic) for j in range(4)], 1)  # [2, 4, R]
            self.last = {"step": step, "own": own}
            roll.judges = own[:, :2]
            roll.reference = scores[:, :2, 0]
            roll.small_reference = scores[:, :2, -1] if columns[-1] == "small" else None
            scale_now = own[:, 0].norm(dim=-1).mean()
            lagged = self.judge_scale / self.judge_weight if self.judge_weight else scale_now
            mean = scores.mean(0)  # [4 judges, R steps]
            report = {
                "judge_scale": lagged,
                **{f"score/{name}_{j}": mean[i, k] for i, j in enumerate(("lam97", "lam1", "shuffle", "sign"))
                   for k, name in enumerate(columns)},
                "solver/residual": residual.max(), "solver/iterations": torch.tensor(float(iterations)),
            }
        # One global gain rescales the step linearly, so fixed KL removes it exactly.
        gain_score = normalized_score((1 + self.gain) * step[:, 0], other[:, 0], (1 + self.gain).square() * quadratic[:, 0]).mean()
        report["score/gain_lam97"] = gain_score.detach()
        report["gain"] = self.gain.detach().clone()
        self.gain_optimizer.zero_grad()
        (-gain_score / lagged).backward()
        self.gain_optimizer.step()

        with torch.no_grad():
            learners = torch.tensor([1, 3, 5, 7], device=self.device)
            # The noise-free teacher of the "clean" control: what the unplanted critic says on the other half.
            clean = rhs[:, :1].flip(0)
            clean_now = clean.norm(dim=-1).mean()
            clean_lagged = self.clean_scale / self.clean_weight if self.clean_weight else clean_now
            real = other[:, :1] / lagged
            target = torch.cat((real, real, real, clean / clean_lagged), 1)
            adjoint, adjoint_residual, adjoint_iterations = score_adjoint(systems, step[:, learners], rhs[:, learners], target, **self.adjoint_solver)
            # Fisher cosine with the unplanted ordinary step of the same half: how much of a planted error is undone.
            reference = systems.product(step[:, :1])
            for k, name in enumerate(columns[1:8], 1):
                report[f"cosine/{name}"] = ((step[:, k] * reference[:, 0]).sum(-1) / (quadratic[:, 0] * quadratic[:, k]).sqrt()).mean()
            report["solver/adjoint_residual"], report["solver/adjoint_iterations"] = adjoint_residual.max(), torch.tensor(float(adjoint_iterations))
            self.require_converged(residual)
            self.require_converged(adjoint_residual, limit=0.2)
            if roll.number % self.args.solver_audit_every == 0:
                report.update(self._audit_adjoint(systems, step[:, learners], rhs[:, learners], target, adjoint))
            power = lambda u: sym_apply(whiten, u.double()).square().sum((1, 2)).view(S, M).mean(1)  # noqa: E731
            change, moved = step[:, 1] - step[:, 0], rhs[:, 1] - rhs[:, 0]
            report["survive/ordinary"] = ((step[:, 0] * rhs[:, 0]).sum(-1) / power(u0)).mean()
            report["survive/change"] = ((change * moved).sum(-1) / power(written.detach() - u0).clamp_min(1e-300)).mean()
            report["change_power"] = (power(written.detach() - u0) / power(u0)).mean()
            crossed = systems.quadratic(step[:, :2].flip(0)) / quadratic[:, :2].flip(0)
            report["cross_kl/ordinary"], report["cross_kl/writer"] = crossed.mean(0)
            report["m_var"], report["r_var"] = m.detach().var(), r.detach().var()
            report["m_mean"], report["r_mean"] = m.detach().mean(), r.detach().mean()
            report["exact_kl/ordinary"], report["exact_kl/writer"] = self._exact_kl(roll, systems, step[:, :2], quadratic[:, :2])
            self.inverse_stale = iterations > self.args.refresh_iterations
            report["solver/refreshed"] = torch.tensor(float(self.inverse_stale))
            self.refresh_inverse(systems)
        optimizers = (self.optimizer, *self.planted_optimizers.values())
        for column, (optimizer, output) in enumerate(zip(optimizers, cots[1:8:2])):
            optimizer.zero_grad()
            output.backward(0.5 * adjoint[:, :, column].to(output.dtype))
            optimizer.step()
        self.judge_scale = 0.9 * self.judge_scale + 0.1 * scale_now
        self.judge_weight = 0.9 * self.judge_weight + 0.1
        self.clean_scale = 0.9 * self.clean_scale + 0.1 * clean_now
        self.clean_weight = 0.9 * self.clean_weight + 0.1
        for name, planted in planted_features.items():
            self.planted_scales[name].update(planted)
        self.ring[roll.number] = roll
        return report

    @torch.no_grad()
    def refresh_inverse(self, systems):
        systems.dense = None
        if self.inverse_stale:
            self.inverse = None
            self.inverse = systems.dense_inverse(self.args.inverse_inflation)
            self.inverse_stale = False

    @staticmethod
    def require_converged(*residuals, limit=0.02):
        worst = torch.stack([x.max() for x in residuals]).max().item()
        if not worst < limit:  # catches nan too
            raise FloatingPointError(f"Fisher solve did not converge: relative residual {worst}")

    @torch.no_grad()
    def _audit_adjoint(self, systems, step, rhs, target, adjoint):
        """Cosine of the logit gradient against a much tighter solve, for this solver and for v1's (K-FAC, 200 steps)."""
        flat = lambda x: x.permute(0, 2, 1, 3).flatten(2).double()  # noqa: E731
        tight, residual, _ = score_adjoint(systems, step, rhs, target, tolerance=1e-6, max_iterations=3000)
        kept, systems.dense = systems.dense, None
        old, old_residual, _ = score_adjoint(systems, step, rhs, target, tolerance=1e-3, max_iterations=200)
        systems.dense = kept
        cosine = lambda x: torch.nn.functional.cosine_similarity(flat(x), flat(tight), dim=-1)  # noqa: E731
        return {"solver/audit_tight_residual": residual.max(), "solver/adjoint_cosine": cosine(adjoint).min(),
                "solver/v1_adjoint_cosine": cosine(old)[:, 0].mean(), "solver/v1_adjoint_residual": old_residual[:, 0].mean()}

    @torch.no_grad()
    def _exact_kl(self, roll, systems, step, quadratic):
        """Exact Beta KL, on the forming half, of the steps scaled to quadratic KL = 0.01."""
        M, out = self.args.batch_size // 2, []
        for k in range(step.shape[1]):
            total = 0.0
            for h in range(2):
                rows = slice(h * M, (h + 1) * M)
                scaled = split_step(systems.shapes, step[h, k] * (0.02 / quadratic[h, k]).sqrt())
                moved = [w + s.to(w.dtype) for w, s in zip(roll.weights, scaled)]
                old = policy_shapes(roll.weights, roll.observations[rows], roll.zs[rows])
                total = total + 0.5 * exact_kl(*old, *policy_shapes(moved, roll.observations[rows], roll.zs[rows]))
            out.append(total)
        return out

    def end_rollout(self):
        """Fold this rollout's inputs into the lagged scales; nothing at rollout n uses them."""
        if self.pending_features is not None:
            self.scales.update(self.pending_features)
            self.pending_features = None

    # ------------------------------------------------------------ do later critics judge old actions better?
    @torch.no_grad()
    def audit(self, number, now, small):
        """Score steps that critic ``number`` (trained on rollouts < number) forms at rollouts number - k."""
        stored = [(k, self.ring[number - k]) for k in LAGS if number - k in self.ring]
        for old in [n for n in self.ring if n < number - max(LAGS) + 1]:
            del self.ring[old]
        if not stored:
            return {}
        M, use_small = self.args.batch_size // 2, small is not None and small.ready
        columns = []
        for _, roll in stored:
            us = [self.action_gradient(now, roll.raw, roll.alpha, roll.beta, roll.number).u0]
            if use_small:
                us.append(expected_action_gradient(small.q_and_grad(now.normalize(roll.raw)), roll.alpha, roll.beta,
                                                   self.args.gradient_draws, self.seed(roll.number, 0)).u0)
            columns.append(torch.stack([to_logit_cotangent(roll.systems.slopes, u).view(2, M, -1) for u in us], 2))
        systems = FisherSystems.stack([roll.systems for _, roll in stored])
        systems.dense = self.inverse
        step, residual, _ = systems.solve(systems.vjp(torch.cat(columns)), **{**self.solver, "tolerance": self.args.audit_tolerance})
        quadratic = systems.quadratic(step)
        self.require_converged(residual)
        report = {"solver/audit_residual": residual.max()}
        for i, (k, roll) in enumerate(stored):
            rows = slice(2 * i, 2 * i + 2)
            for j, judge in enumerate(("lam97", "lam1")):
                score = normalized_score(step[rows], roll.judges.flip(0)[:, j : j + 1], quadratic[rows])
                report[f"lag{k}/main_{judge}"] = (score[:, 0] - roll.reference[:, j]).mean()
                report[f"lag{k}/main_base_{judge}"] = roll.reference[:, j].mean()
                if use_small and roll.small_reference is not None:
                    report[f"lag{k}/small_{judge}"] = (score[:, 1] - roll.small_reference[:, j]).mean()
                    report[f"lag{k}/small_base_{judge}"] = roll.small_reference[:, j].mean()
        return report

    # ------------------------------------------------------------ cotangents for a real or a measured update
    @torch.no_grad()
    def proposal(self, arm, new, before, raw, alpha, beta, number, judge=None):
        """[N, d, 2] cotangent of one arm at (alpha, beta), all arms from the same critic pair and draws."""
        if arm == "greal":
            return judge
        gradient = self.action_gradient(new, raw, alpha, beta, number, stream=7)
        if arm == "ordinary" or not self.scales.ready:
            return gradient.u0.double()
        previous = self.action_gradient(before, raw, alpha, beta, number, stream=7)
        metric = beta_fisher(alpha, beta)
        features = self._features(gradient, previous, alpha, beta, metric)
        m, r = self.writer(self.scales.apply(features))
        return write(gradient.u0, m, r, sym_sqrt(metric), self.scales.u_scale)

    @torch.no_grad()
    def full_step(self, systems, cotangent):
        """Natural step on the whole rollout; returns (step [n], quadratic, residual)."""
        c = to_logit_cotangent(systems.slopes, cotangent.to(systems.slopes[0].dtype)).view(1, -1, 1, 2 * cotangent.shape[-2])
        systems.dense = self.inverse
        step, residual, _ = systems.solve(systems.vjp(c), **self.solver)
        systems.dense = None
        self.require_converged(residual)
        quadratic = float(systems.quadratic(step))
        if not math.isfinite(quadratic) or quadratic <= 0:
            raise FloatingPointError("nonfinite policy step")
        return step[0, 0], quadratic, float(residual.max())
