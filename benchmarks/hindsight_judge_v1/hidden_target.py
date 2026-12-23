"""Hidden target: does world-judged regret teach a learner to find out first?

A point on a line must sit on a target w ~ N(1, 1) that it never sees. Readings of w are
useless almost everywhere and sharp near x = -2, away from its best guess. Rewards are not
observed. Beliefs are exact Gaussians, so only the credit rule differs between arms.

world    critic C(x, w, z) scores living on as the frozen self z = (mean, variance).
         credit = trace(lam) of [r + C(x', w, z) - C(x, w, z)]        ordinary advantage
                + full trace of [C(x', w, z') - C(x', w, z)]          regret about the last self
greedy   the same without the regret term: a self that never expects to learn
life_w   critic of the whole remaining lifetime that also sees w, GAE(lam). The real rival.
life_b   the same critic seeing only what the policy sees, GAE(lam). Ordinary PPO on beliefs.

Every arm has the same policy, critic size, data, optimizer and critic trace. Each has several
independent learners, trained together as one batch. Gap closed: 0 = plans as if beliefs never
change (certainty equivalent), 1 = dynamic programming optimum.
"""
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

DEVICE = torch.device("cuda")
ARMS = [("world", 0.0), ("world", 0.5), ("world", 0.9), ("world", 1.0),
        ("life_w", 0.0), ("life_w", 0.5), ("life_w", 0.9), ("life_w", 1.0),
        ("life_b", 0.9), ("life_b", 1.0), ("greedy", 0.9)]


@dataclass
class Args:
    learners: int = 8
    """independent learners per arm"""
    lanes: int = 256
    """imagined lives per learner per iteration"""
    elsewhere: float = 0.0
    """share of imagined lives that begin at another place and belief; scoring never does"""
    unsure: float = 0.0
    """share of those other lives that keep the first belief and only change place"""
    begin: str = "scratch"
    """scratch, or optimal: clone the dynamic programming plan first, then train as usual"""
    clone_rounds: int = 200
    entropy: float = 0.0
    """entropy coefficient; keeps trying things for longer"""
    settle: int = 40
    """iterations that train only the critic after cloning"""
    iterations: int = 400
    horizon: int = 60
    clue_width: float = 0.7
    """width of the region where readings are sharp; smaller is harder to stumble on"""
    speed: float = 0.4
    learning_rate: float = 1e-3
    epochs: int = 4
    minibatches: int = 4
    critic_trace: float = 0.95
    width: int = 64
    eval_every: int = 10
    eval_lanes: int = 2048
    seed: int = 1


class Task:
    def __init__(self, args):
        self.args = args

    def noise_var(self, x):
        near = torch.exp(-((x + 2) ** 2) / (2 * self.args.clue_width**2))
        return torch.exp(2 * (math.log(10) - math.log(100) * near))

    def move(self, x, action):
        return x + self.args.speed * action

    def believe(self, x, m, v, y):
        gain = v / (v + self.noise_var(x))
        return m + gain * (y - m), v * (1 - gain)

    @staticmethod
    def expected_reward(x, action, m, v):
        """Reward given the belief held before reading; same mean as the realised reward."""
        return -0.5 * ((x - m) ** 2 + v) - 0.01 * action**2


@torch.no_grad()
def solve(task, frozen=False):
    """Dynamic programming over (x, mean, precision). frozen plans as if the belief never changes."""
    xs = torch.linspace(-4, 5, 91, device=DEVICE)
    ms = torch.linspace(-5, 7, 97, device=DEVICE)
    ps = torch.linspace(0, math.log(6000.0), 41, device=DEVICE)  # log precision
    actions = torch.linspace(-1, 1, 41, device=DEVICE)
    nodes, weights = np.polynomial.hermite_e.hermegauss(9)
    nodes = torch.tensor(nodes, dtype=torch.float32, device=DEVICE)
    weights = torch.tensor(weights / weights.sum(), dtype=torch.float32, device=DEVICE)
    x, m, p = torch.meshgrid(xs, ms, ps, indexing="ij")
    v = torch.exp(-p)

    def look(table, x, m, p):
        """Trilinear interpolation."""
        parts = []
        for grid, value in ((xs, x), (ms, m), (ps, p)):
            place = ((value - grid[0]) / (grid[1] - grid[0])).clamp(0, len(grid) - 1 - 1e-4)
            low = place.floor()
            parts.append((low.long(), place - low))
        total = 0
        for corner in range(8):
            index, weight = [], 1
            for axis, (low, part) in enumerate(parts):
                up = corner >> axis & 1
                index.append(low + up)
                weight = weight * (part if up else 1 - part)
            total = total + weight * table[tuple(index)]
        return total

    value, plan = torch.zeros_like(x), []
    for _ in range(task.args.horizon):
        best, choice = torch.full_like(x, -torch.inf), torch.zeros_like(x)
        for action in actions:
            there = task.move(x, action)
            score = task.expected_reward(there, action, m, v)
            if frozen:
                score = score + look(value, there, m, p)
            else:
                gain = v / (v + task.noise_var(there))
                spread, later = (gain * v).sqrt(), p - torch.log1p(-gain)
                for node, weight in zip(nodes, weights):
                    score = score + weight * look(value, there, m + spread * node, later)
            better = score > best
            best, choice = torch.where(better, score, best), torch.where(better, action, choice)
        value = best
        plan.append(choice)
    plan = plan[::-1]
    start = [torch.tensor([s], device=DEVICE, dtype=torch.float32) for s in (0.0, 1.0, 0.0)]
    return look(value, *start).item(), lambda t, x, m, v: look(plan[t], x, m, -v.log())


@torch.no_grad()
def play(task, act, shape):
    """Mean lifetime score with common random worlds and readings. act(t, x, m, v) -> action."""
    draw = torch.Generator(device=DEVICE).manual_seed(12345)
    w = 1 + torch.randn(shape[-1], device=DEVICE, generator=draw).expand(shape)
    x, m, v = torch.zeros(shape, device=DEVICE), torch.ones(shape, device=DEVICE), torch.ones(shape, device=DEVICE)
    total, farthest = torch.zeros(shape, device=DEVICE), torch.zeros(shape, device=DEVICE)
    for t in range(task.args.horizon):
        action = act(t, x, m, v)
        x = task.move(x, action)
        total += task.expected_reward(x, action, m, v)
        farthest = torch.minimum(farthest, x)
        y = w + task.noise_var(x).sqrt() * torch.randn(shape[-1], device=DEVICE, generator=draw)
        m, v = task.believe(x, m, v, y)
    return total.mean(-1), farthest.mean(-1), v.mean(-1)


class Nets:
    """One small MLP per learner, evaluated as a batch. Inputs are (learners, rows, features)."""

    def __init__(self, count, sizes, last):
        self.weights, self.biases = [], []
        for layer, (a, b) in enumerate(zip(sizes, sizes[1:])):
            gain = last if layer == len(sizes) - 2 else 2**0.5
            stack = torch.stack([torch.nn.init.orthogonal_(torch.empty(b, a), gain).T for _ in range(count)])
            self.weights.append(stack.contiguous().to(DEVICE).requires_grad_())
            self.biases.append(torch.zeros(count, 1, b, device=DEVICE, requires_grad=True))

    def __call__(self, h):
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            h = torch.baddbmm(bias, h, weight)
            if layer < len(self.weights) - 1:
                h = torch.tanh(h)
        return h

    def parameters(self):
        return self.weights + self.biases


def main():
    args = tyro.cli(Args)
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    began, task, T = time.perf_counter(), Task(args), args.horizon

    best_value, best_plan = solve(task)
    _, still_plan = solve(task, frozen=True)
    best, best_low, _ = (x.item() for x in play(task, best_plan, (200_000,)))
    still, still_low, _ = (x.item() for x in play(task, still_plan, (200_000,)))
    print(f"optimum: dp {best_value:.3f}, played {best:.3f} (reaches x={best_low:.2f}) | "
          f"never expects to learn: {still:.3f} (reaches x={still_low:.2f}) | {time.perf_counter() - began:.0f}s", flush=True)
    def scripted(edge, sure):
        """Walk to edge until the variance is below sure, then sit on the best guess."""
        def act(t, x, m, v):
            return (((torch.where(v > sure, edge, 1.0 * m)) - x) / args.speed).clamp(-1, 1)
        return act

    for edge, sure in ((0.0, 2.0), (-1.0, 0.2), (-1.4, 0.2), (-1.8, 0.1)):
        first = play(task, scripted(edge, sure), (200_000,))
        print(f"scripted: look at {edge} until variance < {sure}: {first[0].item():.3f}", flush=True)
    # The learners are scored on fewer worlds, so the ends of the scale must use the same ones.
    top, bottom = (play(task, plan, (args.eval_lanes,))[0].item() for plan in (best_plan, still_plan))

    kinds = [kind for kind, _ in ARMS for _ in range(args.learners)]
    P, N = len(kinds), args.lanes
    lam = torch.tensor([l for _, l in ARMS for _ in range(args.learners)], device=DEVICE)[:, None]
    frozen = torch.tensor([k in ("world", "greedy") for k in kinds], device=DEVICE)[:, None]
    regretful = torch.tensor([k == "world" for k in kinds], device=DEVICE)[:, None]
    sees_w = torch.tensor([k != "life_b" for k in kinds], device=DEVICE)[:, None].float()
    policy, critic = Nets(P, (4, args.width, args.width, 2), 0.01), Nets(P, (5, args.width, args.width, 1), 1.0)
    optimizer = torch.optim.Adam(policy.parameters() + critic.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
    unit = 0.1  # reward scale, shared by every arm

    def look(t, x, m, v):
        when = torch.full_like(x, 2 * t / T - 1)
        return torch.stack((x / 2, m / 2, v.log() / 4, when), -1)

    def judge(t, x, w, m, v):
        """Critic value; zero once the life is over."""
        if t == T:
            return torch.zeros_like(x)
        return critic(torch.cat((look(t, x, m, v), (sees_w * w / 2)[..., None]), -1)).squeeze(-1)

    def heads(seen):
        return (F.softplus(policy(seen)) + 1).unbind(-1)

    def log_prob(alpha, beta, u):
        return ((alpha - 1) * u.log() + (beta - 1) * torch.log1p(-u)
                + torch.lgamma(alpha + beta) - torch.lgamma(alpha) - torch.lgamma(beta))

    def loss_fn(seen, u, old_logp, credit, inputs, target):
        alpha, beta = heads(seen)
        ratio = (log_prob(alpha, beta, u) - old_logp).exp()
        total = alpha + beta
        entropy = (torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(total)
                   - (alpha - 1) * torch.digamma(alpha) - (beta - 1) * torch.digamma(beta)
                   + (total - 2) * torch.digamma(total))
        push = torch.minimum(credit * ratio, credit * ratio.clamp(0.8, 1.2))
        miss = (critic(inputs).squeeze(-1) - target) ** 2
        return -(push + args.entropy * entropy).mean(-1).sum() + 0.5 * miss.mean(-1).sum()  # learners stay independent

    def greedy_mean(t, x, m, v):
        alpha, beta = heads(look(t, x, m, v))
        return 2 * alpha / (alpha + beta) - 1

    loss_fn = torch.compile(loss_fn, fullgraph=True, dynamic=False)

    def clip(params):
        norm = torch.sqrt(sum(p.grad.square().sum((1, 2)) for p in params))
        for p in params:
            p.grad.mul_((0.5 / (norm + 1e-6)).clamp(max=1)[:, None, None])

    @torch.no_grad()
    def live(x, w, m, v, first=None):
        """Imagined lives from here: rows, credit, critic targets and the true scaled return."""
        rows, plain, regret, values, total = [], [], [], [], 0.0
        for t in range(T):
            seen = look(t, x, m, v)
            alpha, beta = heads(seen)
            u = torch.distributions.Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1 - 1e-6)
            if t == 0 and first is not None:
                u = torch.full_like(u, first)
            action = 2 * u - 1
            now = judge(t, x, w, m, v)
            rows.append((seen, u, log_prob(alpha, beta, u), torch.cat((seen, (sees_w * w / 2)[..., None]), -1)))
            x = task.move(x, action)
            reward = unit * (-0.5 * (x - w) ** 2 - 0.01 * action**2)
            total = total + reward
            m2, v2 = task.believe(x, m, v, w + task.noise_var(x).sqrt() * torch.randn_like(x))
            old_self, new_self = judge(t + 1, x, w, m, v), judge(t + 1, x, w, m2, v2)
            plain.append(reward + torch.where(frozen, old_self, new_self) - now)
            regret.append(torch.where(regretful, new_self - old_self, 0.0))
            values.append(now)
            m, v = m2, v2
        credits, targets = [], []
        ordinary, later, fit = (torch.zeros_like(x) for _ in range(3))
        for t in reversed(range(T)):
            ordinary, later = plain[t] + lam * ordinary, regret[t] + later
            fit = plain[t] + args.critic_trace * fit
            credits.append(ordinary + later)
            targets.append(values[t] + fit)
        credit, target = (torch.stack(z[::-1], 1).flatten(1) for z in (credits, targets))
        return rows, credit, target, total

    if args.begin == "optimal":
        cloner = torch.optim.Adam(policy.parameters(), lr=3e-3, fused=True)
        for round_ in range(args.clone_rounds):
            for group in cloner.param_groups:
                group["lr"] = 3e-3 * (1 - round_ / args.clone_rounds)
            with torch.no_grad():
                x = torch.where(torch.rand(4096, device=DEVICE) < 0.5, 6 * torch.rand(4096, device=DEVICE) - 3, 0.0)
                m, v = torch.ones_like(x), torch.ones_like(x)
                # Half the lives follow the copy itself, so it learns to recover from its own errors.
                mine = torch.arange(4096, device=DEVICE) % 2 == 0
                w, seen, aim = 1 + torch.randn_like(x), [], []
                for t in range(T):
                    action, view = best_plan(t, x, m, v), look(t, x, m, v)
                    seen.append(view)
                    aim.append((action + 1) / 2)
                    alpha, beta = heads(view.expand(P, -1, -1))
                    copy = (2 * alpha / (alpha + beta) - 1)[round_ % P]
                    x = task.move(x, torch.where(mine, copy, action + 0.2 * torch.randn_like(x)).clamp(-1, 1))
                    m, v = task.believe(x, m, v, w + task.noise_var(x).sqrt() * torch.randn_like(x))
                seen, aim = torch.cat(seen), torch.cat(aim)
            for pick in torch.randperm(len(aim), device=DEVICE).chunk(30):
                alpha, beta = heads(seen[pick].expand(P, -1, -1))
                total = alpha + beta
                loss = (100 * (alpha / total - aim[pick]) ** 2 + (total.log() - math.log(16)) ** 2).mean(-1).sum()
                cloner.zero_grad(set_to_none=True)
                loss.backward()
                cloner.step()
        copied = (play(task, greedy_mean, (P, args.eval_lanes))[0] - bottom) / (top - bottom)
        print(f"copy of the optimum closes {copied.median():.2f} (worst {copied.min():.2f}) of the gap", flush=True)
        if copied.median() < 0.7:
            raise RuntimeError("the copy is too poor for this check to mean anything")
    settling = args.settle if args.begin == "optimal" else 0

    curve, steps = [], []
    for iteration in range(args.iterations + 1):
        if iteration % args.eval_every == 0:
            score, low, left = play(task, greedy_mean, (P, args.eval_lanes))
            closed = (score - bottom) / (top - bottom)
            curve.append(closed.view(len(ARMS), -1).cpu())
            steps.append(iteration * N * T)
            if iteration % 100 == 0:
                print(iteration, " ".join(f"{k}{l}:{c:.2f}" for (k, l), c in zip(ARMS, curve[-1].median(1)[0])),
                      f"{time.perf_counter() - began:.0f}s", flush=True)
        if iteration == args.iterations:
            break
        with torch.no_grad():
            # A belief this learner could come to hold: m scatters by what it has learned,
            # and the world is drawn from the belief, so every imagined life is honest.
            away = (torch.arange(N, device=DEVICE) < args.elsewhere * N).expand(P, N)
            informed = away & (torch.rand(P, N, device=DEVICE) >= args.unsure)
            v = torch.where(informed, torch.exp(-7 * torch.rand(P, N, device=DEVICE)), 1.0)
            m = 1 + (1 - v).sqrt() * torch.randn(P, N, device=DEVICE)
            w = m + v.sqrt() * torch.randn(P, N, device=DEVICE)
            x = torch.where(away, 6 * torch.rand(P, N, device=DEVICE) - 3, 0.0)
            rows, credit, target, _ = live(x, w, m, v)
            seen, u, logp, inputs = (torch.stack(z, 1).flatten(1, 2) for z in zip(*rows))
            credit = (credit - credit.mean(1, keepdim=True)) / (credit.std(1, keepdim=True) + 1e-8)
            if iteration < settling:
                credit = torch.zeros_like(credit)
        for _ in range(args.epochs):
            for pick in torch.randperm(N * T, device=DEVICE).chunk(args.minibatches):
                loss = loss_fn(seen[:, pick], u[:, pick], logp[:, pick], credit[:, pick], inputs[:, pick], target[:, pick])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip(policy.parameters())
                clip(critic.parameters())
                optimizer.step()

    curve = torch.stack(curve)  # (evals, arms, learners)
    print(f"\n{'arm':<12}{'final median':>13}{'worst':>8}{'best':>8}{'mean':>8}{'area':>8}   steps to 50% / 90% (median)  farthest x")
    # What the learner does at the first moment of life, still believing the target is at 1.
    places = torch.tensor([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0], device=DEVICE)
    unsure, one = torch.ones_like(places), torch.ones_like(places)
    with torch.no_grad():
        chosen = greedy_mean(0, *(z.expand(P, -1) for z in (places, one, unsure))).view(len(ARMS), -1, len(places))
    print("first action by place, unsure:", " ".join(f"{z:7.1f}" for z in places.tolist()))
    print(f"{'optimal':<30}", " ".join(f"{z:7.2f}" for z in best_plan(0, places, one, unsure).tolist()))
    for (kind, l), row in zip(ARMS, chosen.median(1)[0]):
        print(f"{kind + ' ' + str(l):<30}", " ".join(f"{z:7.2f}" for z in row.tolist()))
    # Audit: still unsure, forced one step towards the clue or away from it, then its own policy.
    print("audit: towards minus away, in units of the score: what it was worth | what the credit said")
    for place in (-1.0, -0.5, 0.0):
        worth, said = [], []
        torch.manual_seed(99)
        w = 1 + torch.randn(P, 8192, device=DEVICE)
        for first in (0.02, 0.98):
            one = torch.ones_like(w)
            _, credit, _, total = live(place * one, w, one, one, first)
            worth.append(total.mean(1) / unit)
            said.append(credit[:, : w.shape[1]].mean(1) / unit)
        gaps = [(z[0] - z[1]).view(len(ARMS), -1).median(1)[0].tolist() for z in (worth, said)]
        print(f"  from {place:4.1f}: " + "  ".join(f"{k}{l}:{a:.1f}|{b:.1f}" for (k, l), a, b in zip(ARMS, *gaps)))
    # Taken to the clue by hand, does it use what it reads?
    def guided(t, x, m, v):
        return torch.where(v > 0.2, ((-1.4 - x) / args.speed).clamp(-1, 1), greedy_mean(t, x, m, v))
    led = (play(task, guided, (P, args.eval_lanes))[0] - bottom) / (top - bottom)
    print("gap closed when led to the clue:", " ".join(f"{k}{l}:{z:.2f}" for (k, l), z in zip(ARMS, led.view(len(ARMS), -1).median(1)[0].tolist())))
    low, result = low.view(len(ARMS), -1), {}
    for i, (kind, l) in enumerate(ARMS):
        c = curve[:, i]
        final = c[-5:].mean(0)

        def reach(level):
            hit = c.median(1)[0] >= level
            return f"{steps[int(hit.float().argmax())] / 1e6:.2f}M" if hit.any() else "never"

        result[f"{kind}_{l}"] = {"final": final.tolist(), "curve": c.median(1)[0].tolist()}
        print(f"{kind + ' ' + str(l):<12}{final.median():>13.3f}{final.min():>8.3f}{final.max():>8.3f}{final.mean():>8.3f}"
              f"{c.mean():>8.3f}   {reach(0.5):>8} / {reach(0.9):<8}{low[i].median():>16.2f}")
    result |= {"args": vars(args), "steps": steps, "optimum": best, "dp_value": best_value, "never_learns": still}
    name = f"w{args.clue_width}_h{T}_n{N}_e{args.elsewhere}_u{args.unsure}_{args.begin}_ent{args.entropy}"
    out = Path(__file__).parent / "results" / f"hidden_target_{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result))
    stamp = int(time.time())
    for i, (kind, l) in enumerate(ARMS):
        with SummaryWriter(str(ROOT / f"runs/HiddenTarget-{name}__{kind}_{l}__{args.seed}__{stamp}")) as writer:
            for step, c in zip(steps, curve[:, i]):
                writer.add_scalar("charts/gap_closed_median", c.median(), step)
                writer.add_scalar("charts/gap_closed_worst", c.min(), step)
    print(f"{time.perf_counter() - began:.0f}s")


if __name__ == "__main__":
    main()
