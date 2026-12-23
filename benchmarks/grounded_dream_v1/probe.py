"""What does an imagined push do to the real cheetah? Exact physics is the referee.

Loads one snapshot saved by ppo_continuous_action_grounded_dream_v2.py (state before
the chunk is used) and reports:

direction  True policy gradient at on-policy states against the pushes available to
           the learner. Truth is exact physics lived for 256 steps with no trace decay.
           Cosines are noise-corrected with two independent halves; "one_chunk" ones
           keep the noise of a single real chunk, which is what training sees.
practice   The same policy trained further on one frozen source of experience, then
           scored in exact physics (delivered) and in the learned worlds (promised).
"""
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cleanrl.ppo_continuous_action_grounded_dream_v2 import (  # noqa: E402
    Agent,
    LearnedWorlds,
    PhysicsWorld,
    grounded_loss,
)
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.shared.sampling import sample_beta_actions  # noqa: E402

DEVICE = torch.device("cuda")
ENVS, OBS, ACT = 16, 17, 6


@dataclass
class Args:
    snapshot: str
    """snapshot file, or a run name and step as NAME:STEP (first snapshot at or after STEP)"""
    part: str = "direction"
    """direction or practice"""
    replicas: int = 16
    """independent real chunks replayed in exact physics"""
    repeats: int = 8
    """fresh first actions per state for each gradient"""
    horizon: int = 256
    practice: tuple[int, ...] = (1, 4, 16, 64)
    """dreams of practice after which to score the policy"""
    eval_lanes: int = 4096


class Probe:
    def __init__(self, path):
        self.snap = snap = torch.load(path, map_location=DEVICE, weights_only=False)
        self.args = SimpleNamespace(**snap["args"])
        spaces = SimpleNamespace(
            single_action_space=gym.spaces.Box(-1.0, 1.0, (ACT,), np.float32),
            single_observation_space=gym.spaces.Box(-np.inf, np.inf, (OBS,), np.float64),
        )
        self.agent = Agent(spaces, self.args.splitk_chunks).to(DEVICE)
        self.agent.load_state_dict(snap["agent"])
        self.actor = tuple(self.agent.actor.parameters())
        self.critic = tuple(self.agent.critic.parameters())
        self.physics = PhysicsWorld("HalfCheetah-v4")
        self.learned = LearnedWorlds(self.args.num_worlds, OBS, ACT, self.args.world_width).to(DEVICE)
        self.learned.load_state_dict(snap["worlds"])
        self.scale = snap["scale"]
        self.gamma = self.args.gamma

    def see(self, raw, env):
        return ((raw - self.snap["means"][env]) / self.snap["stds"][env]).clamp(-10, 10)

    def policy(self, raw, env):
        seen = self.see(raw, env)
        return (seen, *self.agent.get_policy_and_value(seen))

    def step(self, world, raw, action):
        """Lanes are dealt to worlds in contiguous blocks, so each life keeps its world."""
        shape = (world.count, -1)
        noise = torch.randn((world.count, len(raw) // world.count, OBS + 1), device=DEVICE)
        after, reward = world(raw.view(*shape, OBS), action.view(*shape, ACT), noise)
        return after.reshape(-1, OBS).clone(), reward.reshape(-1).clone()

    def act(self, alpha, beta):
        return sample_beta_actions(alpha, beta, self.agent.action_low, self.agent.action_high)

    @torch.no_grad()
    def live(self, world, raw, env, steps):
        """Rollout from raw under the current policy. Lists of rows, plus the closing value."""
        rows = []
        for _ in range(steps):
            seen, alpha, beta, value = self.policy(raw, env)
            native, action = self.act(alpha, beta)
            logprob = self.agent.action_logprob(alpha, beta, native)
            raw_next, reward = self.step(world, raw, action)
            rows.append((seen, native, logprob, value.squeeze(-1), reward * self.scale, raw, action))
            raw = raw_next
        return rows, self.policy(raw, env)[3].squeeze(-1), raw

    @torch.no_grad()
    def first_credit(self, world, raw, env, steps, decay):
        """Advantage of a fresh first action, living on in the world."""
        shuffle = torch.randperm(len(raw), device=DEVICE)  # deal states to worlds at random
        seen = native = None
        state, lanes = raw[shuffle], env[shuffle]
        credit, weight, value = torch.zeros(len(raw), device=DEVICE), 1.0, None
        for step in range(steps):
            observed, alpha, beta, now = self.policy(state, lanes)
            now = now.squeeze(-1)
            if step:
                credit += weight * (reward + self.gamma * now - value)
                weight *= self.gamma * decay
            action01, action = self.act(alpha, beta)
            if step == 0:
                seen, native = observed, action01
            state, reward = self.step(world, state, action)
            reward, value = reward * self.scale, now
        now = self.policy(state, lanes)[3].squeeze(-1)
        return seen, native, credit + weight * (reward + self.gamma * now - value)

    def gradient(self, seen, native, credit):
        """Uncentred score-function gradient on the actor, averaged over rows."""
        total = [torch.zeros_like(p) for p in self.actor]
        parts = seen.split(16384), native.split(16384), credit.split(16384)
        for obs, act, adv in zip(*parts):
            alpha, beta = (F.softplus(self.agent.actor(obs)) + 1).chunk(2, dim=-1)
            loss = -(adv * self.agent.action_logprob(alpha, beta, act)).sum() / len(seen)
            for slot, grad in zip(total, torch.autograd.grad(loss, self.actor)):
                slot += grad
        return torch.cat([t.flatten() for t in total])

    def halves(self, world, raw, env, steps, decay, repeats):
        out = []
        for _ in range(2):
            grads = []
            for _ in range(repeats // 2):
                seen, native, credit = self.first_credit(world, raw, env, steps, decay)
                grads.append(self.gradient(seen, native, credit - credit.mean()))
            out.append(torch.stack(grads).mean(0))
        return out

    def direction(self, cfg):
        chunk, steps = self.snap["chunk"], self.args.num_steps
        env = torch.arange(ENVS, device=DEVICE).repeat(cfg.replicas)
        start = chunk["inputs"][:ENVS, :OBS].repeat(cfg.replicas, 1)
        rows, _, last = self.live(self.physics, start, env, steps)
        raw = torch.stack([r[5] for r in rows])  # (T, lanes, obs)
        after = torch.cat((raw[1:], last[None]))
        action, native = (torch.stack([r[i] for r in rows]) for i in (6, 1))
        reward = torch.stack([r[4] for r in rows])
        flat_env = env.repeat(steps)
        flat = raw.flatten(0, 1)
        with torch.no_grad():
            happened = reward.flatten() + self.gamma * self.policy(after.flatten(0, 1), flat_env)[3].squeeze(-1)
            expected = torch.zeros_like(happened)
            for _ in range(self.args.action_samples):
                a = action.flatten(0, 1).expand(self.learned.count, -1, -1)
                noise = torch.randn((*a.shape[:-1], OBS + 1), device=DEVICE)
                nxt, rew = self.learned(flat.expand(self.learned.count, -1, -1), a, noise)
                for k in range(self.learned.count):
                    worth = rew[k] * self.scale + self.gamma * self.policy(nxt[k], flat_env)[3].squeeze(-1)
                    expected += worth / (self.learned.count * self.args.action_samples)
            surprise = (happened - expected).view(steps, -1)
            seen = self.see(flat, flat_env).view(steps, -1, OBS)
        pushes = {
            "truth": self.halves(self.physics, flat, flat_env, cfg.horizon, 1.0, 2 * cfg.repeats),
            "physics_short": self.halves(self.physics, flat, flat_env, 32, 0.95, cfg.repeats),
            "learned_short": self.halves(self.learned, flat, flat_env, 32, 0.95, cfg.repeats),
            "learned_long": self.halves(self.learned, flat, flat_env, cfg.horizon, 1.0, 2 * cfg.repeats),
        }
        grounds = {}
        for decay in (0.95, 0.99, 1.0):
            credit, running = torch.empty_like(surprise), torch.zeros_like(surprise[0])
            for t in reversed(range(steps)):
                running = surprise[t] + self.gamma * decay * running
                credit[t] = running
            per_chunk = []
            for replica in range(cfg.replicas):
                lanes = slice(replica * ENVS, (replica + 1) * ENVS)
                mine = credit[:, lanes].flatten()
                per_chunk.append(
                    self.gradient(seen[:, lanes].flatten(0, 1), native[:, lanes].flatten(0, 1), mine - mine.mean())
                )
            grounds[decay] = torch.stack(per_chunk)

        def inner(a, b):
            """Product of two noisy vectors whose halves are independent across vectors and within."""
            if a is b:
                return a[0] @ a[1]
            return (a[0] + a[1]) @ (b[0] + b[1]) / 4

        def cosine(a, b):
            return (inner(a, b) / (inner(a, a).clamp_min(1e-20) * inner(b, b).clamp_min(1e-20)).sqrt()).item()

        truth = pushes["truth"]
        size = inner(truth, truth)
        out = {"truth_norm": size.clamp_min(0).sqrt().item(),
               "truth_split_half": F.cosine_similarity(*truth, dim=0).item()}
        for name, push in pushes.items():
            if name != "truth":
                out[f"{name}/cos_truth"] = cosine(push, truth)
                out[f"{name}/projection"] = (inner(push, truth) / size).item()
                out[f"{name}/split_half"] = F.cosine_similarity(*push, dim=0).item()
        dream = pushes["learned_short"]
        mean_dream, mean_truth = sum(dream) / 2, sum(truth) / 2
        missing = [t - d for t, d in zip(truth, dream)]
        out["missing/size_over_truth"] = (inner(missing, missing).clamp_min(0) / size).sqrt().item()
        out["learned_short/cos_truth_raw"] = F.cosine_similarity(mean_dream, mean_truth, dim=0).item()
        for decay, chunks in grounds.items():
            half = [chunks[::2].mean(0), chunks[1::2].mean(0)]
            both = [d + g for d, g in zip(dream, half)]
            tag = f"ground_{decay}"
            out[f"{tag}/cos_missing"] = cosine(half, missing)
            out[f"{tag}/repairs"] = (inner(half, missing) / inner(missing, missing)).item()
            out[f"{tag}/cos_truth_endless_data"] = cosine(both, truth)
            single = mean_dream + chunks
            out[f"{tag}/cos_truth_one_chunk"] = F.cosine_similarity(single, mean_truth[None]).mean().item()
            noise = chunks.var(0).sum()
            out[f"{tag}/noise_over_signal"] = (noise / inner(half, half).clamp_min(1e-20)).sqrt().item()
            # Weight that would minimise squared error to the truth given one chunk.
            out[f"{tag}/best_weight"] = (inner(half, missing) / (inner(half, half) + noise)).item()
        out["surprise_std"], out["surprise_mean"] = surprise.std().item(), surprise.mean().item()
        return out

    @torch.no_grad()
    def score(self, world, lanes, steps=1000):
        """Undiscounted return of full episodes from the reset distribution."""
        lanes -= lanes % (world.count * ENVS)
        noise = torch.Generator(device=DEVICE).manual_seed(7)
        raw = torch.cat((torch.empty((lanes, 8), device=DEVICE).uniform_(-0.1, 0.1, generator=noise),
                         0.1 * torch.randn((lanes, 9), device=DEVICE, generator=noise)), 1)
        env, total = torch.arange(lanes, device=DEVICE) % ENVS, torch.zeros(lanes, device=DEVICE)
        for _ in range(steps):
            _, alpha, beta, _ = self.policy(raw, env)
            raw, reward = self.step(world, raw, self.act(alpha, beta)[1])
            total += reward
        return total.mean().item()

    @torch.no_grad()
    def experience(self, world):
        """One dream, as in training: half from the new chunk, half from the recent window."""
        a, chunk, window = self.args, self.snap["chunk"]["inputs"], self.snap["window_inputs"]
        half = a.dream_lanes // 2
        fresh, old = (torch.randint(len(x), (half,), device=DEVICE) for x in (chunk, window))
        raw = torch.cat((chunk[fresh, :OBS], window[old, :OBS]))
        env = torch.cat((fresh, old)) % ENVS
        order = torch.randperm(len(raw), device=DEVICE)
        rows, tail, _ = self.live(world, raw[order], env[order], a.dream_steps)
        seen, native, logprob, value, reward = (torch.stack([r[i] for r in rows]) for i in range(5))
        return self.batch(seen, native, logprob, value, *self.gae(reward, value, tail))

    def gae(self, reward, value, tail, cut=None):
        advantage, running = torch.empty_like(reward), torch.zeros_like(tail)
        for t in reversed(range(len(reward))):
            after = tail if t == len(reward) - 1 else value[t + 1]
            running = reward[t] + self.gamma * after - value[t] + self.gamma * self.args.gae_lambda * running
            advantage[t] = running
        return advantage, advantage + value

    def batch(self, seen, native, logprob, value, advantage, returns):
        flat = [x.flatten(0, 1) for x in (seen, native, logprob, value, advantage, returns)]
        spread = flat[4].std() + 1e-8
        flat[4] = (flat[4] - flat[4].mean()) / spread
        names = "observations", "native_actions", "old_logprobs", "old_values", "advantages", "returns"
        return dict(zip(names, flat)), spread

    @torch.no_grad()
    def real_experience(self):
        """The real chunk alone, tiled to a dream's size, so only the source of experience differs."""
        chunk, a = self.snap["chunk"], self.args
        env = torch.arange(len(chunk["inputs"]), device=DEVICE) % ENVS
        seen = chunk["observations"]
        value = self.agent.critic(seen).squeeze(-1)
        after = self.agent.critic(self.see(chunk["after"], env)).squeeze(-1)
        delta = (chunk["rewards"] * self.scale + self.gamma * after - value).view(a.num_steps, ENVS)
        cut = 1 - chunk["truncations"].view(a.num_steps, ENVS)
        advantage, running = torch.empty_like(delta), torch.zeros(ENVS, device=DEVICE)
        for t in reversed(range(a.num_steps)):
            running = delta[t] + self.gamma * a.gae_lambda * cut[t] * running
            advantage[t] = running
        with torch.no_grad():
            alpha, beta = (F.softplus(self.agent.actor(seen)) + 1).chunk(2, dim=-1)
            logprob = self.agent.action_logprob(alpha, beta, chunk["native_actions"])
        copies = a.dream_lanes * a.dream_steps // len(seen)
        fields = seen, chunk["native_actions"], logprob, value, advantage.flatten(), advantage.flatten() + value
        return self.batch(*(x.repeat(copies, *[1] * (x.ndim - 1))[None] for x in fields))

    def practice(self, source, amounts, lanes, grounding=0.0):
        """Train on one frozen source; the worlds never see the outcome."""
        a, chunk = self.args, self.snap["chunk"]
        self.agent.load_state_dict(self.snap["agent"])
        optimizer = torch.optim.Adam(self.agent.parameters(), lr=a.learning_rate, eps=1e-5, fused=True)
        optimizer.load_state_dict(self.snap["optimizer"])
        settings = SimpleNamespace(**{**self.snap["args"], "grounding": grounding})
        copies = a.dream_lanes * a.dream_steps // len(chunk["inputs"])
        out = {}
        for done in range(1, max(amounts) + 1):
            fields, spread = self.real_experience() if source is None else self.experience(source)
            with torch.no_grad():
                alpha, beta = (F.softplus(self.agent.actor(chunk["observations"])) + 1).chunk(2, dim=-1)
                anchor = self.agent.action_logprob(alpha, beta, chunk["native_actions"])
                residual = chunk["residual"] - chunk["residual"].mean()
                residual = (anchor - chunk["logprobs"]).exp() * residual / spread
            fields |= {"real_observations": chunk["observations"].repeat(copies, 1),
                       "real_actions": chunk["native_actions"].repeat(copies, 1),
                       "real_logprobs": anchor.repeat(copies), "residuals": residual.repeat(copies)}
            for _ in range(a.update_epochs):
                for rows in torch.randperm(len(anchor) * copies, device=DEVICE).chunk(a.num_minibatches):
                    loss, _ = grounded_loss(self.agent, settings, **{k: v[rows] for k, v in fields.items()})
                    optimizer.zero_grad()
                    loss.backward()
                    for group in (self.actor, self.critic):
                        torch.nn.utils.clip_grad_norm_(group, a.max_grad_norm, foreach=True)
                    optimizer.step()
                    self.agent.normalize_matrices()
            if done in amounts:
                out[done] = {"delivered": self.score(self.physics, lanes), "promised": self.score(self.learned, lanes)}
        self.agent.load_state_dict(self.snap["agent"])
        return out


def main():
    cfg = tyro.cli(Args)
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    if ":" in cfg.snapshot:
        name, due = cfg.snapshot.split(":")
        newest = max(Path("runs").glob(f"HalfCheetah-v4__{name}__1__*"), key=lambda run: run.name)
        saved = sorted(newest.glob("snapshot_*.pt"), key=lambda file: int(file.stem.split("_")[1]))
        cfg.snapshot = str(next(file for file in saved if int(file.stem.split("_")[1]) >= int(due)))
    probe, began = Probe(cfg.snapshot), time.perf_counter()
    step = probe.snap["global_step"]
    result = {"snapshot": cfg.snapshot, "global_step": step}
    if cfg.part == "direction":
        result["direction"] = probe.direction(cfg)
        print(json.dumps(result, indent=1), f"{time.perf_counter() - began:.0f}s", flush=True)
    else:
        result["before"] = {"delivered": probe.score(probe.physics, cfg.eval_lanes),
                            "promised": probe.score(probe.learned, cfg.eval_lanes)}
        print(json.dumps(result), flush=True)
        arms = {"learned": (probe.learned, 0.0), "learned_grounded": (probe.learned, 1.0),
                "physics": (probe.physics, 0.0), "real_only": (None, 0.0)}
        result["practice"] = {}
        for name, (source, grounding) in arms.items():
            result["practice"][name] = probe.practice(source, cfg.practice, cfg.eval_lanes, grounding)
            print(name, json.dumps(result["practice"][name]), f"{time.perf_counter() - began:.0f}s", flush=True)
    run = Path(cfg.snapshot).parent.name.split("__")[1]
    out = Path(__file__).parent / "results" / f"{run}_{step}_{cfg.part}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    with SummaryWriter(f"runs/HalfCheetah-v4__probe_{cfg.part}_{run}__1__{int(time.time())}") as writer:
        for key, value in result.get("direction", {}).items():
            writer.add_scalar(f"direction/{key}", value, step)
        for name, scores in result.get("practice", {}).items():
            for amount, score in scores.items():
                for kind, value in score.items():
                    writer.add_scalar(f"practice_{kind}/{name}_x{amount}", value - result["before"][kind], step)


if __name__ == "__main__":
    main()
