"""Does a frozen session_belief agent learn inside a session, or only warm up?

Weights and normalizers are frozen, and every stream lives one fresh session of M ordinary
episodes. All arms share reset states and action noise (inverse-CDF Beta sampling from
shared uniforms), so episode 1 is identical and later differences come from S alone:

  own    S carried from the stream's own earlier episodes
  blank  S = 0 (and no previous action or reward) at every reset
  other  at each reset, S from another stream's own-arm session, same number of episodes

A climb in ``own`` alone may be warm-up. In-context learning needs own > other as well.
The belief table scores predictions of the own-arm data under the same three contexts.
Streams are the independent unit in every interval.
"""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import betaincinv
from scipy.stats import t as student_t

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host
from cleanrl.shared.staggered_envs import episode_horizon


def interval(per_stream):
    x = np.asarray(per_stream, dtype=np.float64)
    half = student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": float(x.mean()), "low": float(x.mean() - half), "high": float(x.mean() + half)}


class Evaluator:
    def __init__(self, trainer, checkpoint, streams, seed, env_threads=4, compiled=True):
        self.trainer = m = trainer
        self.args = args = m.Args(**checkpoint["args"])
        self.streams, self.seed, self.env_threads = streams, seed, env_threads
        self.horizon, self.episodes = episode_horizon(args.env_id), args.episodes
        probe = make_mujoco_vector_env(args.env_id, 1, num_threads=1)
        self.obs_dim, self.act_dim = probe.single_observation_space.shape[0], probe.single_action_space.shape[0]
        self.low, self.high = probe.single_action_space.low, probe.single_action_space.high
        probe.close()
        self.input_dim = self.obs_dim + self.act_dim + 2
        self.agent = m.Agent(self.obs_dim, self.act_dim, args.width, args.layers, args.heads, args.head_dim).cuda()
        self.agent.load_state_dict(checkpoint["agent"])
        self.agent.requires_grad_(False)
        copies = -(-streams // args.num_envs)
        self.mean = np.tile(checkpoint["obs_mean"], (copies, 1))[:streams]
        self.scale = np.sqrt(np.tile(checkpoint["obs_variance"], (copies, 1))[:streams] + checkpoint["obs_epsilon"])
        self.live = [t for layer in self.agent.initial_state(streams, "cuda") for t in layer]
        self.graph = m.make_step_graph(self.agent, self.live, self.episodes * self.horizon, self.input_dim, compiled)

    def normalize(self, obs):
        return np.clip((obs - self.mean) / self.scale, -10, 10).astype(np.float32)

    @torch.no_grad()
    def run(self, arm, donors=None):
        """(M, streams) returns, plus S at the start of episodes 2..M and the belief losses for ``own``."""
        n, m = self.streams, self.trainer
        envs = make_mujoco_vector_env(self.args.env_id, n, num_threads=self.env_threads)
        noise = np.random.default_rng(self.seed)
        x = np.zeros((n, self.input_dim), np.float32)
        m.encode_input(x, self.normalize(envs.reset(seed=self.seed)[0]), np.full((n, self.act_dim), 0.5), np.zeros(n), np.ones(n))
        for tensor in self.live:
            tensor.zero_()
        self.graph.reset()
        steps = self.episodes * self.horizon
        natives = np.empty((steps, n, self.act_dim), np.float32)
        rewards = np.empty((steps, n), np.float32)
        reached = np.empty((steps, n, self.obs_dim), np.float32)
        starts = []
        for step in range(steps):
            alpha, beta = beta_concentrations_host(self.graph.step(x))
            native = np.clip(betaincinv(alpha, beta, noise.random((n, self.act_dim))), 1e-6, 1 - 1e-6).astype(np.float32)
            obs, reward, terminated, truncated, infos = envs.step(self.low + (self.high - self.low) * native)
            done = np.logical_or(terminated, truncated)
            boundary = (step + 1) % self.horizon == 0
            if done.any() != boundary or done.all() != boundary:
                raise RuntimeError("paired arms need fixed-length episodes")
            natives[step], rewards[step] = native, reward
            final = np.stack(infos["final_observation"]) if boundary else obs
            reached[step] = self.normalize(final)
            m.encode_input(x, self.normalize(obs), native, reward, done)
            if boundary and step + 1 < steps:
                index = len(starts)
                starts.append([t.clone() for t in self.live])
                if arm == "blank":
                    x[:, self.obs_dim : -1] = 0.0
                    for tensor in self.live:
                        tensor.zero_()
                elif arm == "other":
                    for tensor, source in zip(self.live, donors[index]):
                        tensor.copy_(source.roll(1, 0))
        envs.close()
        returns = rewards.astype(np.float64).reshape(self.episodes, self.horizon, n).sum(1)
        if arm != "own":
            return returns, starts, None
        r, a, o = (torch.as_tensor(v, device="cuda") for v in (rewards, natives, reached))
        target, mask = m.outcome_targets(o, r, self.episodes)
        target[..., -3:] = (target[..., -3:] - self.agent.outcome_mean) / self.agent.outcome_scale
        losses = m.belief_by_context(self.agent, self.graph.observations, a, target, mask, starts, self.episodes)
        return returns, starts, {c: {k: v.cpu().numpy() for k, v in m.belief_groups(l).items()} for c, l in losses.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-name", default="session_belief_v1", help="evaluate the newest run with this name")
    parser.add_argument("--version", default="v1", help="trainer version that defines the agent")
    parser.add_argument("--checkpoint", default="final", choices=("final", "middle"))
    parser.add_argument("--streams", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20_001)
    parser.add_argument("--env-threads", type=int, default=4)
    options = parser.parse_args()
    configure_runtime()
    paths = sorted(Path("runs").glob(f"*__{options.exp_name}__*/{options.checkpoint}.pt"), key=lambda p: p.stat().st_mtime)
    if not paths:
        raise SystemExit(f"no {options.checkpoint}.pt for {options.exp_name}")
    path = paths[-1]
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    m = importlib.import_module(f"cleanrl.ppo_continuous_action_session_belief_{options.version}")
    evaluator = Evaluator(m, checkpoint, options.streams, options.seed, options.env_threads)
    returns = {}
    returns["own"], donors, belief = evaluator.run("own")
    returns["blank"] = evaluator.run("blank")[0]
    returns["other"] = evaluator.run("other", donors)[0]
    own, blank, other = (returns[a] for a in m.CONTEXTS)
    contrasts = {
        "own: episode M - episode 1": own[-1] - own[0],
        "blank: episode M - episode 1": blank[-1] - blank[0],
        "own - blank, episodes 2..M": (own - blank)[1:].mean(0),
        "own - other, episodes 2..M": (own - other)[1:].mean(0),
        "other - blank, episodes 2..M": (other - blank)[1:].mean(0),
        "episode 1 identical across arms": np.maximum(abs(own - blank)[0], abs(own - other)[0]),
    }
    gains = {f"{kind}: {c} - own": belief[c][kind] - belief["own"][kind] for kind in belief["own"] for c in ("blank", "other")}
    result = {
        "checkpoint": str(path), "global_step": checkpoint["global_step"],
        "by_episode": {a: [interval(e) for e in r] for a, r in returns.items()},
        "contrasts": {k: interval(v) for k, v in contrasts.items()},
        "belief_nats_per_step_gain_from_own_context": {k: interval(v) for k, v in gains.items()},
        "belief_own": {k: float(v.mean()) for k, v in belief["own"].items()},
        "returns": {a: r.tolist() for a, r in returns.items()},
    }
    output = path.with_name(f"session_eval_{options.checkpoint}.json")
    output.write_text(json.dumps(result, indent=1))
    print(f"{path} at step {checkpoint['global_step']}, {options.streams} streams\n\nreturn by episode")
    for arm, rows in result["by_episode"].items():
        print(f"{arm:8s}" + "".join(f"{v['mean']:9.0f}" for v in rows))
    for title in ("contrasts", "belief_nats_per_step_gain_from_own_context"):
        print(f"\n{title} (95% interval over streams)")
        for name, v in result[title].items():
            print(f"{name:34s}{v['mean']:10.4g}  [{v['low']:.4g}, {v['high']:.4g}]")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
