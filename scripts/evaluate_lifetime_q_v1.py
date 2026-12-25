"""Does the memory S of a trained lifetime_q_v1 agent hold useful information across resets?

Weights and normalizers are frozen. Every arm sees the same reset states and the same
action noise (inverse-CDF Beta sampling from shared uniforms); arms differ only in what
happens to S at an episode boundary:

  carry        start from the stream's trained S and never touch it
  restore_own  put the stream's own trained S back at every reset (control for swap)
  swap         put another stream's trained S in at every reset
  clear_every  S = 0 at every reset
  clear_once   S = 0 at the start, then carried

clear_once and clear_every are identical in episode 1, so their later difference is what
S gained by accumulating over episodes. Streams are the independent unit in all intervals.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import betaincinv
from scipy.stats import t as student_t

from cleanrl import ppo_continuous_action_lifetime_q_v1 as m
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host
from cleanrl.shared.staggered_envs import episode_horizon

ARMS = ("carry", "restore_own", "swap", "clear_every", "clear_once")
CONTRASTS = (("carry", "clear_every"), ("carry", "clear_once"), ("clear_once", "clear_every"), ("restore_own", "swap"))


def boundary_state(arm, episode, trained):
    """Flat state to install before ``episode``, or None to leave S alone."""
    if arm == "carry":
        return trained if episode == 0 else None
    if arm == "restore_own":
        return trained
    if arm == "swap":
        streams = trained[0].shape[0]
        return [t.roll(1 + episode % (streams - 1), 0) for t in trained]
    if arm == "clear_every" or episode == 0:
        return [torch.zeros_like(t) for t in trained]
    return None


def beta_kl(p_logits, q_logits):
    p, q = (torch.distributions.Beta(*(1 + torch.nn.functional.softplus(z)).chunk(2, -1)) for z in (p_logits, q_logits))
    return torch.distributions.kl_divergence(p, q).sum(-1)


def interval(per_stream):
    """Mean and 95% t interval over streams."""
    x = np.asarray(per_stream, dtype=np.float64)
    half = student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": float(x.mean()), "low": float(x.mean() - half), "high": float(x.mean() + half)}


class Evaluator:
    def __init__(self, checkpoint, episodes, seed, env_threads=2, compiled=True):
        self.args = args = m.Args(**checkpoint["args"])
        self.horizon, self.episodes, self.seed, self.env_threads = episode_horizon(args.env_id), episodes, seed, env_threads
        probe = make_mujoco_vector_env(args.env_id, 1, num_threads=1)
        self.obs_dim, self.act_dim = probe.single_observation_space.shape[0], probe.single_action_space.shape[0]
        self.low, self.high = probe.single_action_space.low, probe.single_action_space.high
        probe.close()
        self.input_dim = self.obs_dim + self.act_dim + 2
        self.agent = m.Agent(self.input_dim, self.act_dim, args.width, args.layers, args.heads, args.head_dim).cuda()
        self.agent.load_state_dict(checkpoint["agent"])
        self.agent.requires_grad_(False)
        self.trained = [t.cuda() for t in checkpoint["state"]]
        self.live = [t.clone() for t in self.trained]
        self.mean = checkpoint["obs_mean"]
        self.scale = np.sqrt(checkpoint["obs_variance"] + checkpoint["obs_epsilon"])
        self.graph = m.make_step_graph(self.agent, self.live, self.horizon, self.input_dim, compiled)

    def normalize(self, obs):
        return np.clip((obs - self.mean) / self.scale, -10, 10).astype(np.float32)

    @torch.no_grad()
    def run(self, arm, probe_every=0):
        """Returns (episodes, streams) and, if probing, S-swap and S-blank sensitivity at visited states."""
        n = self.args.num_envs
        envs = make_mujoco_vector_env(self.args.env_id, n, num_threads=self.env_threads)
        noise = np.random.default_rng(self.seed)
        obs, _ = envs.reset(seed=self.seed)
        x = m.encode_input(
            np.zeros((n, self.input_dim), np.float32), self.normalize(obs), np.full((n, self.act_dim), 0.5), np.zeros(n), np.ones(n)
        )
        returns, probes = np.zeros((self.episodes, n)), []
        for episode in range(self.episodes):
            installed = boundary_state(arm, episode, self.trained)
            if installed is not None:
                for target, source in zip(self.live, installed):
                    target.copy_(source)
            self.graph.reset()
            for step in range(self.horizon):
                if probe_every and step % probe_every == 0:
                    probes.append(self.probe(torch.as_tensor(x, device="cuda"), 1 + len(probes) % (n - 1)))
                logits = self.graph.step(x)
                native = betaincinv(*beta_concentrations_host(logits), noise.random((n, self.act_dim)))
                native = np.clip(native, 1e-6, 1 - 1e-6).astype(np.float32)
                obs, reward, terminated, truncated, _ = envs.step(self.low + (self.high - self.low) * native)
                done = np.logical_or(terminated, truncated)
                if done.any() != (step == self.horizon - 1) or done.any() != done.all():
                    raise RuntimeError("paired arms need fixed-length episodes")
                returns[episode] += reward
                m.encode_input(x, self.normalize(obs), native, reward, done)
        envs.close()
        return returns, {k: float(np.mean([p[k] for p in probes])) for k in probes[0]} if probes else {}

    def probe(self, x, shift):
        """V and policy at the same observations with S as is, from another stream, and blank."""
        scale = self.agent.value_scale
        logits, value, _ = m.peek(self.agent, x, self.live)
        out = {"value_std_across_streams": (value.std() * scale).item()}
        for name, state in (
            # Even entries are S; odd ones are the last 3 inputs, which stay the stream's own.
            ("swapped", [t.roll(shift, 0) if i % 2 == 0 else t for i, t in enumerate(self.live)]),
            ("blank", [torch.zeros_like(t) if i % 2 == 0 else t for i, t in enumerate(self.live)]),
        ):
            other_logits, other_value, _ = m.peek(self.agent, x, state)
            out[f"value_abs_change_{name}"] = ((other_value - value).abs().mean() * scale).item()
            out[f"policy_kl_{name}"] = beta_kl(logits, other_logits).mean().item()
        return out


def summarize(returns):
    """returns: {arm: (episodes, streams)}."""
    slope_weights = np.arange(len(next(iter(returns.values())))) * 1.0
    slope_weights -= slope_weights.mean()
    slope_weights /= (slope_weights**2).sum()
    later = {f"{a} - {b}": interval((returns[a] - returns[b]).mean(0)) for a, b in CONTRASTS if a in returns and b in returns}
    return {
        "by_episode": {arm: r.mean(1).tolist() for arm, r in returns.items()},
        "mean_return": {arm: interval(r.mean(0)) for arm, r in returns.items()},
        "paired_difference": later,
        "slope_per_episode": {arm: interval(slope_weights @ r) for arm, r in returns.items()},
        "accumulation_slope (clear_once - clear_every)": interval(slope_weights @ (returns["clear_once"] - returns["clear_every"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-name", default="lifetime_q_v1", help="evaluate the newest run with this name")
    parser.add_argument("--checkpoint", default="final", choices=("final", "middle"))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=10_001)
    parser.add_argument("--env-threads", type=int, default=2)
    options = parser.parse_args()
    configure_runtime()
    paths = sorted(Path("runs").glob(f"*__{options.exp_name}__*/{options.checkpoint}.pt"), key=lambda p: p.stat().st_mtime)
    if not paths:
        raise SystemExit(f"no {options.checkpoint}.pt for {options.exp_name}")
    path = paths[-1]
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    evaluator = Evaluator(checkpoint, options.episodes, options.seed, options.env_threads)
    returns, probes = {}, {}
    for arm in ARMS:
        returns[arm], sensitivity = evaluator.run(arm, probe_every=50 if arm == "carry" else 0)
        probes.update(sensitivity)
    result = {"checkpoint": str(path), "global_step": checkpoint["global_step"], **summarize(returns), "sensitivity": probes}
    result["returns"] = {arm: r.tolist() for arm, r in returns.items()}
    output = path.with_name(f"memory_eval_{options.checkpoint}.json")
    output.write_text(json.dumps(result, indent=1))
    print(f"{path} at step {checkpoint['global_step']}\n\nmean return by episode")
    for arm in ARMS:
        print(f"{arm:12s}" + "".join(f"{v:8.0f}" for v in result["by_episode"][arm]))
    for title in ("mean_return", "paired_difference", "slope_per_episode"):
        print(f"\n{title} (95% interval over streams)")
        for name, v in result[title].items():
            print(f"{name:28s}{v['mean']:9.1f}  [{v['low']:.1f}, {v['high']:.1f}]")
    v = result["accumulation_slope (clear_once - clear_every)"]
    print(f"{'clear_once - clear_every':28s}{v['mean']:9.1f}  [{v['low']:.1f}, {v['high']:.1f}]")
    print("\nsensitivity to S at visited states\n" + "\n".join(f"{k:28s}{v:10.4g}" for k, v in probes.items()))
    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
