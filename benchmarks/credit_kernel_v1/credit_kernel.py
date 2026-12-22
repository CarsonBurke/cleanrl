"""Per-neuron credit kernels of a frozen streaming actor-critic.

For each actor parameter p and lag k this estimates c_p(k) = E[delta_{t+k} psi_{p,t}], where psi_t is the score of the action
at t and delta the frozen critic's TD error, over pairs inside one episode. With an exact critic c(k) = 0 for every k >= 1, so
the lag profile of c is the part of the policy gradient the critic fails to deliver at the action's own step. The lambda=1
(truncated) policy gradient is G = sum_k gamma^k c(k); a trace with decay gamma lambda delivers sum_k (gamma lambda)^k c(k).

Grouping the parameters by the neuron they feed (rows of each matrix) gives one kernel per neuron, which answers whether
neurons need different credit windows. Every projection is cross-fitted between two disjoint halves of the environments, so
noise in c cannot inflate a captured fraction or a similarity.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Beta

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_v3 as trial
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

GAMMA = 0.99
LAMBDAS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 1.0)


def frozen_norm(stats, epsilon=1e-8, clip=10.0):
    mean, inv = stats["means"][0], 1.0 / np.sqrt(stats["variances"][0] + epsilon)
    return lambda x: np.clip((x - mean) * inv, -clip, clip)


def unit_groups(actor):
    """(layer, slice into the flat vector, units, fan-in) per block; rows are the neurons a block's weights feed."""
    groups, offset = [], 0
    for name, parameter, _ in actor.blocks():
        size = parameter.numel()
        shape = (parameter.shape[0], parameter.shape[1]) if parameter.dim() == 2 else (1, size)
        groups.append((name, offset, *shape))
        offset += size
    return groups


@torch.no_grad()
def collect(path, num_envs, steps, lags, device, seed):
    state = torch.load(path, map_location="cpu", weights_only=False)
    k = float(state["args"].get("concentration_k", 1.0))
    envs = make_mujoco_vector_env("HalfCheetah-v4", num_envs, num_threads=4)
    agent = trial.Agent(envs).to(device)
    agent.actor.load_state_dict(state["actor"], strict=True)
    agent.critic.load_state_dict(state["critic"], strict=True)
    norm_obs = frozen_norm(state["obs_norm"])
    reward_scale = 1.0 / np.sqrt(state["reward_norm"]["variances"][0] + 1e-8)
    actor, critic = agent.actor, agent.critic
    names = [name for name, _, _ in actor.blocks()]
    size = sum(p.numel() for _, p, _ in actor.blocks())

    def per_sample_score(tape_row, native_row):
        tape = {name: value.unsqueeze(0) for name, value in tape_row.items()}
        q = trial.actor_cotangent(tape["y"], native_row.unsqueeze(0), 0.0, torch.zeros(()), k)
        return torch.cat([g.reshape(-1) for g in actor.vjp(tape, q)])

    score = torch.vmap(per_sample_score)
    low, span = agent.action_low, agent.action_scale
    in_half = torch.stack([(torch.arange(num_envs, device=device) >= num_envs // 2) == h for h in (0, 1)]).float()  # (2, E)
    # Circular buffers: slot s holds psi (and psi^2) written `(head - s) mod lags` steps ago. Sums are indexed by lag.
    ring = torch.zeros(lags, num_envs, size, device=device)
    ring_sq = torch.zeros_like(ring)
    born = torch.full((lags, num_envs), -(1 << 40), dtype=torch.long, device=device)  # episode-local step each slot was written at
    c = torch.zeros(2, lags, size, device=device, dtype=torch.float64)  # sum of delta_t psi_{t-k} over half h
    noise = torch.zeros(lags, size, device=device, dtype=torch.float64)  # sum of (delta_t psi_{t-k})^2, both halves
    pairs = torch.zeros(2, lags, device=device, dtype=torch.float64)
    age = torch.zeros(num_envs, dtype=torch.long, device=device)  # steps since the episode began
    delta_sq = torch.zeros((), device=device, dtype=torch.float64)
    slots = torch.arange(lags, device=device)
    torch.manual_seed(seed)
    raw, _ = envs.reset(seed=seed)
    obs = torch.as_tensor(norm_obs(raw), dtype=torch.float32, device=device)
    returns, episode_return = [], np.zeros(num_envs)
    for t in range(steps):
        head = t % lags
        tape = actor.tape(obs)
        alpha, beta = trial.beta_concentrations(tape["y"], k)
        native = Beta(alpha, beta).sample().clamp(1e-6, 1.0 - 1e-6)
        psi = score(tape, native)
        ring[head] = psi
        ring_sq[head] = psi.square()
        born[head] = age
        value = critic.tape(obs)["y"].squeeze(-1)
        raw, reward, terms, truncs, infos = envs.step((low + span * native).cpu().numpy())
        episode_return += reward
        done = np.logical_or(terms, truncs)
        transition = raw.copy()
        for i in np.flatnonzero(done):
            transition[i] = infos["final_observation"][i]
            returns.append(float(episode_return[i]))
            episode_return[i] = 0.0
        x_transition = torch.as_tensor(norm_obs(transition), dtype=torch.float32, device=device)
        bootstrap = critic.tape(x_transition)["y"].squeeze(-1)
        r = torch.as_tensor(np.clip(reward * reward_scale, -10, 10), dtype=torch.float32, device=device)
        live = torch.as_tensor(1.0 - terms, dtype=torch.float32, device=device)
        delta = r + GAMMA * live * bootstrap - value
        delta_sq += delta.double().square().sum()
        lag = (head - slots) % lags  # lag of each slot at this step
        # A slot pairs with this delta iff it was written in the current episode: born == age - lag.
        valid = (born == (age[None, :] - lag[:, None])).float()  # (lags, E)
        weight = valid * delta[None, :]
        per_half = torch.bmm(weight[:, None, :] * in_half[None, 0:1, :], ring)  # (lags, 1, P), half 0
        total = torch.bmm(weight[:, None, :], ring)
        c[0].index_add_(0, lag, per_half[:, 0].double())
        c[1].index_add_(0, lag, (total - per_half)[:, 0].double())
        noise.index_add_(0, lag, torch.bmm(weight.square()[:, None, :], ring_sq)[:, 0].double())
        pairs.index_add_(1, lag, (in_half[:, None, :] * valid[None]).sum(-1).double())
        age += 1
        age[torch.as_tensor(done, device=device)] = 0
        obs = torch.as_tensor(norm_obs(raw), dtype=torch.float32, device=device)
        if (t + 1) % 5000 == 0:
            print(f"{path.split('/')[-2]} step {t + 1}/{steps} episodes {len(returns)} mean return "
                  f"{np.mean(returns[-50:]) if returns else float('nan'):.0f}", flush=True)
    envs.close()
    return dict(c=(c / pairs[..., None]).cpu().numpy(), noise=(noise / pairs.sum(0)[:, None]).cpu().numpy(),
                pairs=pairs.cpu().numpy(), groups=unit_groups(actor), names=names, k=k, global_step=int(state["global_step"]),
                returns=returns, delta_rms=float((delta_sq / (steps * num_envs)).sqrt()))


def kernel_weights(lags, lam):
    return (GAMMA * lam) ** np.arange(lags)


def analyse(data, lags_used=None):
    c, groups = data["c"], data["groups"]
    lags = c.shape[1] if lags_used is None else lags_used
    c = c[:, :lags]
    a, b = c[0], c[1]
    g = kernel_weights(lags, 1.0)
    G_a, G_b = (g[:, None] * a).sum(0), (g[:, None] * b).sum(0)
    out = {"global_step": data["global_step"], "k": data["k"], "return_mean": float(np.mean(data["returns"])),
           "episodes": len(data["returns"]), "delta_rms": data["delta_rms"]}

    def captured(sel):
        """Cross-fitted share of the lambda=1 gradient a kernel delivers: <K_a, G_b> + <K_b, G_a> over <G_a, G_b> twice."""
        denominator = 2.0 * (G_a[sel] * G_b[sel]).sum()
        result = {}
        for lam in LAMBDAS:
            w = kernel_weights(lags, lam)[:, None]
            K_a, K_b = (w * a[:, sel]).sum(0), (w * b[:, sel]).sum(0)
            result[str(lam)] = float(((K_a * G_b[sel]).sum() + (K_b * G_a[sel]).sum()) / denominator)
        return result, float(denominator / 2.0)

    full = np.ones(c.shape[2], dtype=bool)
    out["captured_all"], out["G_power_all"] = captured(full)
    # Cross-fitted power per lag band: how much of the gradient sits at each delay, as <a, b> summed over parameters.
    bands = ((0, 1), (1, 5), (5, 20), (20, 50), (50, 100), (100, 200), (200, lags))
    out["band_power"] = {f"{lo}-{hi}": float((a[lo:hi] * b[lo:hi]).sum(1).sum()) for lo, hi in bands if lo < lags}
    out["band_gradient_share"] = {}
    for lo, hi in bands:
        if lo >= lags:
            continue
        part_a, part_b = (g[lo:hi, None] * a[lo:hi]).sum(0), (g[lo:hi, None] * b[lo:hi]).sum(0)
        out["band_gradient_share"][f"{lo}-{hi}"] = float(((part_a * G_b).sum() + (part_b * G_a).sum())
                                                          / (2.0 * (G_a * G_b).sum()))
    # Per neuron: cumulative share of its own gradient delivered by lag L, and the lag where it crosses 50% and 90%.
    units = []
    for name, offset, rows, cols in groups:
        for row in range(rows):
            sel = slice(offset + row * cols, offset + (row + 1) * cols)
            ga, gb = G_a[sel], G_b[sel]
            power = float((ga * gb).sum())
            parts_a, parts_b = g[:, None] * a[:, sel], g[:, None] * b[:, sel]
            cumulative = (np.cumsum(parts_a, 0) @ gb + np.cumsum(parts_b, 0) @ ga) / (2.0 * power) if power > 0 else None
            row_out = {"layer": name, "row": row, "power": power}
            if cumulative is not None:
                for frac in (0.5, 0.9):
                    hit = np.flatnonzero(cumulative >= frac)
                    row_out[f"lag{int(frac * 100)}"] = int(hit[0]) if hit.size else lags
                for lam in (0.8, 0.95):
                    w = kernel_weights(lags, lam)[:, None]
                    row_out[f"captured_{lam}"] = float((((w * a[:, sel]).sum(0) @ gb) + ((w * b[:, sel]).sum(0) @ ga))
                                                       / (2.0 * power))
            units.append(row_out)
    out["units"] = units
    strong = [u for u in units if u["power"] > 0]
    powers = np.array([u["power"] for u in strong])
    top = [strong[i] for i in np.argsort(-powers)[: max(1, len(strong) // 4)]]  # top quarter by cross-fitted power
    out["units_summary"] = {
        "positive_power": len(strong), "total": len(units),
        "top_quarter_lag50_pct": np.percentile([u["lag50"] for u in top], [10, 50, 90]).tolist(),
        "top_quarter_lag90_pct": np.percentile([u["lag90"] for u in top], [10, 50, 90]).tolist(),
        "top_quarter_captured_0.8_pct": np.percentile([u["captured_0.8"] for u in top], [10, 50, 90]).tolist(),
        "top_quarter_captured_0.95_pct": np.percentile([u["captured_0.95"] for u in top], [10, 50, 90]).tolist(),
        "by_layer_lag50_median": {name: float(np.median([u["lag50"] for u in top if u["layer"] == name] or [np.nan]))
                                  for name, *_ in groups},
    }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=62500)
    parser.add_argument("--lags", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    configure_runtime()
    device = torch.device("cuda")
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for path in options.checkpoints:
        data = collect(path, options.num_envs, options.steps, options.lags, device, options.seed)
        tag = Path(path).parent.name
        np.savez_compressed(out / f"{tag}.npz", c=data["c"], noise=data["noise"], pairs=data["pairs"],
                            returns=np.asarray(data["returns"]))
        summary = analyse(data)
        summary["checkpoint"] = path
        summaries.append(summary)
        printable = {key: value for key, value in summary.items() if key != "units"}
        print(json.dumps(printable, indent=1), flush=True)
        (out / "summary.json").write_text(json.dumps(summaries))


if __name__ == "__main__":
    main()
