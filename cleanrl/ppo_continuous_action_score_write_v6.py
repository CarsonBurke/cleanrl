# Self-write v6. Sample a sign for every row, including the rows generating
# those signs. The additive displacement is fixed given experience and signs.
# Both action and write scores therefore differentiate the starting matrix
# locally. Carry undiscounted eligibility to external verification, no BPTT.
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

D = 48


@dataclass
class Args:
    exp_name: str = "score_write_v6"
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    total_timesteps: int = 8_000_000
    num_envs: int = 16
    env_threads: int = 2
    lifetime: int = 128
    block: int = 32
    write_size: float = 0.008
    write_credit: bool = True
    audit: bool = False
    """estimate agreement between two independent half-batch score gradients"""
    learning_rate: float = 0.002
    max_grad_norm: float = 0.5
    save_model: bool = True


class Agent(nn.Module):
    def __init__(self, actions):
        super().__init__()
        self.matrix = nn.Linear(D, 2 * D + 2 * actions + 1, bias=False)
        with torch.no_grad():
            w = self.matrix.weight
            nn.init.orthogonal_(w[:D], gain=1.4)
            nn.init.orthogonal_(w[D:-D-1], gain=0.1)
            nn.init.zeros_(w[-D-1])
            nn.init.orthogonal_(w[-D:])


def mv(w, x):
    return (w @ x.unsqueeze(-1)).squeeze(-1)


def outer(x, y):
    return x.unsqueeze(-1) * y.unsqueeze(-2)


def read(w, state):
    h = mv(w[..., :D, :], state).tanh()
    return h, mv(w[..., D:-D, :], h)


def local_scores(w, x, event, log_sample, sign):
    """Partial derivatives with all observations, raw Beta draws and signs fixed."""
    h, out = read(w, x)
    logits = out[..., :-1]
    a, b = (F.softplus(logits) + 1).chunk(2, -1)
    common = torch.digamma(a + b)
    d = log_sample + torch.cat((common - torch.digamma(a), common - torch.digamma(b)), -1)
    d = d * logits.sigmoid()
    dh = mv(w[..., D:-D-1, :].mT, d) * (1 - h.square())
    action_score = torch.cat((outer(dh, x), outer(d, h), torch.zeros_like(w[..., -D-1:, :])), -2)

    # All rows enter directly and the last D enter again through the writer.
    z = mv(w[..., -D:, :], event).tanh()
    write_logits = mv(w, z)
    residual = ((sign + 1) * 0.5 - write_logits.sigmoid()) * sign.abs()
    dz = mv(w.mT, residual) * (1 - z.square())
    direct = outer(residual, z)
    write_score = torch.cat((direct[..., :-D, :], direct[..., -D:, :] + outer(dz, event)), -2)
    return action_score, write_score, h, out, write_logits


def block_scores(start, x, event, key, log_sample, sign, following, size):
    # Prefix sums reconstruct the observed matrices without differentiating a
    # single sampled transition. A zero sign masks the nonexistent final write.
    changes = size * outer(sign, key)
    after = start + changes.cumsum(0)
    before = torch.cat((start.unsqueeze(0), after[:-1]), 0)
    ga, gw, h, out, logits = local_scores(before, x, event, log_sample, sign)
    _, prewrite = read(before, following)
    _, tail = read(after[-1], following[-1])
    return ga, gw, h, out, logits, prewrite[..., -1], tail[..., -1]


def substeps(rewards, action_value, write_value, tail, final):
    # Action -> external reward -> write -> next decision. On the final
    # transition the externally measured reward settles the outstanding trace.
    if final:
        write_value = write_value.clone()
        write_value[-1] = 0
        tail = torch.zeros_like(tail)
    values = torch.stack((action_value, write_value), -1).transpose(1, 2).flatten(0, 1).contiguous()
    r = torch.stack((rewards, torch.zeros_like(rewards)), 1).flatten(0, 1)
    return r, values, tail.contiguous()


def accumulate(trace, scores, suffix, block_total):
    """Blocked form of e += score, G += TD * e. The incoming trace
    receives every TD error in this block. Local scores receive suffixes."""
    add = trace * block_total[:, None, None] + (scores * suffix[..., None, None]).sum(0)
    return trace + scores.sum(0), add


def credit(trace_a, trace_w, trace_v, ga, gw, h, adv):
    total = adv[0]
    ea, action = accumulate(trace_a, ga, adv[::2], total)
    ew, write = accumulate(trace_w, gw, adv[1::2], total)
    # Only the value row is fitted. Its sign controls its own row alone,
    # so its regression cannot affect any action or other row's write.
    ev, value = accumulate(trace_v, h.unsqueeze(-2), adv[::2], total)
    return ea, ew, ev, action, write, value


def independent_advantages(adv):
    # Removing each half's own mean cancels the full-batch peer term.
    # Within each half the result is a leave-one-out difference of residuals.
    halves = adv.unflatten(1, (2, -1))
    m = halves.size(2)
    return ((halves - halves.mean(2, keepdim=True)) * (m / (m - 1))).flatten(1)


def agreement(grad):
    left, right = grad.unflatten(0, (2, -1)).mean(1).flatten(1)
    return (left @ right), 0.5 * (left.square().sum() + right.square().sum())


class Draws:
    """Save the continuous draw before the sampler clips the physical action."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def beta(self, a, b):
        sample = self.rng.beta(a, b)
        self.log_sample = np.concatenate((np.log(sample), np.log1p(-sample)), 1)
        return sample


class Host:
    def __init__(self, agent, n, obs_dim, seed):
        self.mirror = make_host_mirror(nn.Sequential(agent.matrix), n)
        self.x = np.zeros((n, D), np.float32)
        self.x[:, obs_dim] = 1
        self.obs_dim = obs_dim
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        self.reset(agent)

    def reset(self, agent):
        self.mirror.refresh()
        self.base = agent.matrix.weight.detach().cpu().numpy().copy()
        self.offset = np.zeros((len(self.x), *self.base.shape), np.float32)
        self.w = self.base + self.offset

    @staticmethod
    def product(w, x):
        return (w @ x[..., None])[..., 0]

    def act(self, obs):
        self.x[:, :self.obs_dim] = obs
        h = np.tanh(self.mirror(self.x)[:, :D] + self.product(self.offset[:, :D], self.x))
        return self.product(self.w[:, D:-D], h)

    def write(self, action, reward, successor, size, active):
        event = self.x.copy()
        j = self.obs_dim + 1
        event[:, j:j+action.shape[1]] = action
        j += action.shape[1]
        event[:, j] = reward
        event[:, j+1:j+1+self.obs_dim] = successor
        # The address must have no explicit W dependence at fixed experience.
        key = event / np.linalg.norm(event, axis=1, keepdims=True)
        z = np.tanh(self.product(self.w[:, -D:], event))
        logits = self.product(self.w, z)
        if active:
            p = 1 / (1 + np.exp(-logits))
            sign = np.where(self.rng.random(p.shape) < p, np.float32(1), np.float32(-1))
            self.offset += size * sign[:, :, None] * key[:, None, :]
            np.add(self.base, self.offset, out=self.w)
        else:
            sign = np.zeros_like(logits)
        return event, key, sign, logits


@torch.no_grad()
def train(args, env, writer, root, resources):
    n, t, b = args.num_envs, args.lifetime, args.block
    horizon = episode_horizon(args.env_id)
    iterations = (args.total_timesteps - n * horizon) // (n * t)
    obs_shape, space = env.single_observation_space.shape, env.single_action_space
    a, o = space.shape[0], obs_shape[0]
    if args.audit and (n < 4 or n % 2):
        raise ValueError("split audit requires two equal halves of at least two lanes")
    if n < 2 or t < 2 or b < 1 or t % b or iterations < 1 or 2*o+a+2 > D or args.write_size < 0:
        raise ValueError("need independent peers, complete blocks and sufficient transition width")
    agent = Agent(a).cuda()
    w = agent.matrix.weight
    host = Host(agent, n, o, args.seed)
    sample = make_beta_sampler(n, a, space.low, space.high)
    draws = Draws(args.seed)
    obs_norm = VectorObsNorm(n, obs_shape)
    rew_norm = VectorRewardNorm(n, 0.99)  # transition input only
    warm = run_phase_warmup(
        env, obs_norm=obs_norm, rew_norm=rew_norm, horizon=horizon,
        phase_offsets=compute_phase_offsets(n, horizon, args.seed), seed=args.seed,
        act_fn=lambda x: sample(np.ascontiguousarray(host.act(x)[:, :-1]), draws)[1],
    )
    obs, total, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
    env_step = make_rollout_step(env)
    transfer = RolloutTransfer(b, n, (D,), "cuda", fields={
        "state": (D,), "event": (D,), "key": (D,), "log_sample": (2*a,), "sign": (len(w),),
        "following": (D,), "output": (2*a+1,), "logits": (len(w),),
    })
    resources.callback(transfer.close)
    score = graph_compile(block_scores)
    reduce_credit = graph_compile(credit)
    gae = get_gae_fn(compiled=True, mode="default")
    optimizer = torch.optim.RMSprop([w], lr=args.learning_rate, alpha=0.95, momentum=0)
    start_buffer = torch.empty((n, *w.shape), pin_memory=True)
    starts = start_buffer.numpy()
    timer = PhaseTimer()
    start = time.perf_counter()
    for it in range(iterations):
        host.reset(agent)
        ea = torch.zeros_like(start_buffer, device="cuda")
        ew = torch.zeros_like(ea)
        ev = torch.zeros_like(ea[:, :1])
        action_grad, write_grad, fit = torch.zeros_like(ea), torch.zeros_like(ew), torch.zeros_like(ev)
        if args.audit:
            audit_a, audit_w = torch.zeros_like(ea), torch.zeros_like(ew)
        max_error = w.new_zeros(())
        performance = w.new_zeros(n)
        for i in range(t):
            j = i % b
            if j == 0:
                starts[:] = host.w
            with timer.span("rollout", use_cuda=False):
                output = host.act(obs)
                _, action = sample(np.ascontiguousarray(output[:, :-1]), draws)
            with timer.span("env", use_cuda=False):
                raw, reward, terms, truncs, infos = env_step(action)
            with timer.span("write", use_cuda=False):
                normalized = rew_norm.normalize(reward, terms)
                obs, final_obs = obs_norm.normalize_step(raw, terms, truncs, infos)
                event, key, sign, logits = host.write(action, normalized, final_obs, args.write_size,
                                                       i + 1 < t and args.write_size > 0)
                following = host.x.copy()
                following[:, :o] = obs
                transfer.push(j, reward, terms, truncs, state=host.x, event=event, key=key, sign=sign,
                              log_sample=draws.log_sample, following=following, output=output, logits=logits)
            total += n
            for lane, info in enumerate(infos.get("final_info", ())):
                if info and "episode" in info:
                    if suppress[lane]:
                        suppress[lane] = False
                        continue
                    writer.add_scalar("charts/episodic_return", float(info["episode"]["r"]), total)
                    writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), total)
            if j + 1 != b:
                continue
            with timer.span("credit"):
                data = transfer.upload()
                f = data.fields
                ga, gw, h, out, logits, pre, tail = score(start_buffer.cuda(), f["state"], f["event"], f["key"],
                                                          f["log_sample"], f["sign"], f["following"], args.write_size)
                max_error = torch.maximum(max_error, torch.maximum((out-f["output"]).abs().amax(),
                                                                     (logits-f["logits"]).abs().amax()))
                performance += data.rewards.sum(0)
                # Independent other lanes give an action-independent control variate.
                peer = (data.rewards.sum(1, keepdim=True) - data.rewards) / (n-1)
                r, v, tail = substeps((data.rewards-peer)/t, out[..., -1], pre, tail, i+1 == t)
                zero = torch.zeros_like(r)
                adv, _ = gae(r, v, zero, zero, zero, tail, 1.0, 1.0)
                if args.audit:
                    _, _, _, sa, sw, _ = reduce_credit(ea, ew, ev, ga, gw, h, independent_advantages(adv))
                    audit_a += sa
                    audit_w += sw
                ea, ew, ev, da, dw, dv = reduce_credit(ea, ew, ev, ga, gw, h, adv)
                action_grad += da
                write_grad += dw
                fit += dv
        with timer.span("update"):
            offset_rms = torch.as_tensor(host.offset, device=w.device).square().mean().sqrt()
            policy = action_grad.mean(0)
            writes = write_grad.mean(0)
            raw_gradient = policy + writes if args.write_credit else policy
            w.grad = -raw_gradient.clone()
            w.grad[-D-1] = -fit.mean((0, 1)) / t
            norm = nn.utils.clip_grad_norm_([w], args.max_grad_norm)
            optimizer.param_groups[0]["lr"] = args.learning_rate * (1 - it/iterations)
            optimizer.step()
        diagnostic = {}
        if args.audit:
            for label, matrix in (("action", audit_a), ("write", audit_w), ("write_actor", audit_w[:, :D])):
                dot, energy = agreement(matrix)
                diagnostic[f"audit/{label}_dot"] = dot
                diagnostic[f"audit/{label}_energy"] = energy
        logged = gather_metrics({
            **diagnostic,
            "verification/mean_reward": performance.mean()/t, "verification/replay_error": max_error,
            "verification/action_grad": policy.norm(), "verification/write_grad": writes.norm(),
            "verification/trace_norm": ew.norm(), "verification/raw_grad": raw_gradient.norm(),
            "verification/preclip": norm, "verification/offset_rms": offset_rms,
        })
        if not all(np.isfinite(x) for x in logged.values()) or logged["verification/replay_error"] > 0.001:
            raise FloatingPointError(logged)
        for name, value in logged.items():
            writer.add_scalar(name, value, total)
        for name, times in timer.summary().items():
            writer.add_scalar(f"timing/{name}_s", times["total_s"], total)
        timer.reset()
        sps = int(total/(time.perf_counter()-start))
        writer.add_scalar("charts/SPS", sps, total)
        if it % 20 == 0:
            print(f"step={total} sps={sps} mean_reward={logged['verification/mean_reward']:.3f}")
    if args.save_model:
        torch.save({"model": agent.state_dict(), "args": vars(args), "global_step": total,
                    "obs_norm": {k: torch.from_numpy(getattr(obs_norm, k)) for k in ("means", "variances", "counts")}},
                   root / f"{args.exp_name}.cleanrl_model")


def main():
    args = tyro.cli(Args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    root = Path("runs") / name
    with ExitStack() as resources:
        writer = resources.enter_context(SummaryWriter(str(root)))
        writer.add_text("hyperparameters", str(vars(args)))
        env = make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=args.env_threads, run_name=name)
        resources.callback(env.close)
        train(args, env, writer, root, resources)


if __name__ == "__main__":
    main()
