"""Open-loop numeric parity of StreamActorCritic across CPU/CUDA, eager/compiled and FP32/FP64.

One recorded sequence (observations, rewards, boundaries, noise) drives every arm from copied initial
parameters, so environment feedback cannot change any input. Arms run in lockstep and every step compares
all state: first step past each tolerance, largest single-step jump, branch flips, gap growth rate.
"""
import argparse
import copy

import numpy as np
import torch

from cleanrl.ppo_continuous_action_rtu_stream_ac_v1 import Args, StreamActorCritic
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

EPS = {torch.float32: np.finfo(np.float32).eps, torch.float64: np.finfo(np.float64).eps}
TOLERANCE_ULPS = (8, 64, 1024)  # One op is a few eps; one forward/backward chain is tens.
SEGMENT = (1e3, 1e-3)  # Growth is fit where the gap is past the rounding floor and before saturation.


def record(args, steps):
    """Run the trainer's host loop with a CPU eager FP32 model and return the inputs it staged."""
    envs = make_mujoco_vector_env(args.env_id, 1, num_threads=1)
    obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
    low, high = envs.single_action_space.low, envs.single_action_space.high
    obs_norm, reward_norm = VectorObsNorm(1, (obs_dim,)), VectorRewardNorm(1, args.gamma)
    model = StreamActorCritic(obs_dim, act_dim, args)
    initial = copy.deepcopy(model.state_dict())
    rng = np.random.Generator(np.random.PCG64(args.seed))
    noise = np.empty(act_dim, dtype=np.float32)
    array = model.inputs.data.numpy()
    raw, _ = envs.reset(seed=args.seed)
    first = obs_norm.normalize(raw)
    rng.standard_normal(out=noise, dtype=np.float32)
    model.stage(array, first[0], first[0], noise, 0.0, 0.0, 0.0)
    rows, actions = [array.copy()], [model.action.data.numpy().copy()]
    model.act()
    actions[0] = model.action.data.numpy().copy()
    for _ in range(steps):
        clipped = np.clip(model.action.data.numpy(), low, high)[None]
        raw, rewards, terms, truncs, infos = envs.step(clipped)
        done = bool(terms[0] or truncs[0])
        next_obs, transition = obs_norm.normalize_step(raw, terms, truncs, infos)
        reward = reward_norm.normalize(rewards, terms)[0]
        rng.standard_normal(out=noise, dtype=np.float32)
        model.stage(array, transition[0], next_obs[0], noise, reward, float(terms[0]), float(done))
        rows.append(array.copy())
        model.step()
        actions.append(model.action.data.numpy().copy())
    envs.close()
    return np.stack(rows), np.stack(actions), initial, obs_dim, act_dim


class Arm:
    def __init__(self, name, initial, obs_dim, act_dim, args, device, compiled, dtype):
        self.name, self.device, self.compiled, self.dtype = name, device, compiled, dtype
        self.model = StreamActorCritic(obs_dim, act_dim, args, dtype=dtype)
        self.model.load_state_dict(initial)  # Values copied, then converted; never re-initialized.
        self.model.to(device)
        self.array, self.pinned = self.model.stage_array()
        self.step_fn = None

    def feed(self, row):
        self.array[:] = row
        if self.pinned is not None:
            self.model.inputs.data.copy_(self.pinned, non_blocking=True)

    def first(self, row):
        self.feed(row)
        self.model.act()
        if self.compiled:
            mode = "reduce-overhead" if self.device == "cuda" else None
            self.step_fn = torch.compile(self.model.step, mode=mode)
        else:
            self.step_fn = self.model.step

    def snapshot(self):
        m = self.model
        out = {"action": m.action, "value": m.value, "delta": m.delta}
        for label, net in (("pi", m.actor), ("v", m.critic)):
            out.update({f"theta_{label}": net.theta, f"z_{label}": net.z, f"g_{label}": net.g,
                        f"h_{label}": torch.cat((net.h_re, net.h_im)),
                        f"q_{label}": torch.cat((net.q_re, net.q_im)),
                        f"n_{label}": torch.cat((net.n_re, net.n_im)),
                        f"o_{label}": torch.cat((net.o_re, net.o_im))})
        result = {key: value.data.cpu().numpy().astype(np.float64) for key, value in out.items()}
        stats = m.stats.data.cpu().numpy().astype(np.float64)
        m.stats.data.zero_()
        for index, name in enumerate(m.STATS[:9]):
            result[name] = stats[index:index + 1]
        return result


def relative_gap(left, right):
    return float(np.abs(left - right).max() / max(np.abs(right).max(), 1e-300))


def growth(series, eps):
    """Decades per 1000 steps, and steps per decade, over the segment past rounding and before saturation."""
    low, high = SEGMENT[0] * eps, SEGMENT[1]
    index = np.flatnonzero((series > low) & (series < high))
    if index.size < 5:
        return None
    slope = np.polyfit(index, np.log10(series[index]), 1)[0]
    return slope, int(index[0]), int(index[-1])


def summarize(label, gaps, flips, eps):
    names = list(gaps)
    matrix = {name: np.array(gaps[name]) for name in names}
    print(f"\n== {label}: eps={eps:.3g}")
    print("  step 0 largest:", ", ".join(f"{name}={matrix[name][0] / eps:.1f}eps" for name in
                                         sorted(names, key=lambda n: -matrix[n][0])[:4]))
    print("  step 1 largest:", ", ".join(f"{name}={matrix[name][1] / eps:.1f}eps" for name in
                                         sorted(names, key=lambda n: -matrix[n][1])[:4]))
    if max(series.max() for series in matrix.values()) == 0.0:
        print("  BITWISE IDENTICAL for the whole sequence")
        return
    for ulps in TOLERANCE_ULPS:
        tolerance = ulps * eps
        firsts = {name: int(np.argmax(matrix[name] > tolerance)) for name in names if (matrix[name] > tolerance).any()}
        if firsts:
            name = min(firsts, key=firsts.get)
            print(f"  first > {ulps} eps: step {firsts[name]} {name} (gap {matrix[name][firsts[name]] / eps:.1f}eps); "
                  f"theta_pi at {firsts.get('theta_pi')}, theta_v at {firsts.get('theta_v')}, action at {firsts.get('action')}")
        else:
            print(f"  first > {ulps} eps: never")
    for name in ("theta_pi", "theta_v", "action"):
        fit = growth(matrix[name], eps)
        checkpoints = {step: matrix[name][step] for step in (1, 10, 100, 500, 1000, 2000, len(matrix[name]) - 1)
                       if step < len(matrix[name])}
        text = " ".join(f"@{step}={value:.2e}" for step, value in checkpoints.items())
        rate = "no segment" if fit is None else (f"{1000 * fit[0]:.1f} decades/1000 steps, "
                                                 f"doubling {np.log10(2) / fit[0]:.1f} steps, steps {fit[1]}-{fit[2]}"
                                                 if fit[0] > 0 else f"non-growing, steps {fit[1]}-{fit[2]}")
        print(f"  {name}: {text}; {rate}")
    # A jump past the floor is a discontinuity candidate: compare it to the steady per-step growth.
    theta = matrix["theta_v"]
    live = np.flatnonzero(theta[:-1] > 8 * eps)
    if live.size:
        ratios = theta[live + 1] / theta[live]
        worst = int(np.argmax(ratios))
        print(f"  largest theta_v one-step jump x{ratios[worst]:.1f} at step {live[worst] + 1}; "
              f"median per-step x{np.median(ratios):.3f}")
    print(f"  first flips: {flips}")


def probe_platform():
    print("== shared configuration")
    print(f"  default dtype {torch.get_default_dtype()}; matmul precision {torch.get_float32_matmul_precision()}; "
          f"allow_tf32 {torch.backends.cuda.matmul.allow_tf32}; cudnn deterministic {torch.backends.cudnn.deterministic}; "
          f"use_deterministic_algorithms {torch.are_deterministic_algorithms_enabled()}; "
          f"threads {torch.get_num_threads()}")
    print(f"  CPU flush_denormal state: {torch.set_flush_denormal(False)} (support) ")
    tiny = 1e-40
    for device in ("cpu", "cuda"):
        value = torch.tensor([tiny], dtype=torch.float32, device=device)
        half = (value * 0.5).cpu().item()
        total = (value + value).cpu().item()
        print(f"  {device} eager FP32 denormal: tiny*0.5={half:.3e}, tiny+tiny={total:.3e}")
    # Fused multiply-add is visible as a nonzero residual: (1+e)(1-e)-1 with e=2^-13 rounds to 0 unfused.
    e = 2.0 ** -13

    def contraction(a, b, c):
        return a * b + c

    for device in ("cpu", "cuda"):
        a = torch.full((8,), 1.0 + e, dtype=torch.float32, device=device)
        b = torch.full((8,), 1.0 - e, dtype=torch.float32, device=device)
        c = torch.full((8,), -1.0, dtype=torch.float32, device=device)
        eager = contraction(a, b, c)[0].item()
        compiled = torch.compile(contraction)(a, b, c)[0].item()
        print(f"  {device} a*b+c residual (0 unfused, {-e * e:.3e} fused): eager {eager:.3e}, compiled {compiled:.3e}")
    generator = torch.Generator().manual_seed(0)
    x = (torch.rand(200000, generator=generator, dtype=torch.float64) * 8.0 - 4.0).to(torch.float32)
    ulp = np.spacing(np.abs(x.numpy()) + 1.0)
    operations = {"exp": torch.exp, "tanh": torch.tanh, "cos": torch.cos, "sin": torch.sin,
                  "sqrt": lambda v: torch.sqrt(v.abs())}
    parts = []
    for name, operation in operations.items():
        left, right = operation(x), operation(x.to("cuda")).cpu()
        ulps = (left - right).abs() / torch.from_numpy(np.spacing(np.abs(left.numpy()))).clamp(min=1e-45)
        parts.append(f"{name} differs {100 * (left != right).float().mean():.1f}% max {ulps.max():.1f}ulp")
    print("  FP32 op CPU vs CUDA:", "; ".join(parts))
    a = torch.randn(64, 34, generator=generator)
    v = torch.randn(34, generator=generator)
    left, right = a @ v, (a.to("cuda") @ v.to("cuda")).cpu()
    print(f"  FP32 gemv(64x34) relative gap {relative_gap(left.numpy(), right.numpy()) / EPS[torch.float32]:.2f} eps")
    del ulp


def check_shared_inputs(args):
    """Everything both 100k trainers derive from the seed, computed twice the way each trainer does."""
    left = StreamActorCritic(17, 6, args).to("cpu")
    right = StreamActorCritic(17, 6, args).to("cuda")
    same_init = all(torch.equal(a.data.cpu(), b.data.cpu()) for a, b in zip(left.parameters(), right.parameters()))
    print(f"  initial parameters bitwise equal after each trainer's construction and move: {same_init}")
    noises = [np.random.Generator(np.random.PCG64(args.seed)).standard_normal((500, 6), dtype=np.float32) for _ in range(2)]
    print(f"  host noise stream (PCG64, not device-seeded) bitwise equal: {np.array_equal(*noises)}")
    trajectories = []
    for _ in range(2):
        envs = make_mujoco_vector_env(args.env_id, 1, num_threads=1)
        raw, _ = envs.reset(seed=args.seed)
        rows = [raw.copy()]
        for noise in noises[0]:
            raw, reward, _, _, _ = envs.step(np.clip(noise, -1, 1)[None])
            rows.append(raw.copy())
        envs.close()
        trajectories.append(np.stack(rows))
    print(f"  env reset(seed) and 500 same-action steps bitwise equal: {np.array_equal(*trajectories)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    options = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)  # The trainer's setting.
    args = Args(seed=1)
    probe_platform()
    check_shared_inputs(args)

    rows, recorded_actions, initial, obs_dim, act_dim = record(args, options.steps)
    print(f"\nrecorded {options.steps} steps; boundaries at {np.flatnonzero(rows[:, -1])[:7].tolist()}")
    plan = [("cpu", False), ("cuda", False), ("cpu", True), ("cuda", True)]
    arms = {}
    for dtype, tag in ((torch.float32, "fp32"), (torch.float64, "fp64")):
        for device, compiled in plan:
            name = f"{device}_{'compiled' if compiled else 'eager'}_{tag}"
            arms[name] = Arm(name, initial, obs_dim, act_dim, args, device, compiled, dtype)
    arms["cuda_compiled_fp32_rep"] = Arm("rep", initial, obs_dim, act_dim, args, "cuda", True, torch.float32)
    arms["cuda_eager_fp32_rep"] = Arm("rep", initial, obs_dim, act_dim, args, "cuda", False, torch.float32)
    pairs = [(f"{a}_{tag}", f"{b}_{tag}", EPS[dtype]) for dtype, tag in ((torch.float32, "fp32"), (torch.float64, "fp64"))
             for a, b in (("cpu_eager", "cuda_eager"), ("cpu_compiled", "cuda_compiled"),
                          ("cpu_eager", "cpu_compiled"), ("cuda_eager", "cuda_compiled"))]
    pairs += [("cuda_compiled_fp32", "cuda_compiled_fp32_rep", EPS[torch.float32]),
              ("cuda_eager_fp32", "cuda_eager_fp32_rep", EPS[torch.float32])]
    gaps = {pair[:2]: {} for pair in pairs}
    flips = {pair[:2]: {} for pair in pairs}

    def compare(step, snapshots):
        for left, right, _ in pairs:
            a, b = snapshots[left], snapshots[right]
            for key in a:
                gaps[(left, right)].setdefault(key, []).append(relative_gap(a[key], b[key]))
            record_flips = flips[(left, right)]
            if step > 0:
                if np.sign(a["delta"]).item() != np.sign(b["delta"]).item():
                    record_flips.setdefault("sign_delta", step)
                for branch in ("over_pi", "over_v"):
                    if a[branch].item() != b[branch].item():
                        record_flips.setdefault(branch, step)

    for arm in arms.values():
        arm.first(rows[0])
    compare(0, {name: arm.snapshot() for name, arm in arms.items()})
    reproduced = True
    for step in range(1, options.steps + 1):
        for arm in arms.values():
            arm.feed(rows[step])
            arm.step_fn()
        snapshots = {name: arm.snapshot() for name, arm in arms.items()}
        reproduced &= np.array_equal(snapshots["cpu_eager_fp32"]["action"].astype(np.float32), recorded_actions[step])
        compare(step, snapshots)
    print(f"CPU eager FP32 replay reproduces the recording's actions bitwise: {reproduced}")
    for left, right, eps in pairs:
        summarize(f"{left} vs {right}", gaps[(left, right)], flips[(left, right)], eps)


if __name__ == "__main__":
    main()
