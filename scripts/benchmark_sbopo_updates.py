"""Compare captured HalfCheetah updates in rotating order via mlq. Excludes belief refits."""
import argparse
import statistics
import time

import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_gptd_ts_fast_v1 as fast
from cleanrl.sbopo import ppo_continuous_action_sbopo_gptd_ts_v4 as v4
from cleanrl.sbopo import ppo_continuous_action_sbopo_gptd_ts_v5 as v5
from cleanrl.shared.graph_step import ReplayWindow
from cleanrl.shared.runtime import configure_runtime


def multiplier(mode):
    return {"v4-batch2": 2, "v4-batch4": 4}.get(mode, 1)


def prepare(mode):
    torch.manual_seed(1)
    version, variant = mode.split("-", 1)
    original = v4 if version == "v4" else v5
    args = fast.Args(actor_mean=version == "v4", actor_bf16=variant in ("bf16", "actor-bf16"),
                     critic_bf16=variant == "bf16", target_block=16 if variant == "blocked" else 1)
    # Equal sampled rows, fewer Adam steps. These are algorithm ablations.
    args.action_grad_only = variant == "action-grad"
    factor = multiplier(mode)
    args.critic_batch_size *= factor
    args.actor_batch_size *= factor
    args.critic_updates //= factor
    args.actor_updates //= factor
    args.target_refresh //= factor
    device = torch.device("cuda")
    agent = (original if variant in ("eager", "compiled") else fast).Agent(17, 6, args).to(device)
    belief = fast.Belief(23, args, device)
    belief.proj.normal_(std=0.2)
    belief.mu.normal_(std=0.02)
    belief.G.normal_(std=0.02)
    rows = args.num_envs * args.num_steps * args.belief_window
    data = {name: torch.randn(rows, width, device=device) for name, width in (
        ("obs", 17), ("raw_obs", 17), ("next_obs", 17), ("action", 6), ("next_action", 6))}
    data.update(reward=torch.randn(rows, device=device), discount=torch.full((rows,), args.gamma, device=device))
    filled = torch.tensor(float(rows), device=device)
    metrics = torch.zeros(7, device=device)
    critic, actor = fast.critic_loss, fast.actor_loss
    if variant in ("eager", "compiled"):
        def critic(*inputs, bf16):
            return original.critic_loss(*inputs)

        def actor(*inputs, bf16, action_grad_only):
            return original.actor_loss(*inputs[:-2], belief.mu, inputs[-1])

        if variant == "compiled":
            options = {"triton.cudagraphs": False}
            critic = torch.compile(critic, fullgraph=True, dynamic=False, options=options)
            actor = torch.compile(actor, fullgraph=True, dynamic=False, options=options)
    graphs = fast.capture_updates(args, agent, belief, data, filled, metrics, critic, actor)
    # Keep all graph inputs alive while other variants are being captured.
    return graphs, agent, belief, data, filled, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=[
        f"{version}-{variant}" for version in ("v4", "v5")
        for variant in ("compiled", "eager", "fp32", "actor-bf16", "bf16", "blocked", "action-grad")
    ] + ["v4-batch2", "v4-batch4"])
    options = parser.parse_args()
    configure_runtime()
    print(torch.cuda.get_device_name(), torch.__version__)
    modes = options.modes or [
        "v4-compiled", "v4-eager", "v4-fp32", "v4-actor-bf16", "v4-blocked", "v4-action-grad",
        "v5-compiled", "v5-eager", "v5-fp32", "v5-actor-bf16", "v4-batch2", "v4-batch4",
    ]
    runs, rng = {}, {}
    for mode in modes:
        runs[mode] = prepare(mode)
        rng[mode] = torch.cuda.get_rng_state()
    window = ReplayWindow()
    samples = {mode: [[], []] for mode in modes}
    for block in range(max(5, len(modes)) + 1):
        for mode in modes:
            graphs, agent, *_, metrics = runs[mode]
            torch.cuda.set_rng_state(rng[mode])
            factor = multiplier(mode)
            for phase, count in enumerate((256 // factor, 64 // factor)):
                torch.cuda.synchronize()
                start = time.perf_counter()
                for step in range(count):
                    if phase == 0:
                        graphs.replay_critic(window, step)
                    else:
                        window.replay(graphs.actor)
                torch.cuda.synchronize()
                if block:
                    samples[mode][phase].append((time.perf_counter() - start) * 1000 / count)
                if phase == 0:
                    agent.refresh_targets()
            rng[mode] = torch.cuda.get_rng_state()
            assert torch.isfinite(metrics).all(), mode
        modes = modes[1:] + modes[:1]
    for mode, phases in samples.items():
        critic, actor = map(statistics.median, phases)
        total = (1024 * critic + 256 * actor) / multiplier(mode)
        print(f"{mode} critic={critic:.4f}ms actor={actor:.4f}ms projected_replay={total:.1f}ms")


if __name__ == "__main__":
    main()
