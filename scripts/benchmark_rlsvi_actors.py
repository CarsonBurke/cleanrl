"""Time RLSVI actor training on a synthetic full HalfCheetah window via mlq."""
from statistics import median
from time import perf_counter

import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_fast_v1 as fast
from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_v3 as v3
from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.runtime import configure_runtime


def exploit_loss(agent, obs):
    q = agent.q_values(obs, agent.exploit(obs), target=True).mean()
    return -q, q


def prepare(module, compiled, exploit_only):
    torch.manual_seed(1)
    args = module.Args()
    device = torch.device("cuda")
    agent = module.Agent(17, 6, args).to(device)
    rows = args.window * args.num_envs * args.num_steps
    samples = args.num_envs - 1
    size = (args.actor_batch_size,)
    obs = torch.randn(rows, 17, device=device)
    cell = agent.features.cell(obs)
    filled = torch.tensor(float(rows), device=device)
    codes = torch.randn(samples, args.code_dim, device=device)
    weights = torch.randn(samples, agent.features.cells, agent.features.block, device=device)
    metrics = torch.zeros(2 if exploit_only else 4, device=device)
    optimizers = [torch.optim.Adam(agent.exploit.parameters(), lr=args.actor_lr, fused=True)]
    if not exploit_only:
        optimizers.append(torch.optim.Adam(agent.thompson.parameters(), lr=args.thompson_lr, fused=True))
    params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    loss_fn = exploit_loss if exploit_only else module.actor_loss
    if compiled:
        loss_fn = torch.compile(loss_fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    def step():
        index = (torch.rand(size, device=device) * filled).long()
        for opt in optimizers:
            opt.zero_grad(set_to_none=False)
        if exploit_only:
            loss, *stats = loss_fn(agent, obs[index])
        else:
            other = (torch.rand(size, device=device) * filled).long()
            sample = torch.randint(samples, size, device=device)
            loss, *stats = loss_fn(agent, obs[index], obs[other], cell[other], sample, codes, weights)
        loss.backward(inputs=params)
        for opt in optimizers:
            opt.step()
        with torch.no_grad():
            metrics.add_(torch.stack([*stats, loss]))

    graph, = capture_steps([step], optimizers=optimizers, state_tensors=[metrics])
    # Keep the closure alive for the graph's optimizer states and input buffers.
    return graph, metrics, step


def main():
    configure_runtime()
    print(torch.cuda.get_device_name(), torch.__version__)
    runs, rng = {}, {}
    for label, module in (("exploit", v3), ("v3", v3), ("merged", fast)):
        for compiled in (False, True):
            key = label + ("-compiled" if compiled else "-eager")
            runs[key] = prepare(module, compiled, label == "exploit")
            rng[key] = torch.cuda.get_rng_state()
    count = v3.Args().actor_updates
    window = ReplayWindow()
    order = list(runs)
    timings = {key: [] for key in order}
    # Rotate through every position once after an untimed warmup round.
    for block in range(len(order) + 1):
        for key in order:
            graph, metrics, _ = runs[key]
            torch.cuda.set_rng_state(rng[key])
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(count):
                window.replay(graph)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if block:
                timings[key].append(elapsed)
            rng[key] = torch.cuda.get_rng_state()
            assert torch.isfinite(metrics).all(), key
        order = order[1:] + order[:1]
    for key, times in timings.items():
        total = median(times)
        print(f"{key:18s} {1000 * total / count:.3f} ms/step  {total:.3f} s/{count} updates")
    for mode in ("eager", "compiled"):
        overhead = [a - b for a, b in zip(timings[f"v3-{mode}"], timings[f"exploit-{mode}"])]
        print(f"{mode} marginal Thompson cost {median(overhead):.3f} s/{count} updates")


if __name__ == "__main__":
    main()
