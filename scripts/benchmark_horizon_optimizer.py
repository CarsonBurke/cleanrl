"""Separate gradient attenuation, optimizer scaling and sampling noise at H=256.

Use mlq. Fixed ascent uses a unit step as in benchmark_belief_horizon.
Adam uses 0.03 per logit with its default moments and 1e-8 epsilon. Both
receive the same number of updates, including zero-gradient propagation
steps. This compares update counts. It does not equalize samples or FLOPs.
"""
import math

import torch

from cleanrl.shared.runtime import configure_runtime
from scripts.benchmark_belief_horizon import replay, sweep


H = 256
STEPS = 4 * H + 256
BATCH = 256
REPLICAS = 16


def expected(p):
    write, keep = p.unbind(-1)
    return .5 + (write - .5) * (2 * keep - 1).pow(H)


def exact_gradient(p):
    write, keep = p.unbind(-1)
    signal = 2 * keep - 1
    return p * (1-p) * torch.stack((signal.pow(H), 2 * H * (write - .5) * signal.pow(H - 1)), -1)


def sampled_gradient(p):
    # Cue signs cancel in the match representation. Draw every action,
    # pair random numbers across optimizers, and score final success only.
    # Subtract a fixed 0.5 baseline independent of the sampled trajectory.
    random = torch.rand(1, 2, REPLICAS, BATCH, H+1, device=p.device)
    write = random[..., 0] < p[..., 0, None]
    count = (random[..., 1:] < p[..., 1, None, None]).sum(-1)
    reward = (write.long() + count).remainder(2).double()  # H even
    score = torch.stack((write.double() - p[..., 0, None],
                         count - H * p[..., 1, None]), -1)
    return ((reward - .5).unsqueeze(-1) * score).mean(-2)


@torch.no_grad()
def main():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    model = replay(H, True)
    # One exact-return row, one TD row, then independent score estimates.
    init = torch.tensor([[.5, .97], [.5, .5]], dtype=torch.float64, device="cuda")
    logits = [init[:, None, :].expand(-1, REPLICAS+2, -1).logit() for _ in range(2)]
    adam = torch.optim.Adam([logits[1]], lr=.03, maximize=True, foreach=False)
    values = init.new_zeros((4, H+1, 4))
    occupancy = torch.zeros_like(values)
    gains = []
    write_grad = []
    print(f"{H=} {STEPS=} {BATCH=} {REPLICAS=} device={torch.cuda.get_device_name()}")
    for _ in range(STEPS):
        p = torch.stack(logits).sigmoid()
        values, occupancy, td = sweep(model, values, occupancy, p[:, :, 1].reshape(4, 2))
        gradient = torch.cat((exact_gradient(p[:, :, :1]), td.view(2, 2, 1, 2),
                              sampled_gradient(p[:, :, 2:])), 2)
        write_grad.append(gradient[:, :, :2, 0])
        logits[0].add_(gradient[0])
        logits[1].grad = gradient[1]
        adam.step()
        gains.append(expected(torch.stack(logits).sigmoid()))

    history = torch.stack(gains)
    gradients = torch.stack(write_grad)
    torch.testing.assert_close(gradients[H+1, :, :, 1], gradients[0, :, :, 0], rtol=1e-6, atol=1e-14)
    assert gradients[:H+1, :, :, 1].abs().max() == 0
    g0 = gradients[0, 0, 0, 0].item()
    print(f"initial_exact_write_gradient={g0:.10g} first_td={gradients[H+1,0,0,1].item():.10g} "
          f"initial_MC_write_se={math.sqrt(.0625-g0*g0)/math.sqrt(BATCH):.8g}")
    for i, optimizer in enumerate(("fixed", "adam")):
        for j, q0 in enumerate((.97, .5)):
            for k, method in enumerate(("exact", "td")):
                hits = (history[:, i, j, k] >= .95).nonzero()
                first = int(hits[0, 0]) + 1 if len(hits) else None
                w, q = logits[i][j, k].sigmoid().tolist()
                print(f"{optimizer} {q0=} {method} final={float(history[-1,i,j,k]):.8f} "
                      f"first95={first} p={w:.8f} q={q:.8f}")
            tests = history[-1, i, j, 2:]
            print(f"{optimizer} {q0=} MC mean={float(tests.mean()):.8f} "
                  f"median={float(tests.median()):.8f} above95={int((tests>=.95).sum())}/{REPLICAS}")


if __name__ == "__main__":
    main()
