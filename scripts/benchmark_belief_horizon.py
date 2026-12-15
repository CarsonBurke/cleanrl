"""Forward-only scalar credit through a chain of real memory decisions.

A sign h is displayed once. Each of H observed random cues multiplies h.
A binary register is written from the initial display and then adjusted
by a stochastic flip/keep decision on every cue. The terminal answer is the
register. The only reward is whether that answer matches the final hidden sign.

The policy class shares one symmetric logit for writing and one for all
subsequent adjustments. A positive logit favors the observed cue sign over
its negation. This symmetry, the register and the terminal readout are given.
A training-only critic can reconstruct h from the final bit of feedback and
the cue history. The actor never receives that reconstruction.

Use mlq. One synchronous TD sweep propagates values one edge. A separate
forward occupancy sweep supplies state frequencies to the local actor update.
Neither sweep builds a gradient graph. No reward-to-go label or known
multi-step return enters learning.
"""
import torch

from cleanrl.shared.runtime import configure_runtime


def episodes(length, probability, n):
    """Batched on-policy trajectories. Keep all actions explicit, including the first write."""
    shape = (*probability.shape[:-1], n, length + 1)
    cue = torch.randint(2, shape, device=probability.device) * 2 - 1
    match = torch.rand(shape, device=cue.device) < probability[..., None, :]
    command = torch.where(match, cue, -cue)
    memory = command.cumprod(-1)
    hidden = cue.cumprod(-1)
    reward = (memory[..., -1] == hidden[..., -1]).double()
    return cue, match, memory, reward


def replay(length, full):
    """Estimate all conditional transition rows from 8192 uniformly random episodes."""
    device = "cuda"
    cue, match, memory, reward = episodes(length, torch.full((length + 1,), .5, device=device), 8192)
    state = (memory > 0).long()
    if full:
        # Recover a state feature offline. The last answer and reward tell us
        # the final sign, so all preceding signs follow by reversing the toggles.
        last = torch.where(reward.bool(), memory[:, -1], -memory[:, -1])
        suffix = cue[:, 1:].flip(1).cumprod(1).flip(1)
        previous = last[:, None] * suffix
        state = state + 2 * (torch.cat((previous, last[:, None]), 1) > 0).long()
    width = 4 if full else 2
    index = ((state[:, :-1] * 2 + match[:, 1:].long()) * width + state[:, 1:]).T
    counts = torch.zeros(length, width * 2 * width, device=device, dtype=torch.float64)
    counts.scatter_add_(1, index, torch.ones_like(index, dtype=counts.dtype))
    counts = counts.view(length, width, 2, width)
    initial = torch.zeros(2 * width, device=device, dtype=counts.dtype)
    initial.scatter_add_(0, match[:, 0].long() * width + state[:, 0], torch.ones_like(reward))
    initial = initial.view(2, width)
    terminal = torch.zeros(width, 2, device=device, dtype=counts.dtype)
    terminal.scatter_add_(0, state[:, -1:].expand(-1, 2), torch.stack((reward, torch.ones_like(reward)), 1))
    if min(counts.sum(-1).min(), initial.sum(-1).min(), terminal[:, 1].min()) <= 0:
        raise RuntimeError("incomplete replay coverage")
    return counts / counts.sum(-1, keepdim=True), initial / initial.sum(-1, keepdim=True), terminal[:, 0] / terminal[:, 1]


def sweep(model, values, occupancy, p):
    transitions, first, terminal = model
    action_prob = torch.stack((1-p, p), -1)
    kernel = (transitions * action_prob[:, 1, None, None, :, None]).sum(-2)
    new_occupancy = torch.cat(((action_prob[:, 0] @ first).unsqueeze(1),
                               (occupancy[:, :-1, :, None] * kernel).sum(-2)), 1)
    bootstrap = (kernel * values[:, 1:, None, :]).sum(-1)
    new_values = torch.cat((bootstrap, terminal.expand(len(p), 1, -1)), 1)
    # Exact expectation over actions of score times next V, conditional
    # on the empirical one-step model. p is the probability of matching a cue.
    write = (values[:, 0] * (first[1] - first[0])).sum(-1)
    advantage = ((transitions[:, :, 1] - transitions[:, :, 0]) * values[:, 1:, None, :]).sum(-1)
    adjust = (occupancy[:, :-1] * advantage).sum((1, 2))
    score = p * (1-p) * torch.stack((write, adjust), -1)
    return new_values, new_occupancy, score


@torch.no_grad()
def run(length):
    # Discount one on this finite task so attenuation cannot be blamed on gamma.
    torch.manual_seed(1)
    full, blind = replay(length, True), replay(length, False)
    for label, model in (("reconstructed", full), ("register_only", blind)):
        p0 = torch.tensor([[.5, .97], [.5, .97], [.5, .5], [.5, .995]], device="cuda", dtype=torch.float64)
        logits = p0.logit()
        values = model[2].new_zeros((len(p0), length + 1, len(model[2])))
        occupancy = torch.zeros_like(values)
        gradients = []
        for step in range(4 * length + 256):
            values, occupancy, score = sweep(model, values, occupancy, logits.sigmoid())
            gradients.append(score[:, 0])
            # Row zero fits the critic without any policy improvement.
            logits[1:] += score[1:]
        p = logits.sigmoid()
        policy = torch.cat((p[:, :1], p[:, 1:].expand(-1, length)), 1)
        cue, _, memory, reward = episodes(length, policy, 32768)
        accuracy = (memory == cue.cumprod(-1)).double().mean(1)
        expected = .5 + (p[:, 0] - .5) * (2*p[:, 1]-1).pow(length)
        torch.testing.assert_close(reward.mean(1), expected, atol=.012, rtol=0.)
        trace = torch.stack(gradients)
        print(f"{length=} critic={label} initial_write_gradient={float(trace[length+1,0]):.8g} "
              f"max_before={float(trace[:length+1].abs().max()):.3g}")
        for i, method in enumerate(("TD_only", "improve", "chance_init", "strong_init")):
            print(f"  {method} q0={float(p0[i,1]):.3f} write_grad0={float(trace[length+1,i]):.6g} "
                  f"write={float(p[i,0]):.6f} adjust={float(p[i,1]):.6f} "
                  f"memory_mid={float(accuracy[i,length//2]):.6f} reward={float(reward[i].mean()):.6f} "
                  f"exact={float(expected[i]):.6f}")


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for horizon in (1, 8, 32, 100, 256):
        run(horizon)
