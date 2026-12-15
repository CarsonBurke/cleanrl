"""When can terminal reward teach memory without backpropagation through time?

A balanced hidden bit is shown once. A randomized writer may store the cue
or retain the initially random bit. At each subsequent step it may preserve
memory or overwrite with an independent distractor. A separate read pays
one for a match and zero otherwise. Only this reward trains the two logits.
Neither the cue nor match status is available to a critic after writing.

The exact on-policy value conditional on (time, current memory bit) is
constant along the episode, by symmetry and the tower property. With gamma
one its TD errors before the terminal read vanish. An online score sum can
still connect that final error to earlier write and retention decisions.
"""
import torch

from cleanrl.shared.runtime import configure_runtime


def success(p, horizon):
    """Evaluation only. p[...,0] writes, p[...,1] retains per distractor."""
    return 0.5 + 0.5 * p[..., 0] * p[..., 1].pow(horizon)


@torch.no_grad()
def episode(p, horizon, batch, trace_decay=1.0):
    """Parallel simulation of independent decisions, accumulating only local scores.

    The most recent overwrite is an independent fair bit, so it suffices to
    sample one fallback bit. Process 32 decisions at a time to bound storage.
    """
    shape = (batch, len(p))
    cue = torch.rand(shape, device=p.device) < 0.5
    fallback = torch.rand(shape, device=p.device) < 0.5
    wrote = torch.rand(shape, device=p.device) < p[:, 0]
    remembered = wrote.clone()
    retention = torch.zeros(shape, device=p.device)
    for begin in range(0, horizon, 32):
        count = min(horizon - begin, 32)
        keep = torch.rand((count, *shape), device=p.device) < p[:, 1]
        remembered &= keep.all(0)
        if trace_decay == 1:
            retention += keep.sum(0) - count * p[:, 1]
        else:
            decay = trace_decay ** torch.arange(count - 1, -1, -1, device=p.device)
            retention = trace_decay**count * retention + ((keep.float() - p[:, 1]) * decay[:, None, None]).sum(0)
    response = torch.where(remembered, cue, fallback)
    reward = (response == cue).float()
    credit = torch.stack(((wrote.float() - p[:, 0]) * trace_decay**horizon, retention), -1)
    return reward, credit


def train(label, schedule, trace_decay=1.0, replicas=8, batch=1024):
    torch.manual_seed(1)
    logits = torch.nn.Parameter(torch.zeros(replicas, 2, device="cuda"))
    optim = torch.optim.Adam([logits], lr=.06, fused=True)
    for h in schedule:
        p = logits.detach().sigmoid()
        reward, credit = episode(p, h, batch, trace_decay)
        # Independent leave-one-out baseline. No derivatives through history.
        advantage = (reward - reward.mean(0)) * (batch / (batch - 1))
        gradient = (credit * advantage[..., None]).mean(0)
        optim.zero_grad(set_to_none=True)
        (-logits * gradient).sum().backward()
        optim.step()
    p = logits.detach().sigmoid().double()
    print(label, "write, retain", p.mean(0).tolist())
    for h in (0, 8, 32, 128, 512, 1024):
        value = success(p, h)
        print(f" H={h:4} accuracy={value.mean().item():.6f} range=[{value.min().item():.6f},{value.max().item():.6f}]")


def main():
    configure_runtime()
    # Equal number of learner updates and episodes. Flat training has more
    # simulator steps. The last curriculum never trains beyond 32 steps.
    train("flat", [512] * 600)
    train("short", [min(32, 2**(i // 60)) for i in range(600)])
    staged = [2**(i // 60) for i in range(600)]
    train("staged", staged)
    train("staged_decay_95", staged, trace_decay=.95)


if __name__ == "__main__":
    main()
