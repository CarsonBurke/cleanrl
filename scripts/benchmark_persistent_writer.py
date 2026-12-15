"""Can return alone select a useful memory rule when remembering costs reward?

A one-bit cue is offered for a fee. A wrong retention decision replaces
the register with an independent fair bit. There are H intervening decisions
of K types, cycled evenly. Each type has a fixed binary rule unknown to the
learner. Compare resampling decisions vs sampling a rule once per episode.
The same terminal match reward and Adam update train every condition.
"""
import torch

from cleanrl.shared.runtime import configure_runtime


def evaluate(prob, desired, blocks, fee, useful=True):
    """Exact test expectation. Not called by the optimizer."""
    write = prob[:, 0]
    correct = torch.where(desired, prob[:, 1:], 1 - prob[:, 1:])
    survive = correct.prod(-1).pow(blocks)
    accuracy = .5 + .5 * useful * write * survive
    return accuracy, accuracy - fee * write


@torch.no_grad()
def rollouts(prob, desired, blocks, fee, useful, n):
    """Sufficient statistics of the simulator. After any overwrite, the
    last fresh bit is uniform and independent of all decisions. A binomial
    count per type gives exactly the score of all independent rule samples.
    """
    shape = (n, len(prob))
    write = torch.rand(shape, device=prob.device) < prob[:, 0]
    choices = prob[:, 1:].expand(n, -1, -1)
    ones = torch.binomial(torch.full_like(choices, blocks), choices)
    survive = (ones == desired * blocks).all(-1)
    lucky = torch.rand(shape, device=prob.device) < .5
    reward = (lucky | (write & survive & useful)).float() - fee * write
    score = torch.cat(((write.float() - prob[:, 0]).unsqueeze(-1), ones - blocks * choices), -1)
    return reward, score


def train(types=1, blocks=1, fee=.1, useful=True, replicas=16, batch=512, curriculum=False):
    torch.manual_seed(1)
    desired = torch.rand(replicas, types, device="cuda") < .5
    logits = torch.nn.Parameter(torch.zeros(replicas, 1 + types, device="cuda"))
    optim = torch.optim.Adam([logits], lr=.06, fused=True)
    for i in range(600):
        # Simpler tasks use a random subset of the same rule types. No
        # correct rule is exposed. The final 200 updates use the full task.
        active = min(types, 2 ** (i // 100)) if curriculum else types
        idx = torch.randperm(types, device="cuda")[:active] if active < types else None
        if idx is None:
            sub_logits, labels = logits, desired
        else:
            sub_logits = torch.cat((logits[:, :1], logits[:, 1 + idx]), dim=1)
            labels = desired[:, idx]
        reward, scores = rollouts(sub_logits.detach().sigmoid(), labels, blocks, fee, useful, batch)
        advantage = (reward - reward.mean(0)) * (batch / (batch - 1))
        grad = (advantage[..., None] * scores).mean(0)
        optim.zero_grad(set_to_none=True)
        (-(sub_logits * grad).sum()).backward()
        optim.step()
    p = logits.detach().sigmoid().double()
    accuracy, value = evaluate(p, desired, blocks, fee, useful)
    deterministic = evaluate((p > .5).double(), desired, 1, fee, useful)[1]
    print(f"{curriculum=} {types=} {blocks=} {fee=} {useful=} write={p[:,0].mean().item():.5f} "
          f"accuracy={accuracy.mean().item():.5f} return={value.mean().item():.5f} "
          f"min={value.min().item():.5f} max={value.max().item():.5f} "
          f"deterministic_return={deterministic.mean().item():.5f}")


if __name__ == "__main__":
    configure_runtime()
    for types in (1, 4, 16):
        for blocks in (512 // types, 1):
            train(types=types, blocks=blocks)
    train(blocks=1, useful=False)
    train(blocks=1, fee=.6)
    train(types=16, blocks=1, curriculum=True)
    train(types=16, blocks=32, curriculum=True)
