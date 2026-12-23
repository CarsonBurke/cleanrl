"""Where a learned self loses reward, against the exact optimum of the H-pull bandit.

For every pull, loss = V*(counts) - Q*(counts, action). Summed over a life its mean is (regret - optimal regret).
  needless: pulled the arm with the lower posterior mean when the exact answer was the better-looking arm.
  missed:   pulled the better-looking arm when the exact answer was to try the other.
  last:     posterior-mean reward given up on the final pull, where exploring is worth nothing: purely a poor belief.
Each network is also run always taking its likeliest arm ("sure"), which separates noise from misjudgement."""
import json
import sys

import torch

from bandit_v4 import Self


def exact(H, device):
    """gap[t][n0, s0, s1, a]: reward lost by pulling a after t pulls, n0 of them on arm 0."""
    n0, s0, s1 = torch.meshgrid(*[torch.arange(H + 2, device=device)] * 3, indexing="ij")
    value, gap = torch.zeros((H + 2,) * 3, device=device, dtype=torch.float64), [None] * H
    for t in reversed(range(H)):
        n1 = (t - n0).clamp_min(0)
        p0, p1 = (s0 + 1).double() / (n0 + 2), (s1 + 1).double() / (n1 + 2)
        p0, p1 = p0.clamp_max(1), p1.clamp_max(1)
        up = lambda i, j, k: value[(n0 + i).clamp_max(H + 1), (s0 + j).clamp_max(H + 1), (s1 + k).clamp_max(H + 1)]
        q = torch.stack((p0 + p0 * up(1, 1, 0) + (1 - p0) * up(1, 0, 0), p1 + p1 * up(0, 0, 1) + (1 - p1) * up(0, 0, 0)), -1)
        value = q.max(-1).values
        gap[t] = value[..., None] - q
    return gap, H * 2 / 3 - value[0, 0, 0].item()


@torch.no_grad()
def run(net, gap, H, lives, device, sure):
    g = torch.Generator(device).manual_seed(999)
    odds = torch.rand(lives, 2, device=device, generator=g)
    belief = torch.zeros(lives, net.width, net.width, device=device)
    n, s, row = torch.zeros(lives, 2, device=device).long(), torch.zeros(lives, 2, device=device).long(), torch.arange(lives, device=device)
    needless, missed, regret = torch.zeros(H, device=device), torch.zeros(H, device=device), 0.0
    for t in range(H + 1):
        logits, h = net(belief, torch.full((lives,), t / H, device=device))
        action = logits.argmax(-1) if sure else (torch.rand(lives, device=device, generator=g) < logits.softmax(-1)[:, 1]).long()
        mean = (s + 1).double() / (n + 2)
        short = mean.max(-1).values - mean[row, action]
        if t == H:
            return {"regret": regret, "needless": needless, "missed": missed, "last": short.mean().item()}
        lost = gap[t][n[:, 0], s[:, 0], s[:, 1]][row, action]
        needless[t], missed[t] = (lost * (short > 1e-9)).mean(), (lost * (short <= 1e-9)).mean()
        regret += (odds.max(-1).values - odds[row, action]).mean().item()
        reward = (torch.rand(lives, device=device, generator=g) < odds[row, action]).long()
        n[row, action] += 1
        s[row, action] += reward
        belief = net.write(belief, h, action, reward.float())


if __name__ == "__main__":
    H, device = 60, torch.device("cuda")
    gap, optimal = exact(H, device)
    print("optimal regret", round(optimal, 3))
    for path in sys.argv[1:]:
        net = Self().to(device)
        net.load_state_dict(torch.load(path, map_location=device))
        for sure in (False, True):
            r = run(net, gap, H, 131072, device, sure)
            thirds = lambda x: [round(v, 3) for v in x.view(6, 10).sum(1).tolist()]
            print(json.dumps({"net": path.split("/")[-1][:-3], "sure": sure, "regret": round(r["regret"], 3),
                              "check": round(optimal + (r["needless"] + r["missed"]).sum().item(), 3), "last": round(r["last"], 4),
                              "needless": thirds(r["needless"]), "missed": thirds(r["missed"])}), flush=True)
