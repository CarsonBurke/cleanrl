"""v4. Hindsight self, learned beliefs, two-armed Bernoulli bandit (uniform priors, H pulls per life).

One network. Its fast weights B are the belief, and it writes them itself after every pull. No critic, no bonus.
  hindsight: every past self B_t is trained toward what the newest self B_H would do (forward KL, through the writes);
             and every self, being the newest when it acts, is trained by the reward of its own pull (v1 rewarded only the last).
  lifetime:  same network, ordinary policy gradient on reward-to-go over the whole life.
  regret:    hindsight pulls only as hard as real reward says the newest self is better than that past self:
             tau_t = [E r_H - E r_t - 2 SE]+ / E KL(pi_H || pi_t), running averages of earlier updates only.
  held:      diagnostic, constant tau from the start, but the later self that teaches is a frozen, already trained network
             reading the same life, so hindsight cannot drag its own teacher.
  warm:      diagnostic, constant tau that starts halfway, once beliefs exist.
  myopic:    ablation, the same without hindsight.
Exact regrets at H=60: optimal 1.438, hindsight-consistent 1.726, greedy 1.884, Thompson 2.290."""
import argparse
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Self(nn.Module):
    def __init__(self, width=32, hidden=64):
        super().__init__()
        self.width = width
        self.query = nn.Linear(2, width)
        self.body = nn.Sequential(nn.Linear(2 * width + 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.act = nn.Linear(hidden, 2)
        self.key, self.value = nn.Linear(hidden + 4, width), nn.Linear(hidden + 4, width)
        nn.init.zeros_(self.act.weight), nn.init.zeros_(self.act.bias)

    def forward(self, belief, clock):
        now = torch.stack((torch.ones_like(clock), clock), -1)
        read = torch.einsum("nvk,nk->nv", belief, torch.tanh(self.query(now))) / self.width**0.5
        h = self.body(torch.cat((read / 8, read.asinh(), now), -1))
        return self.act(h), h

    def write(self, belief, h, action, reward):
        a = F.one_hot(action, 2).float()
        seen = torch.cat((h, a, a * reward[:, None]), -1)
        return belief + torch.einsum("nv,nk->nvk", torch.tanh(self.value(seen)), torch.tanh(self.key(seen)))


def live(net, lives, H, device, generator, judge=None):
    odds = torch.rand(lives, 2, device=device, generator=generator)
    luck = torch.rand(H + 1, 2, lives, device=device, generator=generator)
    belief = torch.zeros(lives, net.width, net.width, device=device)
    logits, actions, rewards = [], [], []
    judged = belief
    for t in range(H + 1):
        out, h = net(belief, torch.full((lives,), t / H, device=device))
        action = (luck[t, 0] < out.detach().softmax(-1)[:, 1]).long()
        reward = (luck[t, 1] < odds.gather(1, action[:, None])[:, 0]).float()
        logits.append(out), actions.append(action), rewards.append(reward)
        if t < H:
            belief = net.write(belief, h, action, reward)
        if judge is not None:
            with torch.no_grad():
                verdict, seen = judge(judged, torch.full((lives,), t / H, device=device))
                if t < H:
                    judged = judge.write(judged, seen, action, reward)
                else:
                    live.verdict = verdict.softmax(-1)
    actions = torch.stack(actions)
    regret = (odds.max(1).values[None] - odds.gather(1, actions[:H].T).T).sum(0)
    return torch.stack(logits).log_softmax(-1), actions, torch.stack(rewards), regret


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("hindsight", "lifetime", "myopic", "regret", "warm", "held"), required=True)
    p.add_argument("--pulls", type=int, default=60)
    p.add_argument("--lives", type=int, default=2048)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--tau", type=float, default=0.3, help="reward units per nat of hindsight")
    p.add_argument("--seed", type=int, default=1)
    o = p.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(o.seed)
    generator = torch.Generator(device).manual_seed(o.seed)
    net = Self().to(device)
    judge = None
    if o.mode == "held":
        judge = Self().to(device).requires_grad_(False)
        judge.load_state_dict(torch.load("benchmarks/hindsight_self_v1/bandit_v2_myopic_0.3.pt", map_location=device))
    optimizer = torch.optim.Adam(net.parameters(), lr=o.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, o.updates, o.lr / 20)
    gain, square, kl, seen, tau = 0.0, 0.0, 0.0, 0.0, torch.zeros(o.pulls, device=device)
    start = time.time()
    for update in range(o.updates + 1):
        if update % 200 == 0 or update == o.updates:
            with torch.no_grad():
                test = torch.Generator(device).manual_seed(999)
                logp, _, _, regret = live(net, 32768, o.pulls, device, test)
                prob = logp.exp()
                print(json.dumps({"mode": o.mode, "seed": o.seed, "tau": o.tau, "update": update, "lives": update * o.lives, "regret": round(regret.mean().item(), 3),
                                  "se": round((regret.std() / len(regret) ** 0.5).item(), 3),
                                  "spread": [round((2 * prob[t].min(-1).values).mean().item(), 3) for t in (0, o.pulls // 4, o.pulls // 2, o.pulls)],
                                  "tau_t": [round(tau[t].item(), 3) for t in (0, o.pulls // 4, o.pulls // 2)],
                                  "seconds": round(time.time() - start)}), flush=True)
            if update == o.updates:
                break
        logp, actions, rewards, _ = live(net, o.lives, o.pulls, device, generator, judge)
        taken = logp.gather(-1, actions[..., None])[..., 0]
        if o.mode == "lifetime":
            togo = rewards[: o.pulls].flip(0).cumsum(0).flip(0)
            advantage = togo - togo.mean(1, keepdim=True)
            loss = -(advantage / advantage.std().clamp_min(1e-6) * taken[: o.pulls]).mean()
        else:
            loss = -((rewards - rewards.mean(1, keepdim=True)) * taken).mean()
            if o.mode == "hindsight" or (o.mode == "warm" and update >= o.updates // 2):
                loss = loss - o.tau * (logp[-1].detach().exp()[None] * logp[: o.pulls]).sum(-1).mean()
        if o.mode == "held":
            loss = loss - o.tau * (live.verdict[None] * logp[: o.pulls]).sum(-1).mean()
        if o.mode == "regret":
            newest = logp[-1].detach()
            pull = -(newest.exp()[None] * logp[: o.pulls]).sum(-1).mean(1)
            loss = loss + (tau * pull).mean()
            with torch.no_grad():
                better = rewards[-1][None] - rewards[: o.pulls]
                apart = (newest.exp()[None] * (newest[None] - logp[: o.pulls])).sum(-1).mean(1)
                gain, square, kl, seen = (0.95 * old + 0.05 * new for old, new in (
                    (gain, better.mean(1)), (square, better.var(1)), (kl, apart), (seen, 1.0)))
                error = (square / seen / o.lives * 0.05 / 1.95).sqrt() if update > 60 else (square / seen / o.lives).sqrt()
                tau = ((gain / seen - 2 * error).clamp_min(0) / (kl / seen).clamp_min(1e-4)).clamp_max(3.0)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step(), schedule.step()
    torch.save(net.state_dict(), f"benchmarks/hindsight_self_v1/bandit_v4_{o.mode}_{o.tau}_s{o.seed}.pt")


if __name__ == "__main__":
    main()
