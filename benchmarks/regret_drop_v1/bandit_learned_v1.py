"""Regret-drop credit with learned beliefs. Same network, budget, seed and test lives as hindsight_self_v1/bandit_v1.py.

One network whose only output is an action; its fast weights are its belief and it writes them itself.
"If this were my last pull" is the same network asked with the clock at 1. Trained on real reward plus tau*entropy, those
preferences equal expected reward / tau up to a constant, so the newest self's preferences can judge the life without a value output.
  dW_t = m[a_t] + (left-1) J_{t+1} - left J_t,   m = tau * newest self's last-pull logits,  J_t = m averaged over self t's last-pull choice
The unknown constant in m cancels inside dW_t.
  drop:     past selves are credited with the traced dW, everything judged by the newest self.
  lifetime: control. Same last-pull training, but credit is raw reward-to-go."""
import argparse, json, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindsight_self_v1"))
from bandit_v1 import Self


def live(net, lives, H, device, generator):
    odds = torch.rand(lives, 2, device=device, generator=generator)
    luck = torch.rand(H + 1, 2, lives, device=device, generator=generator)
    belief = torch.zeros(lives, net.width, net.width, device=device)
    one, acts, lasts, actions, rewards = torch.ones(lives, device=device), [], [], [], []
    for t in range(H + 1):
        last, h_last = net(belief, one)
        out, h = net(belief, one * (t / H)) if t < H else (last, h_last)
        action = (luck[t, 0] < out.detach().softmax(-1)[:, 1]).long()
        reward = (luck[t, 1] < odds.gather(1, action[:, None])[:, 0]).float()
        acts.append(out), lasts.append(last), actions.append(action), rewards.append(reward)
        if t < H:
            belief = net.write(belief, h, action, reward)
    actions = torch.stack(actions)
    regret = (odds.max(1).values[None] - odds.gather(1, actions[:H].T).T).sum(0)
    return torch.stack(acts).log_softmax(-1), torch.stack(lasts).log_softmax(-1), actions, torch.stack(rewards), regret, odds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("drop", "lifetime"), required=True)
    p.add_argument("--trace", type=float, default=0.9)
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--pulls", type=int, default=60)
    p.add_argument("--lives", type=int, default=2048)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=1)
    o = p.parse_args()
    device, H = torch.device("cuda"), o.pulls
    torch.manual_seed(o.seed)
    generator = torch.Generator(device).manual_seed(o.seed)
    net = Self().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=o.lr, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, o.updates, o.lr / 20)
    left = (H - torch.arange(H, device=device, dtype=torch.float32))[:, None]
    start = time.time()
    for update in range(o.updates + 1):
        if update % 200 == 0 or update == o.updates:
            with torch.no_grad():
                test = torch.Generator(device).manual_seed(999)
                logp, last, _, _, regret, odds = live(net, 32768, H, device, test)
                gap = o.tau * (last[-1, :, 1] - last[-1, :, 0])
                print(json.dumps({"mode": o.mode, "trace": o.trace, "norm": o.normalize, "lives": update * o.lives, "regret": round(regret.mean().item(), 3),
                                  "se": round((regret.std() / len(regret) ** 0.5).item(), 3),
                                  "judge_corr": round(torch.corrcoef(torch.stack((gap, odds[:, 1] - odds[:, 0])))[0, 1].item(), 3),
                                  "spread": [round((2 * logp[t].exp().min(-1).values).mean().item(), 3) for t in (0, H // 4, H // 2, H)],
                                  "seconds": round(time.time() - start)}), flush=True)
            if update == o.updates:
                break
        logp, last, actions, rewards, _, _ = live(net, o.lives, H, device, generator)
        taken = logp.gather(-1, actions[..., None])[..., 0]
        # Real reward trains "what would I do if this were my last pull", off-policy from the pulls really made.
        last_taken = last.gather(-1, actions[..., None])[..., 0]
        ratio = (last_taken - taken).detach().exp()
        ground = -(ratio * (rewards - rewards.mean()) * last_taken).mean() - o.tau * -(last.exp() * last).sum(-1).mean()
        with torch.no_grad():
            if o.mode == "drop":
                m = o.tau * last[-1]
                J = (last.exp() * m[None]).sum(-1)
                dW = m.gather(1, actions[:H].T).T + (left - 1) * J[1:] - left * J[:-1]
                credit, acc = torch.empty_like(dW), torch.zeros_like(dW[0])
                for t in reversed(range(H)):
                    acc = dW[t] + o.trace * acc
                    credit[t] = acc
            else:
                credit = rewards[:H].flip(0).cumsum(0).flip(0)
            credit = credit - credit.mean(1, keepdim=True)
            if o.normalize:
                credit = credit / credit.std().clamp_min(1e-6)
        loss = ground - (credit * taken[:H]).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step(), schedule.step()


if __name__ == "__main__":
    main()
