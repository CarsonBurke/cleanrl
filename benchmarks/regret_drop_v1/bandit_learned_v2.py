"""v2. Regret-drop credit with learned beliefs, real reward always counted in full.

v1 let the newest self's opinion replace the reward of the action it judged; an early lean then paid itself and every run collapsed.
Now  credit_t = trace of [ r_t + b_{t+1} (left-1) J_{t+1} - b_t left J_t ]
J_t is how good self t's last-pull choice is in the newest self's eyes, with the unknown constant set so that the
newest self's view of the whole life matches the reward really received. With trace 1 this is reward-to-go - b_t left J_t.
  ground:   b = 1, the judge is trusted from the start.
  earned:   b_t = regression of real reward-to-go on left J_t over earlier updates only, so an ignorant judge gets 0.
  lifetime: b = 0, ordinary reward-to-go (same last-pull training)."""
import argparse, json, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindsight_self_v1"))
from bandit_v1 import Self

import tb


def live(net, lives, H, device, generator, every=True):
    odds = torch.rand(lives, 2, device=device, generator=generator)
    luck = torch.rand(H + 1, 2, lives, device=device, generator=generator)
    belief = torch.zeros(lives, net.width, net.width, device=device)
    one, acts, beliefs, actions, rewards = torch.ones(lives, device=device), [], [], [], []
    for t in range(H + 1):
        out, h = net(belief, one * (t / H))
        action = (luck[t, 0] < out.detach().softmax(-1)[:, 1]).long()
        reward = (luck[t, 1] < odds.gather(1, action[:, None])[:, 0]).float()
        acts.append(out), actions.append(action), rewards.append(reward)
        if every:
            beliefs.append(belief)
        if t < H:
            belief = net.write(belief, h, action, reward)
    actions, acts = torch.stack(actions), torch.stack(acts).log_softmax(-1)
    last = net(torch.cat(beliefs), one.repeat(H + 1))[0].view(H + 1, lives, 2).log_softmax(-1) if every else acts[-1:]
    regret = (odds.max(1).values[None] - odds.gather(1, actions[:H].T).T).sum(0)
    return acts, last, actions, torch.stack(rewards), regret, odds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("ground", "earned", "lifetime"), required=True)
    p.add_argument("--trace", type=float, default=1.0)
    p.add_argument("--raw", action="store_true", help="credit in pulls, not divided by its std, so unbiased credits share one expected gradient")
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--pulls", type=int, default=60)
    p.add_argument("--lives", type=int, default=2048)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=1)
    o = p.parse_args()
    device, H = torch.device("cuda"), o.pulls
    writer = tb.open_run(f"rdropL2_{o.mode}_trace{o.trace}{'_raw' if o.raw else ''}_lives{o.lives}", H, o.seed)
    torch.manual_seed(o.seed)
    generator = torch.Generator(device).manual_seed(o.seed)
    net = Self().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=o.lr, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, o.updates, o.lr / 20)
    left = (H - torch.arange(H, device=device, dtype=torch.float32))[:, None]
    cov, var, noise = torch.zeros(H, 1, device=device), torch.zeros(H, 1, device=device), 1.0
    start = time.time()
    for update in range(o.updates + 1):
        if update % 200 == 0 or update == o.updates:
            with torch.no_grad():
                test = torch.Generator(device).manual_seed(999)
                logp, last, _, _, regret, odds = live(net, 32768, H, device, test, every=False)
                gap = o.tau * (last[-1, :, 1] - last[-1, :, 0])
                row = {"mode": o.mode, "trace": o.trace, "lives": update * o.lives, "regret": round(regret.mean().item(), 3),
                                  "se": round((regret.std() / len(regret) ** 0.5).item(), 3),
                                  "judge_corr": round(torch.corrcoef(torch.stack((gap, odds[:, 1] - odds[:, 0])))[0, 1].item(), 3),
                                  "spread": [round((2 * logp[t].exp().min(-1).values).mean().item(), 3) for t in (0, H // 4, H // 2, H)],
                                  "b": [round((cov[t] / var[t].clamp_min(1e-8)).item(), 2) for t in (0, H // 4, H // 2)], "var_ratio": round(float(noise), 3),
                                  "seconds": round(time.time() - start)}
                print(json.dumps(row), flush=True)
                tb.log(writer, row, H)
            if update == o.updates:
                break
        logp, last, actions, rewards, _, _ = live(net, o.lives, H, device, generator)
        taken = logp.gather(-1, actions[..., None])[..., 0]
        # Real reward trains "what would I do if this were my last pull", off-policy from the pulls really made.
        last_taken = last.gather(-1, actions[..., None])[..., 0]
        ratio = (last_taken - taken).detach().exp()
        ground = -(ratio * (rewards - rewards.mean()) * last_taken).mean() - o.tau * -(last.exp() * last).sum(-1).mean()
        with torch.no_grad():
            togo = rewards[:H].flip(0).cumsum(0).flip(0)
            m = o.tau * last[-1]
            m = m + (rewards[:H].mean(0) - m.gather(1, actions[:H].T).mean(1))[:, None]
            view = torch.cat((left, left[:1] * 0)) * (last.exp() * m[None]).sum(-1)
            x, y = view[:H] - view[:H].mean(1, keepdim=True), togo - togo.mean(1, keepdim=True)
            b = {"ground": torch.ones_like(cov), "earned": cov / var.clamp_min(1e-8), "lifetime": torch.zeros_like(cov)}[o.mode]
            seen = b * view[:H]
            d = rewards[:H] + torch.cat((seen[1:], seen[:1] * 0)) - seen
            credit, acc = torch.empty_like(d), torch.zeros_like(d[0])
            for t in reversed(range(H)):
                acc = d[t] + o.trace * acc
                credit[t] = acc
            credit = credit - credit.mean(1, keepdim=True)
            noise = credit.var() / y.var()
            if not o.raw:
                credit = credit / credit.std().clamp_min(1e-6)
            cov, var = 0.95 * cov + 0.05 * (x * y).mean(1, keepdim=True), 0.95 * var + 0.05 * (x * x).mean(1, keepdim=True)
        loss = ground - (credit * taken[:H]).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step(), schedule.step()
    writer.close()


if __name__ == "__main__":
    main()
