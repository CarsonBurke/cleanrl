"""v4. v3 plus sampled selves: each life draws its action weights once, mean + sigma*eps, and lives as that self throughout.

Question: does lasting variety between lives keep both arms tried, so that a self-judged credit can bootstrap instead of collapsing?
sigma is learned by the same gradient, or held with --fixed. `regret` tests the mean self (comparable with v1-v3), `regret_sampled` sampled ones.
Modes are v3's: self, sibling, sibmean, lifetime. The newest self judges with the mean weights."""
import argparse, json, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hindsight_self_v1"))
from bandit_v1 import Self

import tb


def live(net, lives, H, device, generator, every=True, paired=True, sampled=True):
    odds = torch.rand(lives // 2 if paired else lives, 2, device=device, generator=generator)
    odds = odds.repeat(2, 1) if paired else odds
    luck = torch.rand(H + 1, 2, lives, device=device, generator=generator)
    eps = torch.randn(lives, net.act.in_features + 1, 2, device=device, generator=generator) if sampled else None
    belief = torch.zeros(lives, net.width, net.width, device=device)
    one, acts, beliefs, actions, rewards = torch.ones(lives, device=device), [], [], [], []
    for t in range(H + 1):
        out, h = net(belief, one * (t / H))
        if sampled:
            out = out + net.log_sigma.exp() * torch.einsum("nk,nka->na", torch.cat((h, one[:, None]), -1), eps)
        action = (luck[t, 0] < out.detach().softmax(-1)[:, 1]).long()
        reward = (luck[t, 1] < odds.gather(1, action[:, None])[:, 0]).float()
        acts.append(out), actions.append(action), rewards.append(reward)
        if every:  # without gradients, ask right away instead of keeping every belief in memory
            beliefs.append(belief if torch.is_grad_enabled() else net(belief, one)[0])
        if t < H:
            belief = net.write(belief, h, action, reward)
    actions, acts = torch.stack(actions), torch.stack(acts).log_softmax(-1)
    if not every:
        last = acts[-1:]
    elif torch.is_grad_enabled():
        last = net(torch.cat(beliefs), one.repeat(H + 1))[0].view(H + 1, lives, 2).log_softmax(-1)
    else:
        last = torch.stack(beliefs).log_softmax(-1)
    regret = (odds.max(1).values[None] - odds.gather(1, actions[:H].T).T).sum(0)
    return acts, last, actions, torch.stack(rewards), regret, odds


def views(o, last, actions, rewards, left):
    """left * J_t for t < H, as judged by the life's own newest self, by its sibling's, and by the sibling's average reward."""
    H, half = o.pulls, rewards.shape[1] // 2
    m = o.tau * last[-1]
    m = m + (rewards[:H].mean(0) - m.gather(1, actions[:H].T).mean(1))[:, None]
    choice = last[:H].exp()
    return {"self": left * (choice * m).sum(-1), "sibling": left * (choice * m.roll(half, 0)).sum(-1),
            "sibmean": left * rewards[:H].mean(0).roll(half, 0)}


def push(o, net, left, generator):
    H, sums = o.pulls, {}
    for _ in range(4):
        logp, last, actions, rewards, _, _ = live(net, 16384, H, left.device, generator)
        prob, togo = logp[:H].exp(), rewards[:H].flip(0).cumsum(0).flip(0)
        arm = prob.argmax(-1)
        lean = (actions[:H] == arm).float() - prob.gather(-1, arm[..., None])[..., 0]
        v = views(o, last, actions, rewards, left)
        # the sibling baseline has mean zero push and only makes the truth easier to see
        for k, credit in {"real": togo - v["sibling"], "self": togo - v["self"]}.items():
            c = ((credit - credit.mean(1, keepdim=True)) * lean).mean(0)
            sums.setdefault(k, []).append(c)
    out = {k: torch.cat(v) for k, v in sums.items()}
    return {k: [round(v.mean().item(), 5), round((v.std() / len(v) ** 0.5).item(), 5)] for k, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("sibling", "sibmean", "self", "lifetime"), required=True)
    p.add_argument("--every", type=int, default=200)
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--stop", type=int, default=0)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--pulls", type=int, default=60)
    p.add_argument("--lives", type=int, default=2048)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=1)
    o = p.parse_args()
    device, H = torch.device("cuda"), o.pulls
    writer = tb.open_run(f"rdropL4_{o.mode}_{'fixed' if o.fixed else 'learned'}{o.sigma}_lives{o.lives}{'_probe' if o.stop else ''}", H, o.seed)
    torch.manual_seed(o.seed)
    generator = torch.Generator(device).manual_seed(o.seed)
    net = Self().to(device)
    net.log_sigma = nn.Parameter(torch.tensor(o.sigma, device=device).log(), requires_grad=not o.fixed)
    optimizer = torch.optim.Adam([q for q in net.parameters() if q.requires_grad], lr=o.lr, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, o.updates, o.lr / 20)
    left = (H - torch.arange(H, device=device, dtype=torch.float32))[:, None]
    cov, var, noise = torch.zeros(H, 1, device=device), torch.zeros(H, 1, device=device), 1.0
    start = time.time()
    for update in range(o.updates + 1):
        if update % o.every == 0 or update == o.updates:
            with torch.no_grad():
                test = torch.Generator(device).manual_seed(999)
                logp, last, _, _, regret, odds = live(net, 32768, H, device, test, every=False, paired=False, sampled=False)
                tried = live(net, 32768, H, device, torch.Generator(device).manual_seed(999), every=False, paired=False)[4]
                gap = o.tau * (last[-1, :, 1] - last[-1, :, 0])
                row = {"mode": o.mode, "lives": update * o.lives, "regret": round(regret.mean().item(), 3),
                                  "regret_sampled": round(tried.mean().item(), 3), "sigma": round(net.log_sigma.exp().item(), 3),
                                  "se": round((regret.std() / len(regret) ** 0.5).item(), 3),
                                  "judge_corr": round(torch.corrcoef(torch.stack((gap, odds[:, 1] - odds[:, 0])))[0, 1].item(), 3),
                                  "spread": [round((2 * logp[t].exp().min(-1).values).mean().item(), 3) for t in (0, H // 4, H // 2, H)],
                                  "b": [round((cov[t] / var[t].clamp_min(1e-8)).item(), 2) for t in (0, H // 4, H // 2)], "var_ratio": round(float(noise), 3),
                                  "push": push(o, net, left, torch.Generator(device).manual_seed(7)),
                                  "seconds": round(time.time() - start)}
                row["peak_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
                print(json.dumps(row), flush=True)
                tb.log(writer, row, H)
            if update == (o.stop or o.updates):
                break
        logp, last, actions, rewards, _, _ = live(net, o.lives, H, device, generator)
        taken = logp.gather(-1, actions[..., None])[..., 0]
        # Real reward trains "what would I do if this were my last pull", off-policy from the pulls really made.
        last_taken = last.gather(-1, actions[..., None])[..., 0]
        ratio = (last_taken - taken).detach().exp()
        ground = -(ratio * (rewards - rewards.mean()) * last_taken).mean() - o.tau * -(last.exp() * last).sum(-1).mean()
        with torch.no_grad():
            togo = rewards[:H].flip(0).cumsum(0).flip(0)
            view = views(o, last, actions, rewards, left).get(o.mode, torch.zeros_like(togo))
            x, y = view - view.mean(1, keepdim=True), togo - togo.mean(1, keepdim=True)
            b = {"self": torch.ones_like(cov), "lifetime": torch.zeros_like(cov)}.get(o.mode, cov / var.clamp_min(1e-8))
            credit = y - b * x
            noise = credit.var() / y.var()
            cov, var = 0.95 * cov + 0.05 * (x * y).mean(1, keepdim=True), 0.95 * var + 0.05 * (x * x).mean(1, keepdim=True)
        loss = ground - (credit * taken[:H]).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step(), schedule.step()
    writer.close()


if __name__ == "__main__":
    main()
