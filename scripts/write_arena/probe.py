"""Intervene on the delay between verified feedback and recall."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def recall(agent, standard, gap, batch=512):
    # Start with the same first round. Remove all round-two offers, so
    # distractors are the only new information before the repeated quiz.
    key, channel, price, flag, sign, truth = [x[:, :batch] for x in standard]
    gen = torch.Generator(device="cuda").manual_seed(1)
    fillers = F.normalize(torch.randn(gap, batch, 16, device="cuda", generator=gen), dim=-1)
    labels = torch.randint(2, (gap, batch), device="cuda", generator=gen) * 2 - 1
    agent.reset(batch, False)
    for i in range(len(key)//2):
        a = agent.act(key[i], channel[i], price[i], flag[i])
        reward = (1-flag[i]) * (2*a-1 == truth[i]) - price[i] * a
        agent.observe(sign[i] * flag[i] * a, reward)

    def quiz(x, y):
        a = agent.act(x, channel[-1], price[-1], flag[-1])
        hit = (2*a-1 == y).float()
        agent.observe(torch.zeros_like(hit), hit)
        return hit

    for x, y in zip(fillers, labels):
        quiz(x, y)
    score = torch.stack([quiz(x, y) for x, y in zip(key[-8:], truth[-8:])])
    agent.finish()
    return score.mean().item()
