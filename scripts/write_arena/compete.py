"""Identical external histories, candidate information budgets and scoring."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .probe import recall

NAMES = ("association", "recurrence", "attention", "bellman", "counterfactual", "plain", "discovery", "frozen", "relation", "myopic", "hybrid", "frozen_relation")
RELIABILITY = (.95, .12, .5, .70)
BATCH = 256
EVAL = 2048
UPDATES = 256


@dataclass(frozen=True)
class Task:
    keys: int = 8
    offers: int = 3
    low: float = .02
    high: float = .22


TASKS = {"standard": Task(), "long": Task(8, 9), "costly": Task(8, 3, .25, .55),
         "crowded": Task(24, 3)}


def oracle(task):
    """Expected optimum knowing the task law. Integrate over unseen offers."""
    @lru_cache(None)
    def solve(left, counts):
        odds = 1.
        for r, count in zip(RELIABILITY, counts):
            odds *= (r/(1-r)) ** count
        prob = odds / (1+odds)
        if left == 0:
            return max(prob, 1-prob)
        skip = solve(left-1, counts)
        value = 0.
        for ch, r in enumerate(RELIABILITY):
            pos = prob*r + (1-prob)*(1-r)
            def branch(direction):
                nxt = list(counts)
                nxt[ch] += direction
                return solve(left-1, tuple(nxt))
            gain = pos*branch(1) + (1-pos)*branch(-1) - skip
            # E[(gain - price)+] for a uniform price.
            value += skip + (max(0., gain-task.low)**2 - max(0., gain-task.high)**2)/(2*(task.high-task.low))
        return value/len(RELIABILITY)
    # Binary feedback in round one determines the answer in round two.
    return (solve(task.offers, (0,)*len(RELIABILITY)) + 1)/2


def generate(task, batch, gen):
    k, m = task.keys, task.offers
    opts = dict(device="cuda", generator=gen)
    vectors = F.normalize(torch.randn(batch, k, 16, **opts), dim=-1)
    target = torch.randint(2, (batch, k), **opts).float()*2-1
    offer_index = torch.rand(2, batch, k*m, **opts).argsort(-1) % k
    quiz_index = torch.rand(2, batch, k, **opts).argsort(-1)
    index = torch.cat((offer_index, quiz_index), -1).transpose(1, 2).flatten(0, 1)
    shape = index.shape
    lane = torch.arange(batch, device="cuda")
    key = vectors[lane, index]
    truth = target[lane, index]
    flag = ((torch.arange(shape[0], device="cuda") % (k*(m+1))) < k*m).unsqueeze(1).expand(shape)
    channel = torch.randint(4, shape, **opts)*flag
    price = (task.low + (task.high-task.low)*torch.rand(shape, **opts))*flag
    rates = torch.tensor(RELIABILITY, device="cuda")
    correct = torch.rand(shape, **opts) < rates[channel]
    sign = torch.where(correct, truth, -truth)
    return key, channel, price, flag.float(), sign, truth


def interact(agent, data, training=False, ablation=""):
    key, channel, price, flag, sign, truth = data
    agent.reset(key.size(1), training)
    actions = []
    for x, ch, cost, offer, cue, target in zip(*(v.unbind() for v in data)):
        action = agent.act(x, ch, cost, offer).detach().clone()
        if action.shape != offer.shape or not action.is_cuda or action.dtype != torch.float32:
            raise ValueError("expected float32 CUDA vector of binary actions")
        actions.append(action)
        feedback = (2*action-1 == target).float()
        reveal = cue*offer*action
        if ablation == "blind":
            reveal = torch.zeros_like(reveal)
        if ablation == "no_quiz_feedback":
            feedback = torch.full_like(feedback, .5)
        reward = (1-offer)*feedback - cost*action
        agent.observe(reveal, reward)
    agent.finish()
    a = torch.stack(actions).unflatten(0, (2, -1))
    quiz = 1-flag.unflatten(0, (2, -1))
    correct = (2*a-1 == truth.unflatten(0, (2, -1))).float()
    count = quiz.sum(1)
    accuracy = (correct*quiz).sum(1)/count
    expense = (price.unflatten(0, (2, -1))*a).sum(1)/count
    purchases = (a*(1-quiz)).sum(1)/count
    invalid = ((a != 0) & (a != 1)).any()
    return torch.stack(((accuracy-expense).mean(0), *accuracy, *expense, *purchases)), invalid


def summarize(scores):
    labels = ("net", "accuracy1", "accuracy2", "cost1", "cost2", "buys1", "buys2")
    result = dict(zip(labels, scores.mean(1).tolist()))
    result["se"] = (scores[0].std()/scores.size(1)**.5).item()
    return result


def compete(name, root):
    torch.manual_seed(1)
    generator = torch.Generator(device="cuda").manual_seed(1)
    # The world RNG is independent of all candidate actions and training draws.
    tests = {key: generate(task, EVAL, generator) for key, task in TASKS.items()}
    if name == "frozen":
        from .discovery import Discovery
        agent = Discovery(frozen=True)
    else:
        agent = import_module("scripts.write_arena."+name).make_agent()
    probes = {}
    if hasattr(agent, "probe"):
        probes["initial"] = agent.probe(tests["standard"][0][0, :, None])
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with SummaryWriter(str(folder)) as writer:
        for step in range(UPDATES):
            outcomes, invalid = interact(agent, generate(TASKS["standard"], BATCH, generator), True)
            if invalid.item():
                raise ValueError("nonbinary action")
            if (step + 1) % 32 == 0:
                info = summarize(outcomes)
                print(name, step+1, round(info["net"], 5), round(time.perf_counter()-start, 2), flush=True)
                for label, value in info.items():
                    writer.add_scalar("train/"+label, value, step+1)
        report = {"train_s": time.perf_counter()-start, "name": name, "scores": {}}
        if hasattr(agent, "probe"):
            probes["trained"] = agent.probe(tests["standard"][0][0, :, None])
            report["address"] = probes
        saved = {}
        state = torch.cuda.get_rng_state()
        with torch.no_grad():
            for label in (*tests, "blind", "no_quiz_feedback"):
                torch.cuda.set_rng_state(state)
                dataset = tests.get(label, tests["standard"])
                result, invalid = interact(agent, dataset, False, label)
                if invalid.item():
                    raise ValueError("nonbinary action")
                report["scores"][label] = summarize(result)
                saved[label] = result.cpu()
                writer.add_scalar("evaluation/"+label, report["scores"][label]["net"], UPDATES)
        if name in ("counterfactual", "hybrid"):
            from .myopic import remove_premium
            report["without_wait"] = {}
            with torch.no_grad(), agent.option.register_forward_hook(remove_premium):
                for label, dataset in tests.items():
                    result, invalid = interact(agent, dataset)
                    if invalid.item():
                        raise ValueError("nonbinary action")
                    saved["myopic_" + label] = result.cpu()
                    report["without_wait"][label] = summarize(result)
        report["recall"] = {}
        for gap in (0, 128):
            score = recall(agent, tests["standard"], gap)
            report["recall"][gap] = score
            writer.add_scalar(f"recall/{gap}", score, UPDATES)
    report["mean"] = sum(report["scores"][s]["net"] for s in TASKS)/len(TASKS)
    (folder/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    torch.save(saved, folder/"paired.pt")
    print(name, report["mean"], str(folder), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("entries", nargs="+", choices=NAMES)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    print("oracle", {name: oracle(task) for name, task in TASKS.items()}, flush=True)
    for entry in args.entries:
        compete(entry, Path("runs") / f"Toy__write_arena_{entry}__1__{int(time.time())}")
