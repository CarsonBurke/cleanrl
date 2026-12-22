"""Phase attribution for the qsd_bayes_trust trainers (v4 twin, v7, v8).

Wraps trainer methods with CUDA-synchronized timers (inclusive and exclusive ms),
counts CUDA graph replays per graph, and reports dynamo recompiles. Iterations
before --skip are discarded (compile, capture, SOCP warmup). Timing only.

  .venv/bin/python scripts/profile_qsd_bayes_trust.py MODULE --skip 4 -- <trainer args>
"""
import argparse
import collections
import importlib
import json
import sys
import time

import torch

STATS = collections.defaultdict(lambda: [0.0, 0.0, 0])  # inclusive_s, exclusive_s, calls
STACK = []
REPLAYS = collections.Counter()
PHASES = collections.defaultdict(float)
STATE = {"iteration": 0, "skip": 0}
SYNC = torch.cuda.synchronize


def timed(label, fn):
    def wrapper(*args, **kwargs):
        SYNC()
        start = time.perf_counter()
        STACK.append([label, 0.0])
        try:
            return fn(*args, **kwargs)
        finally:
            SYNC()
            elapsed = time.perf_counter() - start
            _, child = STACK.pop()
            if STACK:
                STACK[-1][1] += elapsed
            entry = STATS[label]
            entry[0] += elapsed
            entry[1] += elapsed - child
            entry[2] += 1

    wrapper.__wrapped__ = fn
    return wrapper


def patch(owner, name, label):
    if owner is None or name not in vars(owner):
        return False
    setattr(owner, name, timed(label, vars(owner)[name]))
    return True


def timed_iterable(label, factory):
    def wrapper(*args, **kwargs):
        def generate():
            SYNC()
            start = time.perf_counter()
            STACK.append([label, 0.0])
            try:
                yield from factory(*args, **kwargs)
            finally:
                SYNC()
                elapsed = time.perf_counter() - start
                _, child = STACK.pop()
                if STACK:
                    STACK[-1][1] += elapsed
                entry = STATS[label]
                entry[0] += elapsed
                entry[1] += elapsed - child
                entry[2] += 1

        return generate()

    return wrapper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("module")
    parser.add_argument("--skip", type=int, default=4)
    parser.add_argument("--out", default=None)
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    options = parser.parse_args(argv[:split])
    options.rest = argv[split + 1:]
    STATE["skip"] = options.skip
    module = importlib.import_module(options.module)
    hist1 = importlib.import_module("cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1")
    timing = importlib.import_module("cleanrl.shared.timing")

    replay = torch.cuda.CUDAGraph.replay

    def counted(graph):
        REPLAYS[id(graph)] += 1
        return replay(graph)

    torch.cuda.CUDAGraph.replay = counted

    base_actor = hist1.HistoryActorTrainer
    base_critic = hist1.HistoryCriticTrainer
    critic_classes = [getattr(module, n) for n in ("EnsembleCriticTrainer", "BayesCriticTrainer", "RankOptionTrainer") if hasattr(module, n)]
    actor_classes = [getattr(module, n) for n in ("EnsembleActorTrainer", "BayesTrustActorTrainer") if hasattr(module, n)]
    for cls in [base_critic, *critic_classes]:
        patch(cls, "train_segment", "critic.train_segment")
        patch(cls, "refresh_feature_cache", "critic.refresh_feature_cache")
        patch(cls, "hard_update", "critic.hard_update")
        patch(cls, "capture", "critic.capture")
    if hasattr(module, "EpinetTrainer"):
        patch(module.EpinetTrainer, "train", "epinet.train")
    for cls in [base_actor, *actor_classes]:
        patch(cls, "train_rollout", "actor.train_rollout")
        patch(cls, "load_rollout", "actor.load_rollout")
        patch(cls, "_distill_switch", "actor.distill_switch")
        patch(cls, "_candidate_kl", "actor.candidate_kl")
        patch(cls, "expected_q_gain", "actor.expected_q_gain")
        patch(cls, "paired_stats", "actor.paired_stats")
        patch(cls, "capture", "actor.capture")
        patch(cls, "_accumulate_gradient", "actor.gradient_loop")
    patch(base_actor, "solve", "actor.cg_solve")
    for cls in actor_classes:
        patch(cls, "solve", "actor.socp_solve")
        patch(cls, "set_rollout_context", "actor.set_rollout_context")
    distill = importlib.import_module("cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2").PolyakDistillActorTrainer
    patch(distill, "_distill_switch", "actor.distill_switch")
    for name in ("posterior_metric_blocks", "concentration_vjp", "index_report"):
        if hasattr(module, name):
            setattr(module, name, timed(f"fn.{name}", getattr(module, name)))
    if hasattr(module, "HindsightTrust"):
        patch(module.HindsightTrust, "update", "trust.update")
        patch(module.HindsightTrust, "record", "trust.record")
    hist1.device_minibatches = timed_iterable("actor.gradient_loop", hist1.device_minibatches)

    original_reset = timing.PhaseTimer.reset

    def reset(self):
        STATE["iteration"] += 1
        summary = self.summary()
        if STATE["iteration"] == STATE["skip"]:
            STATS.clear()
            REPLAYS.clear()
            PHASES.clear()
            STATE["t0"] = time.perf_counter()
        elif STATE["iteration"] > STATE["skip"]:
            for phase, value in summary.items():
                PHASES[phase] += value["total_s"]
        return original_reset(self)

    timing.PhaseTimer.reset = reset

    sys.argv = [module.__file__, *options.rest]
    try:
        module.main()
    finally:
        SYNC()
        measured = STATE["iteration"] - STATE["skip"]
        wall = time.perf_counter() - STATE.get("t0", time.perf_counter())
        report = {
            "module": options.module,
            "iterations_measured": measured,
            "wall_ms_per_iter": 1e3 * wall / max(measured, 1),
            "phases_ms_per_iter": {k: 1e3 * v / max(measured, 1) for k, v in sorted(PHASES.items())},
            "spans_ms_per_iter": {
                k: {"incl": 1e3 * v[0] / max(measured, 1), "excl": 1e3 * v[1] / max(measured, 1), "calls": v[2] / max(measured, 1)}
                for k, v in sorted(STATS.items(), key=lambda item: -item[1][0])
            },
            "graph_replays_per_iter": sorted((v / max(measured, 1) for v in REPLAYS.values()), reverse=True),
        }
        try:
            from torch._dynamo.utils import counters

            report["dynamo"] = {k: dict(v) for k, v in counters.items() if k in ("stats", "recompiles", "graph_break", "frames")}
        except Exception as error:  # noqa: BLE001
            report["dynamo"] = repr(error)
        text = json.dumps(report, indent=1, default=str)
        print("PROFILE_REPORT_BEGIN\n" + text + "\nPROFILE_REPORT_END", flush=True)
        if options.out:
            with open(options.out, "w") as handle:
                handle.write(text)


if __name__ == "__main__":
    main()
