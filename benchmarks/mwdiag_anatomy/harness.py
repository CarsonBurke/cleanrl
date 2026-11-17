"""Meta-gradient anatomy of meta-writer v9 at real scale (P=16, E=16, T=1024) under a FROZEN rule.

Drives v9's own main() with three substitutions, so the population loop, critic, credit, write path and
history bookkeeping are v9's code:
- meta_learning_rate=0: Adam steps with lr 0, the rule never moves, so gradient statistics are stationary;
- LifetimeSchedule without stagger and lifetime_steps=8M: every slot ages together from 0 with no resets,
  so each sampled iteration holds 16 independent agents at one lifetime age;
- agent_meta_gradient is wrapped: on sampled iterations it calls v9's own agent_meta_gradient on the newest
  K writes for K in {1,2,4,8,16} (history kept by unroll=16), each from the stored state, exactly as v9 at
  unroll K. (A single long unroll split by snapshot does NOT reproduce the short-K gradients: run t1 showed
  cos down to -0.99 once the chain exceeds 4, which is itself a sensitivity finding.) Every --probe-every
  iterations each K-gradient is recomputed once identically and once from a start state perturbed by
  --perturb (relative), measuring float-level determinism and sensitivity.
It returns a zero gradient to main (lr 0 anyway). Unit vectors go to fp16 .npy under --dump (large),
compact per-(iteration, agent, K) stats to --out (.npz).
"""
import argparse
import importlib.util
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "meta_writer_v9", REPO / "cleanrl/meta_writer/ppo_continuous_action_meta_writer_v9.py")
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)

KS = (1, 2, 4, 8, 16)
COMPONENTS = ("reader", "credit", "local_rules", "row_optimizer")


class NoStagger(MW.LifetimeSchedule):
    def __init__(self, num_slots, lifetime_steps, steps_per_iteration, warmup, stagger):
        super().__init__(num_slots, lifetime_steps, steps_per_iteration, warmup, stagger=False)


def steps_from_age(age):
    return float(math.expm1(float(age) * MW.AGE_NORM) * MW.AGE_SCALE_STEPS)


class Recorder:
    def __init__(self, opts):
        self.opts = opts
        self.dump = Path(opts.dump)
        self.dump.mkdir(parents=True, exist_ok=True)
        self.iteration = 2  # incremented on each new data_now: main iteration 3 is the first with a chain
        self.data_id = None
        self.rows = []      # per (iteration, agent) compact records
        self.buffer = None  # (P, len(KS), D) fp16 units of the current iteration
        self.layout_ready = False
        self.timing = []
        self.validation = []

    def setup(self, meta, names):
        params = dict(meta.named_parameters())
        sizes = [params[n].numel() for n in names]
        self.D = sum(sizes)
        comp = np.concatenate([[COMPONENTS.index(MW.rule_component(n))] * s for n, s in zip(names, sizes)])
        self.comp = torch.as_tensor(comp, device="cuda")
        offsets = np.cumsum([0] + sizes)
        key = {n.replace("_orig_mod.", ""): (int(offsets[i]), int(offsets[i + 1])) for i, n in enumerate(names)}
        self.controls = [key["rows.controls.weight"], key["rows.controls.bias"]]
        meta_info = {"names": [n.replace("_orig_mod.", "") for n in names], "sizes": sizes, "D": self.D,
                     "components": COMPONENTS, "Ks": KS}
        (self.dump / "layout.json").write_text(json.dumps(meta_info))
        np.save(self.dump / "component_index.npy", comp.astype(np.int8))
        self.layout_ready = True

    def flush(self):
        if self.rows:
            self.save(self.out)
        if self.buffer is not None:
            np.save(self.dump / f"units_{self.iteration:04d}.npy", self.buffer)
            self.buffer = None

    def sampled(self):
        o = self.opts
        if o.windows:
            return any(int(w.split("-")[0]) <= self.iteration <= int(w.split("-")[1]) for w in o.windows.split(","))
        return o.sample_from <= self.iteration <= o.sample_to and (self.iteration - o.sample_from) % o.stride == 0

    def __call__(self, meta, entries, agent, noise_now, data_now, num_envs, checkpoint_unroll=False):
        if id(data_now) != self.data_id:
            self.flush()
            self.data_id = id(data_now)
            self.iteration += 1
            if self.sampled() and self.timing:
                print(f"[anatomy] iteration {self.iteration} last={self.timing[-1]:.2f}s "
                      f"maxmem={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB", flush=True)
        if not self.sampled():
            return torch.zeros((), device="cuda"), torch.zeros((), device="cuda"), self.zeros(meta, entries)
        started = time.perf_counter()
        names = list(entries[0].rule)
        if not self.layout_ready:
            self.setup(meta, names)
        n = len(entries)
        now = MW.agent_data(data_now, agent, num_envs)
        probe = self.opts.probe_every and self.iteration % self.opts.probe_every == 0
        grads, errors, losses = {}, {}, {}
        for K in KS:
            if K <= n:  # v9's own gradient at unroll K: the newest K writes from the stored state
                losses[K], errors[K], grads[K] = self.original(meta, entries[-K:], agent, noise_now, data_now,
                                                               num_envs, checkpoint_unroll=K > 4)
                if probe:
                    self.probe(meta, entries[-K:], agent, noise_now, data_now, num_envs, K, grads[K])
        if self.buffer is None:
            self.buffer = np.zeros((16, len(KS), self.D), dtype=np.float16)
        record = {"iteration": self.iteration, "agent": agent, "steps": steps_from_age(now["lifetime_age"][0]),
                  "chain": n, "loss": float(losses[min(4, n) if min(4, n) in losses else 1])}
        norm, comp_norm, err, ctrl = [], [], [], []
        scale = math.sqrt(self.D)
        for i, K in enumerate(KS):
            if K > n:
                norm.append(np.nan), comp_norm.append([np.nan] * 4), err.append(np.nan)
                ctrl.append(np.full(260, np.nan, dtype=np.float32))
                continue
            g = grads[K]
            total = g.norm()
            norm.append(float(total))
            comp_norm.append(torch.zeros(4, device="cuda").index_add_(0, self.comp, g.square()).sqrt().tolist())
            err.append(float(errors[K]))
            ctrl.append(torch.cat([g[a:b] for a, b in self.controls]).cpu().numpy())
            self.buffer[agent, i] = (g / total.clamp_min(1e-30) * scale).half().cpu().numpy()
        record.update(norm=np.array(norm), comp_norm=np.array(comp_norm), error=np.array(err),
                      controls=np.stack(ctrl))
        self.rows.append(record)
        torch.cuda.synchronize()
        self.timing.append(time.perf_counter() - started)
        record["seconds"] = self.timing[-1]
        k = max(K for K in grads if K <= 4)
        return losses[k], errors[k], torch.zeros(self.D, device="cuda")

    def comp_cos(self, a, b):
        dot = torch.zeros(4, device="cuda").index_add_(0, self.comp, a * b)
        na = torch.zeros(4, device="cuda").index_add_(0, self.comp, a * a).sqrt()
        nb = torch.zeros(4, device="cuda").index_add_(0, self.comp, b * b).sqrt()
        return (dot / (na * nb + 1e-30)).tolist()

    def probe(self, meta, chain, agent, noise_now, data_now, num_envs, K, g):
        """Sensitivity of v9's K-gradient: an identical repeat call, and the start state perturbed by 1e-6."""
        rep = self.original(meta, chain, agent, noise_now, data_now, num_envs, checkpoint_unroll=K > 4)[2]
        for eps in self.opts.perturb:
            gen = torch.Generator(device="cuda").manual_seed(self.iteration * 100 + agent)
            prev = {name: (v * (1 + eps * torch.randn(v.shape, device="cuda", generator=gen))
                           if v.is_floating_point() else v) for name, v in chain[0].previous.items()}
            pert_chain = [chain[0]._replace(previous=prev)] + list(chain[1:])
            _, perr, pg = self.original(meta, pert_chain, agent, noise_now, data_now, num_envs,
                                        checkpoint_unroll=K > 4)
            self.validation.append({"iteration": self.iteration, "agent": agent, "K": K, "eps": eps,
                                    "repeat_cos": float(torch.cosine_similarity(rep, g, dim=0)),
                                    "perturb_cos": float(torch.cosine_similarity(pg, g, dim=0)),
                                    "perturb_norm_ratio": float(pg.norm() / g.norm()),
                                    "perturb_error": float(perr), "perturb_comp_cos": self.comp_cos(pg, g)})

    def zeros(self, meta, entries):
        return torch.cat([torch.zeros_like(v).reshape(-1) for v in entries[0].rule.values()])

    def save(self, out):
        r = self.rows
        np.savez(out, iteration=np.array([x["iteration"] for x in r]), agent=np.array([x["agent"] for x in r]),
                 steps=np.array([x["steps"] for x in r]), chain=np.array([x["chain"] for x in r]),
                 loss=np.array([x["loss"] for x in r]), norm=np.stack([x["norm"] for x in r]),
                 comp_norm=np.stack([x["comp_norm"] for x in r]), error=np.stack([x["error"] for x in r]),
                 controls=np.stack([x["controls"] for x in r]), seconds=np.array([x["seconds"] for x in r]),
                 Ks=np.array(KS))
        Path(str(out).replace(".npz", "_validation.json")).write_text(json.dumps(self.validation, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--iterations", type=int, required=True)
    p.add_argument("--sample-from", type=int, default=3)
    p.add_argument("--sample-to", type=int, default=10**9)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--probe-every", type=int, default=4)
    p.add_argument("--perturb", type=float, nargs="+", default=[1e-6])
    p.add_argument("--windows", default=None, help="comma list of a-b iteration ranges to sample")
    p.add_argument("--dump", default=None)
    p.add_argument("--env-threads", type=int, default=8)
    opts = p.parse_args()
    opts.dump = opts.dump or f"/var/tmp/mwdiag_anatomy/{opts.tag}"
    out = REPO / "benchmarks/mwdiag_anatomy/results" / f"{opts.tag}.npz"
    recorder = Recorder(opts)
    recorder.out = out
    recorder.original = MW.agent_meta_gradient
    MW.LifetimeSchedule = NoStagger
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
    args = MW.Args(exp_name=f"mwdiag_anatomy_{opts.tag}", seed=1, meta_learning_rate=0.0, unroll=16,
                   lifetime_steps=8_000_000, total_timesteps=opts.iterations * 16 * 1024,
                   checkpoint_interval=10**9, overlap_meta=False, env_threads=opts.env_threads)
    MW.agent_meta_gradient = recorder
    started = time.perf_counter()
    try:
        MW.main(args)
    finally:
        recorder.flush()
        t = np.array(recorder.timing)
        print(f"[anatomy] done in {time.perf_counter() - started:.0f}s; per-agent grad {t.mean() if len(t) else 0:.2f}s "
              f"x{len(t)}; maxmem {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB", flush=True)


if __name__ == "__main__":
    main()
