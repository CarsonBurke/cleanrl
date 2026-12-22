"""Tune qsd_fast_ens's critic/encoder Triton kernels on the local GPU (sm_120 RTX 5090).

Modes
  sweep : per-kernel CUDA-graph timing (32 launches per graph) over launch configs, interleaved rounds.
  joint : A/B the full captured joint block graph (32 critic + 32 encoder updates) between trainers.
  parity: one critic + one encoder step from identical state, reference (frozen v7) vs candidate module.

Kernels are launched from a namespace (`ns`) so a candidate module's local kernel copies are timed with the
same launch code. All timings are CUDA-event medians over interleaved rounds (the GPU is shared).
"""
import argparse
import importlib.util
import itertools
import statistics
import sys
import types
from pathlib import Path

import torch
import triton

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import _recompute_block_sums_kernel  # noqa: E402
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env  # noqa: E402
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

DEVICE = torch.device("cuda")
V7 = ROOT / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_v7.py"
SPEED = ROOT / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_speed_v1.py"
DEFAULT = dict(num_warps=4, num_stages=3)  # Triton's CUDA defaults


def load(path: Path):
    spec = importlib.util.spec_from_file_location(f"cleanrl.{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_args(mod):
    return mod._base_validate_args(mod.Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="tune_critic_kernels", total_timesteps=8000000, seed=1,
        env_threads=2, compile=False, actor_width=256, num_steps=512, history_span=8, history_decay=0.7071,
        critic_updates_per_rollout=2048,
    ))


def make_trainer(mod, envs, seed=1):
    args = make_args(mod)
    torch.manual_seed(seed)
    agent = mod.FastEnsAgent(envs, args).to(DEVICE)
    buf = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, DEVICE)
    buf.size = buf.capacity
    buf.last.fill_(buf.capacity - 1)
    t = mod.FastEnsCriticV1(agent, buf, args, DEVICE)
    g = torch.Generator(device=DEVICE).manual_seed(seed + 7)
    with torch.no_grad():
        pr = 1e-4 + 1e-2 * torch.rand(buf.capacity, device=DEVICE, generator=g)
        buf.raw_priority.copy_(pr)
        buf.recency_weight.fill_(0.85)
        buf.eff_priority.copy_(pr * 0.85)
        t.cached_sa_emb.copy_(torch.randn(t.cached_sa_emb.shape, device=DEVICE, generator=g).bfloat16())
        t.cached_sa_emb[:, t.s_dim : t.sa_dim].uniform_(-1, 1, generator=g)
        t.cached_oano.copy_(torch.randn(t.cached_oano.shape, device=DEVICE, generator=g).bfloat16())
        t.cached_targets.copy_(torch.randn(t.cached_targets.shape, device=DEVICE, generator=g) * 10.0)
        x = t.cached_sa_emb[:, : t.sa_dim].float()
        t.cached_prior.copy_(agent.critic.prior(x[:, : t.s_dim], x[:, t.s_dim :]))
        agent.critic.td_ms.fill_(4.0)
    _recompute_block_sums_kernel[(t.n_blocks,)](buf.eff_priority, t.block_sums, BLOCK=256)
    t.cache_generation = 1  # keep these caches: capture() must not refresh them from the empty buffer
    torch.manual_seed(seed + 11)
    t._prepare_enc_segment()
    return t


# ----------------------------------------------------------------------------------------------- launches
def cfg_of(cfg, name):
    c = dict(DEFAULT)
    c.update(cfg.get(name, {}))
    return c


def launch(t, ns, cfg, name, step_off=1, log_loss=False):
    c, oc, e, oe = t.agent.critic, t.critic_opt, t.agent.encoder, t.encoder_opt
    K = t.heads
    kc = cfg_of(cfg, name)
    if name == "sample":
        ns._sample_block_tree_kernel[(256,)](
            t.buffer.eff_priority, t.block_sums, t._u, t.last_scalar, t.crit_idx, N_BLK=t.n_blocks, BLK_SZ=256, **kc)
    elif name == "crit_fwd":
        bb = kc.pop("BLOCK_B", 16)
        ns._ens_critic_fwd_fused_kernel[(K, 256 // bb)](
            t.cached_sa_emb, t.crit_idx, t.cached_targets, t.cached_prior, c.td_ms,
            c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
            t.sa_s, t.p0_s, t.d0i_s, t.h0_s, t.in1_s, t.p1_s, t.h1_s, t.p2_s, t.h2_s,
            t.dpred_s, t.td_s, t.pred_s, t.tgt_s,
            1.0 / 256.0, float(t.args.min_priority), float(c.prior_coef),
            SA_DIM=t.sa_dim, SA_EMB_DIM=t.sa_emb_dim, BLOCK_B=bb, NH=K, HAS_PRIOR=bool(c.prior_coef), **kc)
    elif name == "crit_bwd":
        bb = kc.pop("BLOCK_B", 16)
        ns._critic_bwd_dx_fused_kernel[(K, 256 // bb)](
            c.q1_w, c.q2_w, c.q3_w, t.p0_s, t.d0i_s, t.h0_s, t.p1_s, t.h1_s, t.p2_s, t.h2_s, t.dpred_s,
            t.dp2_s, t.dp1_s, t.dp0_s, BLOCK_B=bb, **kc)
    elif name == "crit_dw":
        om = oc.offsets
        h0 = (t.h0_s,) if "h0_ptr" in ns._critic_dw_adam_fused_kernel.arg_names else ()
        ns._critic_dw_adam_fused_kernel[(K, 72)](
            t.sa_s, t.in1_s, *h0, t.h1_s, t.h2_s, t.dp0_s, t.dp1_s, t.dp2_s, t.dpred_s,
            oc.master, oc.shadow, oc.m, oc.v, oc.step_t, step_off, oc.lr, oc.beta1, oc.beta2, oc.eps,
            OFF_Q0W=om["q0_w"], OFF_Q0B=om["q0_b"], OFF_Q1W=om["q1_w"], OFF_Q1B=om["q1_b"],
            OFF_Q2W=om["q2_w"], OFF_Q2B=om["q2_b"], OFF_Q3W=om["q3_w"], OFF_Q3B=om["q3_b"],
            SA_DIM=t.sa_dim, **kc)
    elif name == "enc_zs":
        bb = kc.pop("BLOCK_B", 16)
        ns._enc_zs_fwd_fused_kernel[(2 * (256 // bb),)](
            t.cached_oano, t.enc_seg_idx, t.enc_cursor,
            e.zs1.weight, e.zs1.bias, e.zs2.weight, e.zs2.bias, e.zs3.weight, e.zs3.bias,
            t.obs_s, t.ep1_s, t.eh1_s, t.ep2_s, t.eh2_s, t.ep3_s, t.edinv_s, t.ezso_s, t.ezain_s, t.ezsn_s,
            STEP_OFF=step_off - 1, S_DIM=t.s_dim, A_DIM=t.a_dim, OANO_DIM=t.oano_dim, ZSA_IN_DIM=t.zsa_in_dim,
            BLOCK_B=bb, **kc)
    elif name == "enc_zsa":
        bb = kc.pop("BLOCK_B", 16)
        ns._enc_zsa_fwd_fused_kernel[(256 // bb,)](
            t.ezain_s, t.ezsn_s, e.zsa1.weight, e.zsa1.bias, e.zsa2.weight, e.zsa2.bias, e.zsa3.weight, e.zsa3.bias,
            t.ezp1_s, t.ezh1_s, t.ezp2_s, t.ezh2_s, t.edpred_s, t.enc_loss_acc,
            LOG_LOSS=log_loss, A_DIM=t.a_dim, ZSA_IN_DIM=t.zsa_in_dim, BLOCK_B=bb, **kc)
    elif name == "enc_bwd":
        bb = kc.pop("BLOCK_B", 16)
        ns._enc_bwd_dx_fused_kernel[(256 // bb,)](
            e.zsa3.weight, e.zsa2.weight, e.zsa1.weight, e.zs3.weight, e.zs2.weight,
            t.ezp2_s, t.ezh2_s, t.ezp1_s, t.ezh1_s, t.ep3_s, t.edinv_s, t.ezso_s, t.ep2_s, t.eh2_s, t.ep1_s, t.eh1_s,
            t.edpred_s, t.edzp2_s, t.edzp1_s, t.edp3_s, t.edp2_s, t.edp1_s, ZSA_IN_DIM=t.zsa_in_dim, BLOCK_B=bb, **kc)
    elif name == "enc_dw":
        om = oe.offsets
        ns._enc_dw_adam_fused_kernel[(88,)](
            t.obs_s, t.eh1_s, t.eh2_s, t.ezain_s, t.ezh1_s, t.ezh2_s,
            t.edp1_s, t.edp2_s, t.edp3_s, t.edzp1_s, t.edzp2_s, t.edpred_s,
            oe.master, oe.shadow, oe.m, oe.v, oe.step_t, step_off, oe.lr, oe.beta1, oe.beta2, oe.eps,
            OFF_ZS1W=om["zs1.weight"], OFF_ZS1B=om["zs1.bias"], OFF_ZS2W=om["zs2.weight"], OFF_ZS2B=om["zs2.bias"],
            OFF_ZS3W=om["zs3.weight"], OFF_ZS3B=om["zs3.bias"], OFF_ZSA1W=om["zsa1.weight"], OFF_ZSA1B=om["zsa1.bias"],
            OFF_ZSA2W=om["zsa2.weight"], OFF_ZSA2B=om["zsa2.bias"], OFF_ZSA3W=om["zsa3.weight"], OFF_ZSA3B=om["zsa3.bias"],
            S_DIM=t.s_dim, ZSA_IN_DIM=t.zsa_in_dim, **kc)
    else:
        raise KeyError(name)


CRIT = ("sample", "crit_fwd", "crit_bwd", "crit_dw")
ENC = ("enc_zs", "enc_zsa", "enc_bwd", "enc_dw")


def patch_steps(t, mod, ns, cfg, chains=("crit", "enc")):
    """Route the trainer's captured steps through `launch` (kernels from `ns`, configs from `cfg`)."""
    t._u = torch.empty(256, device=DEVICE)

    def crit(self, step_off, *, log_metrics):
        if "crit" not in chains:
            return
        self._u.copy_(torch.rand(256, device=self.device))
        launch(self, ns, cfg, "sample", step_off)
        for n in CRIT[1:]:
            launch(self, ns, cfg, n, step_off)
        K = self.heads
        mod._ens_update_priorities_kernel[(256 // mod.PRIORITY_ROWS,)](
            self.crit_idx, self.td_s, self.tgt_s, self.raw_i32, self.eff_i32, self.buffer.recency_weight,
            self.block_sums, self.running_min, self.running_max, self.agent.critic.td_ms,
            float(self.args.min_priority), float(self.args.lap_alpha), 1.0 - float(self.args.td_rms_decay),
            B=256, NH=K, NHP=triton.next_power_of_2(K), ROWS=mod.PRIORITY_ROWS, num_warps=mod.PRIORITY_WARPS)
        if log_metrics:
            self.log_crit_fn()

    def enc(self, step_off, *, log_loss):
        if "enc" not in chains:
            return
        for n in ENC:
            launch(self, ns, cfg, n, step_off, log_loss=log_loss)

    t._crit_step_5k = types.MethodType(crit, t)
    t._enc_step_4k = types.MethodType(enc, t)


# ----------------------------------------------------------------------------------------------- timing
def time_graph(g, pre=None):
    if pre is not None:
        pre()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    g.replay()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1e3  # us


def kernel_graph(t, ns, cfg, name, reps=32):
    t._u = getattr(t, "_u", torch.rand(256, device=DEVICE))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            launch(t, ns, cfg, name)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            launch(t, ns, cfg, name)
    return g


def candidates(name, wide):
    warps = (2, 4, 8) if not wide else (1, 2, 4, 8, 16)
    stages = (1, 2, 3) if not wide else (1, 2, 3, 4)
    bbs = {"crit_fwd": (16, 32), "crit_bwd": (16, 32), "enc_zsa": (16, 32), "enc_bwd": (16, 32)}.get(name, (None,))
    out = []
    for w, s, bb in itertools.product(warps, stages, bbs):
        c = dict(num_warps=w, num_stages=s)
        if bb is not None:
            c["BLOCK_B"] = bb
        out.append(c)
    return out


def sweep(t, nss, names, rounds, wide):
    """nss: [(label, namespace)]; every namespace's kernel is swept over the candidate launch configs."""
    reps = 32
    for name in names:
        graphs = []
        for label, ns in nss:
            for c in candidates(name, wide):
                try:
                    graphs.append((label, c, kernel_graph(t, ns, {name: c}, name, reps)))
                except Exception as ex:  # noqa: BLE001 (resource limits on some configs)
                    print(f"  {label} {name} {c}: FAIL {type(ex).__name__}: {str(ex)[:120]}")
        times = {i: [] for i in range(len(graphs))}
        reset = (lambda: t.enc_cursor.zero_()) if name.startswith("enc") else None
        for _ in range(rounds):
            for i, (_, _, g) in enumerate(graphs):
                times[i].append(time_graph(g, reset) / reps)
        rows = sorted(((statistics.median(v), graphs[i][0], graphs[i][1], statistics.quantiles(v, n=10)[0])
                       for i, v in times.items()), key=lambda r: r[0])
        print(f"{name}:")
        for label, _ in nss:
            best = [r for r in rows if r[1] == label][:4]
            for m, lab, c, q in best:
                print(f"   {m:7.2f} us (p10 {q:.2f})  {lab:6s} {c}")
        sys.stdout.flush()
        del graphs
        torch.cuda.synchronize()


def capture_with_priority(t, which):
    """Capture with high-priority streams: `enc` = the encoder fork stream, `crit` = the capture (critic) stream."""
    if "enc" in which:
        t.enc_stream = torch.cuda.Stream(device=DEVICE, priority=-1)
    real = torch.cuda.Stream
    if "crit" in which:
        def high(*args, **kw):
            if "stream_id" not in kw:
                kw["priority"] = -1
            return real(*args, **kw)
        torch.cuda.Stream = high
    try:
        t.capture()
    finally:
        torch.cuda.Stream = real


def joint(trainers, rounds):
    for t in trainers:
        if getattr(t, "_prio", ""):
            capture_with_priority(t, t._prio)
        else:
            t.capture()
    torch.cuda.synchronize()
    times = [[] for _ in trainers]
    for _ in range(rounds):
        for i, t in enumerate(trainers):
            times[i].append(time_graph(t.joint_block_graph, t.enc_cursor.zero_) / t.args.critic_graph_block_size)
    return [statistics.median(v) for v in times], [(min(v), statistics.quantiles(v, n=10)[0]) for v in times]


def parse_cfg(s):
    return eval(s) if s else {}  # trusted local CLI input (dict literal)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("sweep", "joint"), default="sweep")
    p.add_argument("--names", default=",".join(CRIT[1:] + ENC))
    p.add_argument("--rounds", type=int, default=200)
    p.add_argument("--wide", action="store_true")
    p.add_argument("--module", default=str(SPEED), help="candidate module (kernels namespace)")
    p.add_argument("--cfg", default="", help="dict literal of per-kernel launch configs for the candidate")
    p.add_argument("--native", action="store_true", help="joint: also time the candidate's own unpatched steps")
    p.add_argument("--variant", default="", help="sweep/joint: kernels from a generated source variant (gen_variants)")
    p.add_argument("--kernels-file", default="", help="sweep: also time kernels defined in this file")
    p.add_argument("--chains", action="store_true", help="joint: also time each chain alone")
    p.add_argument("--prio", default="", help="joint: comma list of enc|crit|enc+crit high-priority captures")
    p.add_argument("--no-ref", action="store_true", help="joint: skip the v7 reference")
    a = p.parse_args()
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), "triton", triton.__version__)
    ref = load(V7)
    cand = load(Path(a.module))
    envs = make_training_env(make_args(ref), "tune_critic_kernels")
    ns = cand
    if a.kernels_file:
        over = load(Path(a.kernels_file))
        ns = types.SimpleNamespace(**{k: getattr(cand, k) for k in dir(cand) if k.endswith("_kernel")})
        for k in dir(over):
            if k.endswith("_kernel") and not k.startswith("__"):
                setattr(ns, k, getattr(over, k))
    if a.variant:
        from benchmarks.qsd_speed_v1.gen_variants import generate
        out = Path(__file__).with_name(f"_variant_{a.variant}.py")
        generate(cand, a.variant, out)
        ns = load(out)
    if a.mode == "sweep":
        t = make_trainer(cand, envs)
        nss = [("cand", cand)]
        if a.kernels_file or a.variant:
            nss.append((a.variant or "file", ns))
        sweep(t, nss, a.names.split(","), a.rounds, a.wide)
    else:
        tA = make_trainer(ref, envs)
        tB = make_trainer(cand, envs)
        patch_steps(tB, cand, ref, {})
        trainers, labels = [tA, tB], ["v7 native", "cand + v7 kernels/default launches (baseline)"]
        if a.cfg or a.variant or a.kernels_file:
            tP = make_trainer(cand, envs)
            patch_steps(tP, cand, ns, parse_cfg(a.cfg))
            trainers.append(tP)
            labels.append(f"cand patched variant={a.variant} file={a.kernels_file} cfg={a.cfg}")
        if a.chains:
            for ch in ("crit", "enc"):
                for nsx, cfgx, tag in ((ns, parse_cfg(a.cfg) or getattr(ns, "CRITIC_KERNEL_LAUNCH", {}), "tuned"), (ref, {}, "base")):
                    tC = make_trainer(cand, envs)
                    patch_steps(tC, cand, nsx, cfgx, chains=(ch,))
                    trainers.append(tC)
                    labels.append(f"{tag} {ch}-chain only")
        for which in filter(None, a.prio.split(",")):
            tQ = make_trainer(cand, envs)
            tQ._prio = which
            trainers.append(tQ)
            labels.append(f"cand native, high-priority {which} stream")
        if a.no_ref:
            trainers, labels = trainers[1:], labels[1:]
        if a.native:
            trainers.append(make_trainer(cand, envs))
            labels.append("cand native")
        meds, qs = joint(trainers, a.rounds)
        for lab, m, q in zip(labels, meds, qs):
            print(f"joint per-update median {m:7.1f} us  min {q[0]:.1f}  p10 {q[1]:.1f}  {lab}")
    envs.close()


if __name__ == "__main__":
    main()
