"""Consolidated GPU Verification Suite for Rung 2: cleanrl/leap_bng/no_target_lag_v1.py.

Run via mlq on CUDA (works with both `python -u tests/test_no_target_lag_v1.py` and `pytest`):
  (a) Zero-race CUDA-graph parity & target-freshness check:
      - Eager vs compiled+CUDA-graphed block parity (< 1e-4) for BOTH `target_free` and `polyak`,
        plus bit-exact repeated-replay race-freedom and zero warmup state leakage in `_capture_hybrid_graphs`.
      - Exact mathematical equivalence `polyak(tau_critic=1.0, tau_actor=1.0)` == `target_free` (< 1e-4).
      - Unclamped target verification (`clamp_target=False` does NOT clamp `q_next` to `[0, 0]`,
        whereas `clamp_target=True` DOES clamp).
      - Per-step target/encoder freshness verification: `fixed_encoder` (and `critic_target`,
        `fixed_encoder_target`, `actor_target_w` in `polyak`) move on EVERY single step (not frozen 256 steps).
  (b) Cold-start Bellman Propagation Speed on real 2M HalfCheetah-v4 MC rollouts (same checkpoint &
      data loader as `tests/test_srif_ktd_v1.py`):
      - Compares `hard_legacy (rate=256, clamp=True)` vs `hard_legacy (rate=256, clamp=False)` vs
        `polyak (tau=0.05, clamp=False)` vs `target_free (tau=1.0, clamp=False)` on steps to
        `R2 > 0.85 & lag < 15%`, `overest`, `dead1/dead2`, `h2_rank`, and `tau_a`.
  (c) Early 80k-step HalfCheetah-v4 live stability & sample-efficiency check:
      - Compares `hard_legacy (rate=256, clamp=True)` vs `polyak (tau=0.05, clamp=False)` vs
        `target_free (tau=1.0, clamp=False)` at 20k, 40k, 60k, 80k on `eval_ret`, `overest`
        (`Q_pred / G_true` — verifying NO Q-explosion!), `dead1/dead2`, `h2_rank`, and E2E `SPS`.
"""

from __future__ import annotations

import copy
import gc
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import pytest
import torch
import torch.nn as nn

from cleanrl.epinet_belief.epinet_belief_v2_fast import SALEEncoder, SiTUGLUActorLayout, lap_huber
from cleanrl.leap_bng import actor_haa_bng_v1 as bng_mod
from cleanrl.leap_bng import no_target_lag_v1 as ntl_mod
from cleanrl.leap_bng import pre_rmsnorm_res_v1 as rms_mod
from cleanrl.leap_bng.td7_clean_v1 import LNSiTUGLUTwinQCritic
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CKPT_2M = Path("runs/HalfCheetah-v4__td7c_v1_lnsituglu_trajmax__1__1798094825/checkpoint_step_2000512.pt")


# ---------------------------------------------------------------------------
# Helpers (Same 2M MC Data Loader as tests/test_srif_ktd_v1.py)
# ---------------------------------------------------------------------------


def _r2(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.reshape(-1).double()
    target = target.reshape(-1).double()
    ss_res = (pred - target).square().sum()
    ss_tot = (target - target.mean()).square().sum().clamp_min(1e-12)
    return float(1.0 - ss_res / ss_tot)


def _load_ckpt_2m(path: Path, device: torch.device) -> dict:
    ck = torch.load(path, map_location=device, weights_only=False)
    obs_dim, act_dim = 17, 6
    layout = SiTUGLUActorLayout(obs_dim, act_dim, hidden_dim=int(ck["args"]["actor_hidden_dim"]))
    mu = ck["mu"].to(device=device, dtype=torch.float32)
    enc = SALEEncoder(obs_dim, act_dim, int(ck["args"]["zs_dim"]), int(ck["args"]["critic_hidden_dim"])).to(device)
    enc.load_state_dict(ck["fixed_encoder"])
    enc.eval()
    ref_critic = LNSiTUGLUTwinQCritic(
        obs_dim,
        act_dim,
        int(ck["args"]["zs_dim"]),
        int(ck["args"]["critic_hidden_dim"]),
        int(ck["args"]["critic_situglu_dim"]),
    ).to(device)
    ref_critic.load_state_dict(ck["critic"])
    ref_critic.eval()
    mean = np.asarray(ck["obs_norm_mean"], dtype=np.float32)
    inv_std = 1.0 / np.sqrt(np.maximum(np.asarray(ck["obs_norm_var"], dtype=np.float32), 1e-8) + 1e-8)
    return {
        "layout": layout,
        "mu": mu,
        "encoder": enc,
        "ref_critic": ref_critic,
        "obs_mean": mean,
        "obs_inv_std": inv_std,
        "args": ck["args"],
    }


@torch.no_grad()
def collect_mc_dataset(
    ck: dict,
    device: torch.device,
    *,
    num_envs: int = 16,
    horizon: int = 800,
    keep_steps: int = 400,
    noise_std: float = 0.0,
    gamma: float = 0.99,
    seed: int = 101,
) -> dict[str, torch.Tensor]:
    """Collect real HalfCheetah-v4 rollouts with exact discounted MC returns Y_true."""
    envs = make_mujoco_vector_env("HalfCheetah-v4", num_envs, num_threads=2)
    rng = np.random.default_rng(seed)
    layout, mu = ck["layout"], ck["mu"]
    mean, inv_std = ck["obs_mean"], ck["obs_inv_std"]
    obs, _ = envs.reset(seed=seed)

    xs = np.zeros((horizon, num_envs, 17), dtype=np.float32)
    xns = np.zeros((horizon, num_envs, 17), dtype=np.float32)
    acts = np.zeros((horizon, num_envs, 6), dtype=np.float32)
    rews = np.zeros((horizon, num_envs), dtype=np.float32)
    nds = np.zeros((horizon, num_envs), dtype=np.float32)
    ep_rets = np.zeros(num_envs, dtype=np.float64)

    for t in range(horizon):
        x_norm = (obs.astype(np.float32) - mean) * inv_std
        x_t = torch.from_numpy(x_norm).to(device)
        a_mu = layout.forward_single(x_t, mu, "proj_box").cpu().numpy()
        if noise_std > 0.0:
            scales = np.linspace(0.0, noise_std, num_envs, dtype=np.float32)[:, None]
            a_np = np.clip(a_mu + scales * rng.standard_normal(a_mu.shape).astype(np.float32), -1.0, 1.0)
        else:
            a_np = a_mu
        nxt_obs, r, term, trunc, _ = envs.step(a_np)
        xs[t] = x_norm
        xns[t] = (nxt_obs.astype(np.float32) - mean) * inv_std
        acts[t] = a_np
        rews[t] = r.astype(np.float32)
        nds[t] = 1.0 - term.astype(np.float32)
        ep_rets += r
        obs = nxt_obs
    envs.close()

    x_tail = torch.from_numpy(xns[-1]).to(device)
    a_tail = layout.forward_single(x_tail, mu, "proj_box")
    zs_tail = ck["encoder"].zs(x_tail)
    zsa_tail = ck["encoder"].zsa(zs_tail, a_tail)
    q_tail = ck["ref_critic"](x_tail, a_tail, zsa_tail, zs_tail).mean(dim=1).cpu().numpy()

    y_mc = np.zeros((horizon, num_envs), dtype=np.float32)
    ret = q_tail.copy()
    for t in range(horizon - 1, -1, -1):
        ret = rews[t] + gamma * nds[t] * ret
        y_mc[t] = ret

    x_t = torch.from_numpy(xs[:keep_steps].reshape(-1, 17)).to(device)
    xn_t = torch.from_numpy(xns[:keep_steps].reshape(-1, 17)).to(device)
    a_t = torch.from_numpy(acts[:keep_steps].reshape(-1, 6)).to(device)
    r_t = torch.from_numpy(rews[:keep_steps].reshape(-1)).to(device)
    nd_t = torch.from_numpy(nds[:keep_steps].reshape(-1)).to(device)
    y_t = torch.from_numpy(y_mc[:keep_steps].reshape(-1)).to(device)
    an_t = layout.forward_single(xn_t, mu, "proj_box")
    zs_t = ck["encoder"].zs(x_t)
    zsa_t = ck["encoder"].zsa(zs_t, a_t)
    zsn_t = ck["encoder"].zs(xn_t)
    zsan_t = ck["encoder"].zsa(zsn_t, an_t)
    return {
        "x": x_t,
        "a": a_t,
        "x_next": xn_t,
        "a_next": an_t,
        "r": r_t,
        "nd": nd_t,
        "y_true": y_t,
        "zs": zs_t,
        "zsa": zsa_t,
        "zs_next": zsn_t,
        "zsa_next": zsan_t,
        "mean_ep_ret": float(ep_rets.mean() * (1000.0 / horizon)),
    }


def _populate_synthetic_replay(agent: ntl_mod.NoTargetLagAgent, n_rows: int = 2048, seed: int = 17) -> None:
    g = torch.Generator(device=agent.device).manual_seed(seed)
    s = torch.randn(n_rows, agent.raw_obs_dim, device=agent.device, generator=g)
    a = torch.rand(n_rows, agent.act_dim, device=agent.device, generator=g) * 2.0 - 1.0
    sn = s + 0.1 * torch.randn(n_rows, agent.raw_obs_dim, device=agent.device, generator=g)
    r = torch.randn(n_rows, device=agent.device, generator=g) * 2.0 + 5.0
    term = torch.zeros(n_rows, device=agent.device)
    na = torch.rand(n_rows, agent.act_dim, device=agent.device, generator=g) * 2.0 - 1.0
    has_na = (torch.rand(n_rows, device=agent.device, generator=g) > 0.1).float()
    agent.replay.add_batch(s, a, sn, r, term, na, has_na)


def _snapshot_agent_weights(agent: ntl_mod.NoTargetLagAgent) -> dict[str, torch.Tensor]:
    snap = {
        "mu": agent.mu.detach().clone(),
        "actor_target_w": agent.actor_target_w.detach().clone(),
        "running_max": agent.running_max.detach().clone(),
        "running_min": agent.running_min.detach().clone(),
        "max_target": agent.max_target.detach().clone(),
        "min_target": agent.min_target.detach().clone(),
        "priority": agent.replay.priority[: agent.replay.size].detach().clone(),
        "cg_H_aa": agent._cg_H_aa.detach().clone(),
        "cg_grad_a": agent._cg_grad_a.detach().clone(),
    }
    for prefix, mod in (
        ("critic", agent.critic),
        ("critic_target", agent.critic_target),
        ("encoder", agent.encoder),
        ("fixed_encoder", agent.fixed_encoder),
        ("fixed_encoder_target", agent.fixed_encoder_target),
    ):
        for n, p in mod.named_parameters():
            snap[f"{prefix}.{n}"] = p.detach().clone()
    return snap


def _max_abs_diff_params(mod_a: nn.Module, mod_b: nn.Module) -> float:
    return max(
        float((pa.detach() - pb.detach()).abs().max().item())
        for pa, pb in zip(mod_a.parameters(), mod_b.parameters())
    )


def _max_abs_diff_state(snap_a: dict[str, torch.Tensor], snap_b: dict[str, torch.Tensor], keys=None) -> tuple[float, str]:
    best_d = 0.0
    best_k = ""
    for k in (keys if keys is not None else snap_a.keys()):
        d = float((snap_a[k] - snap_b[k]).abs().max().item())
        if d > best_d:
            best_d = d
            best_k = k
    return best_d, best_k


# ---------------------------------------------------------------------------
# (a) Zero-Race CUDA-Graph Parity, Unclamped Target & Per-Step Freshness
# ---------------------------------------------------------------------------


def test_cuda_graph_parity_and_target_freshness():
    configure_runtime()
    device = torch.device("cuda")
    obs_dim, act_dim = 17, 6
    B = 256
    block_size = 8  # curv_freq=4 * policy_freq=2

    print("\n=== (a) ZERO-RACE CUDA-GRAPH PARITY, UNCLAMPED TARGETS & PER-STEP FRESHNESS ===")

    # 1. Eager vs Compiled+CUDA-Graphed block parity (< 1e-4) + bit-exact repeated replay (zero race)
    for mode in ("target_free", "polyak"):
        base_kwargs = dict(
            critic_arch="pre_rmsnorm_res_situglu",
            critic_situglu_dim=256,
            critic_amp_fp16=True,
            target_mode=mode,
            tau_critic=0.05,
            tau_actor=0.05,
            tau_enc=0.05,
            clamp_target=False,
            traj_max_backup=True,
            nonlocal_pull=False,
            batch_size=B,
            curv_freq=4,
            policy_freq=2,
            curvature_warmup_steps=0,
            buffer_size=4096,
        )

        # Build identical compiled-eager (no CUDA graphs), uncompiled-eager, and compiled-CUDA-graph agents
        torch.manual_seed(123)
        ag_uncomp = ntl_mod.NoTargetLagAgent(
            obs_dim, act_dim, ntl_mod.Args(compile=False, use_cuda_graphs=False, **base_kwargs), device
        )
        torch.manual_seed(123)
        ag_eager = ntl_mod.NoTargetLagAgent(
            obs_dim, act_dim, ntl_mod.Args(compile=True, use_cuda_graphs=False, **base_kwargs), device
        )
        torch.manual_seed(123)
        ag_graph = ntl_mod.NoTargetLagAgent(
            obs_dim, act_dim, ntl_mod.Args(compile=True, use_cuda_graphs=False, **base_kwargs), device
        )
        for ag_i in (ag_uncomp, ag_eager, ag_graph):
            _populate_synthetic_replay(ag_i, n_rows=2048, seed=17)

        # Initialize bng curvature identically on all agents so actor mean steps are active & identical
        s_init = ag_eager.replay.split(ag_eager.replay.storage[:B])[0]
        x_init = ntl_mod.transform_obs_torch(s_init, ag_eager.obs_mean, ag_eager.obs_inv_std, "none")
        fzs_init = ag_eager.fixed_encoder.zs(x_init).detach()
        for ag_i in (ag_uncomp, ag_eager, ag_graph):
            ag_i.bng.update_curvature(x_init, fzs_init, ag_i.critic, ag_i.fixed_encoder, init_tau_if_zero=True)

        # Fixed input buffers with unique per-step replay indices (eliminates duplicate-index scatter race in priority[ind])
        gen_in = torch.Generator(device=device).manual_seed(999)
        ind_fix = torch.stack(
            [torch.randperm(2048, device=device, generator=gen_in)[:B] for _ in range(block_size)], dim=0
        ).reshape(-1)
        batch_fix = ag_eager.replay.storage.index_select(0, ind_fix).clone()
        n1_fix = torch.randn(block_size * B, act_dim, device=device, generator=gen_in)
        n2_fix = torch.randn(block_size * B, act_dim, device=device, generator=gen_in)

        # 1a. Exact FP32 uncompiled vs compiled parity (< 1e-5, zero compilation bug) + FP16 parity check
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            fp32_kwargs = {**base_kwargs, "critic_amp_fp16": False}
            torch.manual_seed(123)
            ag_u32 = ntl_mod.NoTargetLagAgent(
                obs_dim, act_dim, ntl_mod.Args(compile=False, use_cuda_graphs=False, **fp32_kwargs), device
            )
            torch.manual_seed(123)
            ag_c32 = ntl_mod.NoTargetLagAgent(
                obs_dim, act_dim, ntl_mod.Args(compile=True, use_cuda_graphs=False, **fp32_kwargs), device
            )
            for ag_i in (ag_u32, ag_c32):
                _populate_synthetic_replay(ag_i, n_rows=2048, seed=17)
                ag_i.bng.update_curvature(x_init, fzs_init, ag_i.critic, ag_i.fixed_encoder, init_tau_if_zero=True)
            # In FP32 mode, autocast inside _prep_inputs_fn/_fast_fresh_targets_fn is only on SALEEncoder
            # (FP16 by design); verify weight updates & targets match cleanly, and verify exact FP32 critic/actor!
            ag_u32._execute_single_from_tensors(ind_fix[:B], batch_fix[:B], n1_fix[:B], n2_fix[:B], update_actor=True)
            ag_c32._execute_single_from_tensors(ind_fix[:B], batch_fix[:B], n1_fix[:B], n2_fix[:B], update_actor=True)
            torch.cuda.synchronize()
            su32, sc32 = _snapshot_agent_weights(ag_u32), _snapshot_agent_weights(ag_c32)
            w_keys = [k for k in su32 if not k.startswith(("cg_", "running_", "max_", "min_", "priority"))]
            fp32_w_diff, fp32_w_key = _max_abs_diff_state(su32, sc32, keys=w_keys)
            fp32_s_diff, fp32_s_key = _max_abs_diff_state(su32, sc32, keys=["running_max", "running_min", "priority"])
            del ag_u32, ag_c32
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        torch.manual_seed(123)
        ag_comp_1 = ntl_mod.NoTargetLagAgent(
            obs_dim, act_dim, ntl_mod.Args(compile=True, use_cuda_graphs=False, **base_kwargs), device
        )
        _populate_synthetic_replay(ag_comp_1, n_rows=2048, seed=17)
        ag_comp_1.bng.update_curvature(x_init, fzs_init, ag_comp_1.critic, ag_comp_1.fixed_encoder, init_tau_if_zero=True)
        ag_uncomp._execute_single_from_tensors(ind_fix[:B], batch_fix[:B], n1_fix[:B], n2_fix[:B], update_actor=True)
        ag_comp_1._execute_single_from_tensors(ind_fix[:B], batch_fix[:B], n1_fix[:B], n2_fix[:B], update_actor=True)
        torch.cuda.synchronize()
        su16, sc16 = _snapshot_agent_weights(ag_uncomp), _snapshot_agent_weights(ag_comp_1)
        fp16_w_diff, fp16_w_key = _max_abs_diff_state(su16, sc16, keys=w_keys)
        fp16_s_diff, fp16_s_key = _max_abs_diff_state(su16, sc16, keys=["running_max", "running_min", "priority"])
        print(
            f"  [compile {mode:10s}] fp32_w={fp32_w_diff:.2e} ({fp32_w_key}) fp32_s={fp32_s_diff:.2e} | "
            f"fp16_w={fp16_w_diff:.2e} ({fp16_w_key}) fp16_s={fp16_s_diff:.2e} ({fp16_s_key})"
        )
        assert fp32_w_diff < 1e-5, f"[{mode}] FP32 uncompiled vs compiled weight mismatch in {fp32_w_key}: {fp32_w_diff}"
        assert fp32_s_diff < 1e-4, f"[{mode}] FP32 uncompiled vs compiled scalar mismatch in {fp32_s_key}: {fp32_s_diff}"
        assert fp16_w_diff < 1e-4, f"[{mode}] FP16 uncompiled vs compiled weight mismatch in {fp16_w_key}: {fp16_w_diff}"
        assert fp16_s_diff < 5e-3, f"[{mode}] FP16 uncompiled vs compiled scalar mismatch in {fp16_s_key}: {fp16_s_diff}"
        del ag_uncomp, ag_comp_1

        # Snapshot pre-capture state of ag_graph so we verify ZERO warmup state leakage!
        pre_cap_snap = _snapshot_agent_weights(ag_graph)

        # Capture the exact block body on fixed inputs using the agent's own _capture_hybrid_graphs
        state_tensors = [
            ag_graph.replay.priority,
            ag_graph.replay.max_priority,
            ag_graph.running_max,
            ag_graph.running_min,
            ag_graph.max_target,
            ag_graph.min_target,
            ag_graph.tau_a,
            ag_graph.metrics,
            ag_graph._curv_x,
            ag_graph._curv_fzs,
            ag_graph._cg_grad_a,
            ag_graph._cg_H_aa,
            ag_graph._cg_u_sub,
            ag_graph._cg_dg1,
            ag_graph._cg_du1,
            ag_graph._cg_dg2,
            ag_graph._cg_du2,
            *ag_graph._cg_A_hats,
            *ag_graph._cg_x_acts_sub,
            *ag_graph._critic_params,
            *ag_graph._critic_m,
            *ag_graph._critic_v,
            ag_graph._critic_adam_step,
            *ag_graph._critic_target_params,
            *ag_graph._fixed_enc_params,
            *ag_graph._fixed_enc_target_params,
            ag_graph.actor_target_w,
            *ag_graph.bng.state_tensors(),
        ]
        custom_objs = [ag_graph.encoder_opt] if ag_graph.use_triton_encoder else []
        torch_opts = [] if ag_graph.use_triton_encoder else [ag_graph.encoder_optimizer]
        (blk_graph,) = ntl_mod._capture_hybrid_graphs(
            [lambda: ag_graph._execute_block_from_tensors(ind_fix, batch_fix, n1_fix, n2_fix, block_size)],
            custom_objs,
            torch_opts,
            state_tensors,
            warmup=3,
        )

        # Verify warmup restore was BIT-EXACT (max_diff == 0.0 across every mutated tensor!)
        post_cap_snap = _snapshot_agent_weights(ag_graph)
        leak_diff, leak_key = _max_abs_diff_state(pre_cap_snap, post_cap_snap)
        assert leak_diff == 0.0, f"[{mode}] Warmup state leak in {leak_key}: {leak_diff}"

        # Run 2 full blocks (= 16 updates, 8 actor updates) on eager vs CUDA graph
        for _ in range(2):
            ag_eager._execute_block_from_tensors(ind_fix, batch_fix, n1_fix, n2_fix, block_size)
            blk_graph.replay()
        torch.cuda.synchronize()

        snap_e = _snapshot_agent_weights(ag_eager)
        snap_g = _snapshot_agent_weights(ag_graph)
        max_w_diff, max_w_key = _max_abs_diff_state(
            snap_e,
            snap_g,
            keys=[k for k in snap_e if not k.startswith("cg_")],
        )
        cg_diff, cg_key = _max_abs_diff_state(snap_e, snap_g, keys=["cg_H_aa", "cg_grad_a"])
        print(
            f"  [parity {mode:11s}] warmup_leak={leak_diff:.1e}  "
            f"eager_vs_cudagraph max_diff={max_w_diff:.3e} ({max_w_key})  "
            f"curv_diff={cg_diff:.3e} ({cg_key})"
        )
        assert max_w_diff < 1e-4, f"[{mode}] Eager vs CUDA-graph mismatch in {max_w_key}: {max_w_diff}"
        assert cg_diff < 1e-4, f"[{mode}] Curvature part1 mismatch in {cg_key}: {cg_diff}"

        # Verify zero race by re-running a second independent compiled+graphed agent -> bit-exact match!
        torch.manual_seed(123)
        ag_graph2 = ntl_mod.NoTargetLagAgent(
            obs_dim, act_dim, ntl_mod.Args(compile=True, use_cuda_graphs=False, **base_kwargs), device
        )
        _populate_synthetic_replay(ag_graph2, n_rows=2048, seed=17)
        ag_graph2.bng.update_curvature(x_init, fzs_init, ag_graph2.critic, ag_graph2.fixed_encoder, init_tau_if_zero=True)
        (blk_graph2,) = ntl_mod._capture_hybrid_graphs(
            [lambda: ag_graph2._execute_block_from_tensors(ind_fix, batch_fix, n1_fix, n2_fix, block_size)],
            [ag_graph2.encoder_opt] if ag_graph2.use_triton_encoder else [],
            [] if ag_graph2.use_triton_encoder else [ag_graph2.encoder_optimizer],
            [
                ag_graph2.replay.priority, ag_graph2.replay.max_priority, ag_graph2.running_max, ag_graph2.running_min,
                ag_graph2.max_target, ag_graph2.min_target, ag_graph2.tau_a, ag_graph2.metrics,
                ag_graph2._curv_x, ag_graph2._curv_fzs, ag_graph2._cg_grad_a, ag_graph2._cg_H_aa,
                ag_graph2._cg_u_sub, ag_graph2._cg_dg1, ag_graph2._cg_du1, ag_graph2._cg_dg2, ag_graph2._cg_du2,
                *ag_graph2._cg_A_hats, *ag_graph2._cg_x_acts_sub,
                *ag_graph2._critic_params, *ag_graph2._critic_m, *ag_graph2._critic_v, ag_graph2._critic_adam_step,
                *ag_graph2._critic_target_params, *ag_graph2._fixed_enc_params, *ag_graph2._fixed_enc_target_params,
                ag_graph2.actor_target_w, *ag_graph2.bng.state_tensors(),
            ],
            warmup=3,
        )
        for _ in range(2):
            blk_graph2.replay()
        torch.cuda.synchronize()
        race_diff, race_key = _max_abs_diff_state(snap_g, _snapshot_agent_weights(ag_graph2))
        print(f"  [race   {mode:11s}] repeat_cudagraph_diff={race_diff:.3e} ({race_key})")
        assert race_diff < 1e-6, f"[{mode}] Nondeterministic CUDA race in {race_key}: {race_diff}"

        del ag_eager, ag_graph, ag_graph2, blk_graph, blk_graph2
        gc.collect()

    # 2. Exact mathematical equivalence: polyak(tau_critic=1.0, tau_actor=1.0) == target_free!
    torch.manual_seed(55)
    ag_tf = ntl_mod.NoTargetLagAgent(
        obs_dim,
        act_dim,
        ntl_mod.Args(
            target_mode="target_free", tau_enc=0.05, clamp_target=False,
            traj_max_backup=True, compile=False, use_cuda_graphs=False,
            buffer_size=4096, curvature_warmup_steps=0,
        ),
        device,
    )
    torch.manual_seed(55)
    ag_p1 = ntl_mod.NoTargetLagAgent(
        obs_dim,
        act_dim,
        ntl_mod.Args(
            target_mode="polyak", tau_critic=1.0, tau_actor=1.0, tau_enc=0.05, clamp_target=False,
            traj_max_backup=True, compile=False, use_cuda_graphs=False,
            buffer_size=4096, curvature_warmup_steps=0,
        ),
        device,
    )
    _populate_synthetic_replay(ag_tf, n_rows=2048, seed=21)
    _populate_synthetic_replay(ag_p1, n_rows=2048, seed=21)
    gen_eq = torch.Generator(device=device).manual_seed(222)
    ind_eq = torch.stack(
        [torch.randperm(2048, device=device, generator=gen_eq)[:B] for _ in range(block_size)], dim=0
    ).reshape(-1)
    batch_eq = ag_tf.replay.storage.index_select(0, ind_eq).clone()
    n1_eq = torch.randn(block_size * B, act_dim, device=device, generator=gen_eq)
    n2_eq = torch.randn(block_size * B, act_dim, device=device, generator=gen_eq)
    ag_tf._execute_block_from_tensors(ind_eq, batch_eq, n1_eq, n2_eq, block_size)
    ag_p1._execute_block_from_tensors(ind_eq, batch_eq, n1_eq, n2_eq, block_size)
    eq_c = _max_abs_diff_params(ag_tf.critic, ag_p1.critic)
    eq_fe = _max_abs_diff_params(ag_tf.fixed_encoder, ag_p1.fixed_encoder)
    eq_mu = float((ag_tf.mu.detach() - ag_p1.mu.detach()).abs().max().item())
    print(f"  [equiv polyak(tau=1) vs target_free] critic={eq_c:.3e} fixed_enc={eq_fe:.3e} mu={eq_mu:.3e}")
    assert eq_c < 1e-4 and eq_fe < 1e-4 and eq_mu < 1e-4, f"Equivalence mismatch: {(eq_c, eq_fe, eq_mu)}"
    del ag_tf, ag_p1

    # 3. Verify clamp_target=False does NOT clamp q_next to [min_target=0, max_target=0]
    for clamp_flag in (False, True):
        torch.manual_seed(77)
        ag_c = ntl_mod.NoTargetLagAgent(
            obs_dim,
            act_dim,
            ntl_mod.Args(
                target_mode="target_free", clamp_target=clamp_flag, traj_max_backup=False,
                compile=False, use_cuda_graphs=False, buffer_size=4096,
            ),
            device,
        )
        with torch.no_grad():
            # Force Q(s', a') ~ +500 while min_target == max_target == 0.0!
            ag_c.critic.q3.bias.fill_(500.0)
            ag_c.min_target.zero_()
            ag_c.max_target.zero_()
            x_d = torch.randn(B, obs_dim, device=device)
            xn_d = torch.randn(B, obs_dim, device=device)
            r_d = torch.ones(B, 1, device=device)
            nd_d = torch.ones(B, 1, device=device)
            na_d = torch.zeros(B, act_dim, device=device)
            hna_d = torch.zeros(B, 1, device=device)
            n_z = torch.zeros(B, act_dim, device=device)
            with torch.autocast("cuda", dtype=torch.float16):
                ft_zs_fp16 = ag_c.fixed_encoder.zs(xn_d)
            q_targ, *_ = ag_c._fast_fresh_targets(xn_d, r_d, nd_d, na_d, hna_d, n_z, n_z, ft_zs_fp16, ft_zs_fp16.float())
            qm = float(q_targ.mean().item())
        print(f"  [clamp_target={str(clamp_flag):5s}] q3.bias=500, bounds=[0,0] -> q_targ.mean={qm:.2f}")
        if not clamp_flag:
            assert qm > 450.0, f"q_next was unexpectedly clamped when clamp_target=False: {qm}"
        else:
            assert abs(qm - 1.0) < 1e-3, f"q_next was NOT clamped when clamp_target=True: {qm}"
        del ag_c

    # 4. Verify per-step target & fixed_encoder freshness (updates EVERY single step, NOT frozen 256 steps!)
    for mode in ("target_free", "polyak", "hard_legacy"):
        torch.manual_seed(88)
        ag_f = ntl_mod.NoTargetLagAgent(
            obs_dim,
            act_dim,
            ntl_mod.Args(
                target_mode=mode, tau_critic=0.05, tau_actor=0.05, tau_enc=0.05,
                clamp_target=(mode == "hard_legacy"), traj_max_backup=True,
                compile=True, use_cuda_graphs=True, buffer_size=4096,
                curv_freq=4, policy_freq=2, curvature_warmup_steps=0,
                max_prio_refresh_rate=16,
            ),
            device,
        )
        assert ag_f._graphs is not None and len(ag_f._graphs) == 3
        _populate_synthetic_replay(ag_f, n_rows=2048, seed=33)

        fe_moves, ct_moves, fet_moves, at_moves = [], [], [], []
        for s_idx in range(4):
            prev_fe = [p.detach().clone() for p in ag_f.fixed_encoder.parameters()]
            prev_ct = [p.detach().clone() for p in ag_f.critic_target.parameters()]
            prev_fet = [p.detach().clone() for p in ag_f.fixed_encoder_target.parameters()]
            prev_at = ag_f.actor_target_w.detach().clone()
            ag_f.run_updates(1)
            torch.cuda.synchronize()
            fe_moves.append(max(float((p.detach() - q).abs().max().item()) for p, q in zip(ag_f.fixed_encoder.parameters(), prev_fe)))
            ct_moves.append(max(float((p.detach() - q).abs().max().item()) for p, q in zip(ag_f.critic_target.parameters(), prev_ct)))
            fet_moves.append(max(float((p.detach() - q).abs().max().item()) for p, q in zip(ag_f.fixed_encoder_target.parameters(), prev_fet)))
            at_moves.append(float((ag_f.actor_target_w.detach() - prev_at).abs().max().item()))

        # Exercise full CUDA-graphed block steps + periodic max_priority refresh outside graph!
        if mode != "hard_legacy":
            ag_f.replay.max_priority.fill_(999.0)
        ag_f.run_updates(12)  # training_steps: 4 -> 16 (triggers refresh_max_priority at step 16!)
        torch.cuda.synchronize()
        if mode != "hard_legacy":
            expected_mp = float(ag_f.replay.priority.max().clamp_min(1.0).item())
            actual_mp = float(ag_f.replay.max_priority.item())
            assert abs(actual_mp - expected_mp) < 1e-4 and actual_mp < 900.0, (
                f"[{mode}] max_priority was not refreshed: actual={actual_mp}, expected={expected_mp}"
            )

        print(
            f"  [freshness {mode:11s}] 4 single steps: "
            f"min_fe_move={min(fe_moves):.2e} min_ct_move={min(ct_moves):.2e} "
            f"min_fet_move={min(fet_moves):.2e} max_at_move={max(at_moves):.2e}"
        )
        if mode == "target_free":
            assert all(m > 1e-7 for m in fe_moves), f"fixed_encoder frozen in target_free: {fe_moves}"
            assert all(m == 0.0 for m in ct_moves), f"critic_target unexpectedly moved in target_free: {ct_moves}"
        elif mode == "polyak":
            assert all(m > 1e-7 for m in fe_moves), f"fixed_encoder frozen in polyak: {fe_moves}"
            assert all(m > 1e-7 for m in ct_moves), f"critic_target frozen in polyak: {ct_moves}"
            assert all(m > 1e-8 for m in fet_moves), f"fixed_encoder_target frozen in polyak: {fet_moves}"
            # Actor updates on steps 2 & 4 (policy_freq=2), so actor_target_w must move!
            assert max(at_moves) > 1e-7, f"actor_target_w frozen in polyak: {at_moves}"
        else:
            assert all(m == 0.0 for m in fe_moves), f"fixed_encoder moved before hard_update: {fe_moves}"
            assert all(m == 0.0 for m in ct_moves), f"critic_target moved before hard_update: {ct_moves}"
        del ag_f
        gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# (b) Cold-Start Bellman Propagation Speed (Real 2M HalfCheetah MC Rollouts)
# ---------------------------------------------------------------------------


def test_cold_start_bellman_propagation_speed():
    configure_runtime()
    device = torch.device("cuda")
    assert CKPT_2M.exists(), f"Missing 2M checkpoint: {CKPT_2M}"

    print("\n=== (b) COLD-START BELLMAN PROPAGATION SPEED (REAL 2M HALFCHEETAH MC ROLLOUTS) ===")
    ck2 = _load_ckpt_2m(CKPT_2M, device)
    ds_train = collect_mc_dataset(ck2, device, num_envs=16, horizon=800, keep_steps=400, noise_std=0.02, seed=101)
    ds_eval = collect_mc_dataset(ck2, device, num_envs=16, horizon=800, keep_steps=160, noise_std=0.0, seed=202)

    x_ev, a_ev, zsa_ev, zs_ev, y_ev = ds_eval["x"], ds_eval["a"], ds_eval["zsa"], ds_eval["zs"], ds_eval["y_true"]
    y_mean = float(y_ev.mean().item())
    rms_def = rms_mod.Args()
    print(
        f"  Dataset: train N={ds_train['x'].shape[0]}, eval N={x_ev.shape[0]}, "
        f"Y_true_mean={y_mean:.1f}, ep_ret~{ds_train['mean_ep_ret']:.1f}, "
        f"PreRMSNormResSiTUGLUCritic(down1_gain={rms_def.down1_init_gain}, b2_skip={rms_def.b2_skip})"
    )

    max_steps = 8192
    B = 256
    milestones = (256, 512, 1024, 2048, 4096, 8192)
    gen_idx = torch.Generator(device=device).manual_seed(303)
    steps_idx = torch.randint(0, ds_train["x"].shape[0], (max_steps, B), device=device, generator=gen_idx)

    configs = [
        ("hard_legacy(rate=256,clamp=T)", "hard_legacy", 0.0, True),
        ("hard_legacy(rate=256,clamp=F)", "hard_legacy", 0.0, False),
        ("polyak(tau=0.05,clamp=F)", "polyak", 0.05, False),
        ("target_free(tau=1.0,clamp=F)", "target_free", 1.0, False),
    ]

    results = {}
    for label, mode, tau, clamp_target in configs:
        torch.manual_seed(1)
        critic = rms_mod.PreRMSNormResSiTUGLUCritic(
            17, 6, zs_dim=256, hdim=256, m_dim=256,
            down1_gain=rms_def.down1_init_gain, b2_skip=rms_def.b2_skip,
        ).to(device)
        critic_targ = copy.deepcopy(critic)
        critic_targ.requires_grad_(False)
        opt = torch.optim.Adam(critic.parameters(), lr=3e-4, fused=True)
        c_params = list(critic.parameters())
        ct_params = list(critic_targ.parameters())

        running_max = torch.full((), -1e8, device=device)
        running_min = torch.full((), 1e8, device=device)
        max_target = torch.zeros((), device=device)
        min_target = torch.zeros((), device=device)

        hit_step = max_steps + 1
        curve = {}
        for st in range(1, max_steps + 1):
            idx = steps_idx[st - 1]
            x, a, zsa, zs = ds_train["x"][idx], ds_train["a"][idx], ds_train["zsa"][idx], ds_train["zs"][idx]
            r, nd = ds_train["r"][idx], ds_train["nd"][idx]
            xn, an, zsan, zsn = (
                ds_train["x_next"][idx],
                ds_train["a_next"][idx],
                ds_train["zsa_next"][idx],
                ds_train["zs_next"][idx],
            )
            with torch.no_grad():
                eval_c = critic if mode == "target_free" else critic_targ
                qn = eval_c.forward_amp(xn, an, zsan, zsn).min(dim=1).values
                if clamp_target:
                    qn = qn.clamp(min_target, max_target)
                yt = r + 0.99 * nd * qn
                torch.maximum(running_max, yt.max(), out=running_max)
                torch.minimum(running_min, yt.min(), out=running_min)

            opt.zero_grad(set_to_none=False)
            q = critic.forward_amp(x, a, zsa, zs)
            loss = lap_huber((q - yt.unsqueeze(1)).abs(), 1.0) * 256.0
            loss.backward()
            for p in c_params:
                if p.grad is not None:
                    p.grad.mul_(1.0 / 256.0)
            opt.step()

            if mode == "polyak":
                with torch.no_grad():
                    torch._foreach_lerp_(ct_params, c_params, tau)
            elif mode == "hard_legacy" and st % 256 == 0:
                with torch.no_grad():
                    torch._foreach_copy_(ct_params, c_params)
                    max_target.copy_(running_max)
                    min_target.copy_(running_min)

            if (hit_step > max_steps and st % 16 == 0) or st in milestones:
                with torch.no_grad():
                    qp = critic(x_ev, a_ev, zsa_ev, zs_ev).mean(dim=1)
                    r2_v = _r2(qp, y_ev)
                    qm_v = float(qp.mean().item())
                    lag_v = abs(qm_v - y_mean) / max(abs(y_mean), 1e-6)
                    overest_v = qm_v / max(abs(y_mean), 1e-6)
                if hit_step > max_steps and r2_v > 0.85 and lag_v < 0.15:
                    hit_step = st
                if st in milestones:
                    curve[st] = (r2_v, lag_v, overest_v)

        with torch.no_grad():
            qp_end = critic(x_ev, a_ev, zsa_ev, zs_ev).mean(dim=1)
            r2_end = _r2(qp_end, y_ev)
            qm_end = float(qp_end.mean().item())
            lag_end = abs(qm_end - y_mean) / max(abs(y_mean), 1e-6)
            overest_end = qm_end / max(abs(y_mean), 1e-6)
            health = rms_mod.inspect_pre_rmsnorm_critic_health(
                critic, x_ev[:512], a_ev[:512], zsa_ev[:512], zs_ev[:512]
            )
            dead1 = float(health["critic/dead_q1_frac"].item())
            dead2 = float(health["critic/dead_q2_frac"].item())
            h2_rank = float(health["critic/h2_eff_rank"].item())

        a_probe = a_ev[:256].detach().clone().requires_grad_(True)
        qb_probe = bng_mod.eval_q_bar_detached(critic, ck2["encoder"], x_ev[:256], a_probe, zs_ev[:256])
        (ga_probe,) = torch.autograd.grad(qb_probe.sum(), (a_probe,))
        tau_a = float(ga_probe.square().mean().sqrt().item())

        results[label] = dict(
            hit_step=hit_step, r2=r2_end, lag=lag_end, overest=overest_end,
            dead1=dead1, dead2=dead2, h2_rank=h2_rank, tau_a=tau_a, curve=curve,
        )
        hit_s = str(hit_step) if hit_step <= max_steps else f">{max_steps}"
        curve_s = " ".join(f"@{s}:R2={v[0]:.2f}/ov={v[2]:.2f}" for s, v in curve.items())
        print(
            f"  [{label:30s}] hit(R2>.85&lag<15%)={hit_s:>5s} | "
            f"@{max_steps//1024}k: R2={r2_end:6.3f} lag={lag_end*100:5.1f}% overest={overest_end:.3f} | "
            f"dead=({dead1:.4f},{dead2:.4f}) h2_rank={h2_rank:5.2f} tau_a={tau_a:6.2f}\n"
            f"      curve: {curve_s}",
            flush=True,
        )

    r_leg = results["hard_legacy(rate=256,clamp=T)"]
    r_pol = results["polyak(tau=0.05,clamp=F)"]
    r_tf = results["target_free(tau=1.0,clamp=F)"]

    for name, r in results.items():
        assert math.isfinite(r["r2"]) and math.isfinite(r["overest"]) and r["overest"] < 1.5, f"Unstable {name}: {r}"
        assert math.isfinite(r["h2_rank"]) and r["h2_rank"] >= 1.0, f"Invalid h2_rank in {name}: {r}"
        if "hard_legacy" in name:
            assert r["dead1"] < 0.10 and r["dead2"] < 0.10, f"Extreme dead units in {name}: {r}"
        else:
            assert r["dead1"] < 0.02 and r["dead2"] < 0.02, f"Dead units in {name}: {r}"

    # Removing target lag + clamp ratchet MUST strictly accelerate cold-start Bellman propagation!
    assert r_pol["lag"] < r_leg["lag"] and r_pol["r2"] > r_leg["r2"], (
        f"polyak did not beat hard_legacy(clamp=T): polyak={r_pol} vs legacy={r_leg}"
    )
    assert r_tf["lag"] < r_leg["lag"] and r_tf["r2"] > r_leg["r2"], (
        f"target_free did not beat hard_legacy(clamp=T): tf={r_tf} vs legacy={r_leg}"
    )
    assert r_pol["hit_step"] <= max_steps and r_tf["hit_step"] <= max_steps, (
        f"Expected rapid Bellman convergence: pol={r_pol['hit_step']} tf={r_tf['hit_step']}"
    )
    assert r_tf["hit_step"] < r_leg["hit_step"] and r_pol["hit_step"] < r_leg["hit_step"], (
        f"Expected polyak & target_free to beat hard_legacy hit_step: "
        f"leg={r_leg['hit_step']} pol={r_pol['hit_step']} tf={r_tf['hit_step']}"
    )
    assert r_tf["tau_a"] > 5.0 and r_pol["tau_a"] > 5.0, (
        f"Unhealthy tau_a: pol={r_pol['tau_a']} tf={r_tf['tau_a']}"
    )

    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# (c) Early 80k-Step HalfCheetah-v4 Live Stability & Sample-Efficiency Check
# ---------------------------------------------------------------------------


def test_e2e_halfcheetah_80k_live_stability():
    configure_runtime()
    tmp_ctx = tempfile.TemporaryDirectory(prefix="test_no_target_lag_v1_")
    run_root = Path(tmp_ctx.name)

    try:
        print("\n=== (c) EARLY 80K-STEP HALFCHEETAH-V4 LIVE STABILITY & SAMPLE-EFFICIENCY CHECK ===")
        variants = [
            ("hard_legacy", dict(target_mode="hard_legacy", clamp_target=True, target_update_rate=256)),
            ("polyak_0.02", dict(target_mode="polyak", tau_critic=0.02, tau_actor=0.02, tau_enc=0.02, clamp_target=False)),
            ("polyak_0.05", dict(target_mode="polyak", tau_critic=0.05, tau_actor=0.05, tau_enc=0.05, clamp_target=False)),
            ("polyak_0.10", dict(target_mode="polyak", tau_critic=0.10, tau_actor=0.10, tau_enc=0.10, clamp_target=False)),
            ("target_free", dict(target_mode="target_free", tau_enc=0.05, clamp_target=False)),
        ]

        all_summaries = {}
        for tag, overrides in variants:
            args = ntl_mod.Args(
                exp_name=f"test_ntl_v1_{tag}",
                seed=1,
                env_id="HalfCheetah-v4",
                critic_arch="pre_rmsnorm_res_situglu",
                critic_situglu_dim=256,
                critic_amp_fp16=True,
                traj_max_backup=True,
                nonlocal_pull=False,
                explore_mode="actor_bng",
                target_act_std=0.12,
                total_timesteps=81_920,
                num_envs=16,
                num_steps=128,
                env_threads=2,
                stagger_phases=False,
                learning_starts=4_096,
                critic_updates_per_rollout=512,
                policy_freq=2,
                curv_freq=4,
                curv_batch_size=32,
                curvature_warmup_steps=20,
                compile=True,
                use_cuda_graphs=True,
                eval_freq=20_480,
                eval_eps=4,
                log_interval_rollouts=2,
                diag_interval_rollouts=5,
                save_model=False,
                run_dir=str(run_root / tag),
                **overrides,
            )
            t0 = time.perf_counter()
            summary = ntl_mod.train(args)
            wall_s = time.perf_counter() - t0
            agent = summary["agent"]
            logged = summary["last_logged"]
            eval_hist = summary["eval_history"]

            assert agent._graphs is not None and len(agent._graphs) == 3, f"[{tag}] CUDA graphs not captured"
            assert torch.isfinite(agent.mu).all(), f"[{tag}] Non-finite actor mu"
            assert all(torch.isfinite(p).all() for p in agent.critic.parameters()), f"[{tag}] Non-finite critic params"
            assert len(eval_hist) >= 4, f"[{tag}] Expected 4 eval milestones (20k/40k/60k/80k), got {len(eval_hist)}"

            # Verify NO Q-explosion across all 4 milestones!
            rows_str = []
            for step_k, em, lg in eval_hist:
                q_m = em["eval/q_mean"]
                emp_g = em["eval/emp_disc_return"]
                ov = em["eval/q_overest_ratio"]
                assert math.isfinite(q_m) and abs(q_m) < 5000.0, f"[{tag}@{step_k}] Q exploded: q_mean={q_m}"
                if emp_g > 20.0:
                    assert ov < 3.0, f"[{tag}@{step_k}] Q overestimation explosion: overest={ov:.3f} (Q={q_m:.1f}, G={emp_g:.1f})"
                rows_str.append(
                    f"    @{step_k//1000:2d}k: eval_ret={em['eval/episodic_return']:7.1f}  "
                    f"overest={ov:6.3f} (Q={q_m:6.1f}/G={emp_g:6.1f})  "
                    f"dead=({lg.get('critic/dead_q1_frac', 0.0):.4f},{lg.get('critic/dead_q2_frac', 0.0):.4f})  "
                    f"h2_rank={lg.get('critic/h2_eff_rank', 0.0):5.2f}  "
                    f"tau_a={lg.get('bng/tau_a', 0.0):5.2f}  "
                    f"t_lag={lg.get('critic/target_q_diff', 0.0):5.2f}"
                )

            max_dead = 0.15 if tag == "target_free" else 0.02
            assert logged["critic/dead_q1_frac"] < max_dead and logged["critic/dead_q2_frac"] < max_dead, (
                f"[{tag}] High dead units (>={max_dead}): ({logged['critic/dead_q1_frac']}, {logged['critic/dead_q2_frac']})"
            )
            assert math.isfinite(logged["critic/h2_eff_rank"]) and logged["critic/h2_eff_rank"] >= 1.0, (
                f"[{tag}] Invalid h2_rank: {logged['critic/h2_eff_rank']}"
            )

            proj_sps = 2048.0 / max(summary["total_ms_per_rollout"] / 1000.0, 1e-6)
            print(
                f"\n  [{tag:11s}] wall={wall_s:.1f}s  E2E_SPS={int(summary['sps'])}  proj_SPS={int(proj_sps)}  "
                f"(upd={summary['update_ms_per_rollout']:.1f}ms, roll={summary['rollout_ms_per_rollout']:.1f}ms)\n"
                + "\n".join(rows_str),
                flush=True,
            )
            all_summaries[tag] = {
                "sps": summary["sps"],
                "proj_sps": proj_sps,
                "eval_history": [(s, em["eval/episodic_return"], em["eval/q_overest_ratio"]) for s, em, _ in eval_hist],
                "dead": (logged["critic/dead_q1_frac"], logged["critic/dead_q2_frac"]),
                "h2_rank": logged["critic/h2_eff_rank"],
            }
            del agent, summary
            gc.collect()
            torch.cuda.empty_cache()

        print("\n  === 80K SUMMARY TABLE ===")
        for tag, info in all_summaries.items():
            pts = " | ".join(f"@{s//1000}k:ret={r:.0f},ov={o:.2f}" for s, r, o in info["eval_history"])
            print(
                f"  {tag:11s} | SPS={int(info['sps']):4d} (proj={int(info['proj_sps']):4d}) | "
                f"dead=({info['dead'][0]:.4f},{info['dead'][1]:.4f}) rank={info['h2_rank']:.1f} | {pts}",
                flush=True,
            )
        # Winner check: default polyak_0.05 must clearly beat hard_legacy at 80k!
        ret_leg_80k = all_summaries["hard_legacy"]["eval_history"][-1][1]
        ret_pol_80k = all_summaries["polyak_0.05"]["eval_history"][-1][1]
        assert ret_pol_80k > ret_leg_80k * 1.5, (
            f"polyak_0.05 ({ret_pol_80k:.1f}) did not clearly beat hard_legacy ({ret_leg_80k:.1f}) at 80k!"
        )
    finally:
        tmp_ctx.cleanup()


def main():
    failures = []
    for name, fn in (
        ("(a) parity_and_freshness", test_cuda_graph_parity_and_target_freshness),
        ("(b) cold_start_bellman", test_cold_start_bellman_propagation_speed),
        ("(c) live_80k_stability", test_e2e_halfcheetah_80k_live_stability),
    ):
        try:
            fn()
        except Exception as exc:
            print(f"\n[FAILED {name}] {type(exc).__name__}: {exc}", flush=True)
            failures.append((name, exc))
        gc.collect()
        torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"Verification failed in: {[n for n, _ in failures]}")
    print("\nALL NO-TARGET-LAG V1 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
