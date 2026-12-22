"""Unit tests for MS-GRPO Fork 2E: Physics-Factored Batch-History TD(0) Q + All-Actions Beta PPO."""
import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Beta

from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import ActorOnlyAgent, DeepKernelKDALSTD
from cleanrl.msgrpo.msgrpo_kda_physq_v1 import (
    Args,
    TwinPhysicsModel,
    _build_next_obs_tn,
    _renorm_obs,
    evaluate_factored_q_and_diagnostics,
    ppo_all_actions_actor_loss,
)


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def test_twin_physics_model_recovery_boundary_next_obs_and_factored_q_h1_h3():
    """Verify: (1) exact boundary next_obs, (2) high OOS R^2 on Delta_s & raw_r, (3) H=1 & H=3 factored Q + RLOO."""
    torch.manual_seed(0)
    T, N, obs_dim, act_dim = 64, 8, 17, 6
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim))
    kda_lstd = DeepKernelKDALSTD(obs_dim=obs_dim, num_steps=T, gamma=0.99, gae_lambda=0.95, feat_dim=32, hidden_dim=32)
    dyn = TwinPhysicsModel(obs_dim=obs_dim, act_dim=act_dim, hidden=128)
    opt = torch.optim.AdamW(dyn.parameters(), lr=3e-3, weight_decay=1e-4)

    # 1. Exact boundary next_obs construction
    obs_b = torch.randn(T, N, obs_dim)
    tail_b = torch.randn(N, obs_dim)
    b_slots = torch.tensor([5 * N + 2, 12 * N + 7], dtype=torch.long)
    b_obs = torch.randn(2, obs_dim)
    nobs_b = _build_next_obs_tn(obs_b, tail_b, b_obs, b_slots)
    torch.testing.assert_close(nobs_b[0], obs_b[1])
    torch.testing.assert_close(nobs_b[-1], tail_b)
    torch.testing.assert_close(nobs_b[5, 2], b_obs[0])
    torch.testing.assert_close(nobs_b[12, 7], b_obs[1])

    # 2. Synthetic MuJoCo-like physics (small pos deltas + larger vel deltas + quadratic torque reward!)
    W_s = torch.randn(obs_dim, obs_dim) * 0.05
    W_a = torch.randn(act_dim, obs_dim) * 0.2
    W_a[:, : obs_dim // 2] *= 0.1  # 10x smaller position deltas than velocity deltas!

    def make_phys_batch():
        s0 = torch.randn(T, N, obs_dim)
        alp = torch.full((T, N, act_dim), 25.0)
        bet = torch.full((T, N, act_dim), 25.0)
        nat = Beta(alp, bet).sample().clamp(1e-6, 1.0 - 1e-6)
        a_env = agent.action_low + nat * agent.action_scale
        ds = s0 @ W_s + a_env @ W_a + 0.02 * torch.sin(s0)
        s1 = (s0 + ds).clamp(-10.0, 10.0)
        r_raw = 3.0 + 1.5 * s1[..., -1] - 0.1 * a_env.pow(2).sum(dim=-1)
        terms = torch.zeros(T, N)
        return s0, s1, nat, a_env, alp, bet, ds, r_raw, terms

    s0, s1, nat, a_env, alp, bet, ds, r_raw, terms = make_phys_batch()
    B = T * N
    s0_f, a_f, ds_f, r_f, t_f = s0.reshape(B, obs_dim), a_env.reshape(B, act_dim), ds.reshape(B, obs_dim), r_raw.reshape(B), terms.reshape(B)
    dyn.update_scales(ds_f, r_f)
    inv_ds = 1.0 / ds_f.std(dim=0, unbiased=False).clamp(min=0.02)
    inv_r = 1.0 / r_f.std(unbiased=False).clamp(min=0.1)

    for _ in range(120):
        loss = dyn.loss_step(
            s0_f.unsqueeze(0).expand(2, -1, -1), a_f.unsqueeze(0).expand(2, -1, -1),
            ds_f.unsqueeze(0).expand(2, -1, -1), r_f.unsqueeze(0).expand(2, -1),
            t_f.unsqueeze(0).expand(2, -1), inv_ds, inv_r, huber_delta=2.0,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    # 3. Evaluate strictly OOS on UNSEEN batch for BOTH H=1 (exact TD(0) Q) and H=3 (3-step lookahead)
    s0_e, s1_e, nat_e, _, alp_e, bet_e, _, r_e, _ = make_phys_batch()
    w_loo = torch.randn(N, kda_lstd.feat_dim) * 0.1
    # Construct true oracle 1-step ADVANTAGE a1_true = Q_true(s0, a) - Q_true(s0, mu) for exact correlation check
    with torch.no_grad():
        v1_true = torch.einsum("nd,tnd->tn", w_loo, kda_lstd.encode(s1_e))
        q1_true = r_e * 0.1 + 0.99 * v1_true
        ds_mu = s0_e @ W_s + 0.02 * torch.sin(s0_e)
        s1_mu = (s0_e + ds_mu).clamp(-10.0, 10.0)
        r_mu = 3.0 + 1.5 * s1_mu[..., -1]
        v1_mu = torch.einsum("nd,tnd->tn", w_loo, kda_lstd.encode(s1_mu))
        a1_true = q1_true - (r_mu * 0.1 + 0.99 * v1_mu)

    for H in (1, 3):
        args = Args(horizon_h=H, k_actions=8, q_alpha=0.7)
        diag, a_q_real, a_k_flat, adv_k_flat = evaluate_factored_q_and_diagnostics(
            agent, kda_lstd, dyn, s0_e, s1_e, r_e, nat_e, alp_e, bet_e, w_loo, a1_true, cur_rew_inv_std=0.1, args=args
        )
        assert diag["r2_ds_oos"].item() > 0.93, f"H={H}: expected r2_ds_oos > 0.93, got {diag['r2_ds_oos'].item()}"
        assert diag["r2_r_oos"].item() > 0.95, f"H={H}: expected r2_r_oos > 0.95, got {diag['r2_r_oos'].item()}"
        assert a_k_flat.shape == (8, B, act_dim)
        assert adv_k_flat.shape == (8, B)
        assert adv_k_flat.mean(dim=0).abs().max().item() < 1e-5
        assert torch.isfinite(diag["v_act_lipschitz"]) and diag["v_act_lipschitz"].item() >= 0.0
        assert torch.isfinite(diag["corr_aq_gae"])
        if H == 1:
            assert diag["corr_aq_gae"].item() > 0.75, f"expected near-oracle corr_aq_gae > 0.75, got {diag['corr_aq_gae'].item()}"
            assert diag["corr_vnext_gae"].item() > 0.65, f"expected high corr_vnext_gae > 0.65, got {diag['corr_vnext_gae'].item()}"
            assert diag["corr_r_gae"].item() > 0.05, f"expected positive corr_r_gae > 0.05, got {diag['corr_r_gae'].item()}"


def test_rollout_transfer_lstd_unpacking_and_dyn_ring_buf_non_aliasing_cuda():
    """Integration test catching solve_loo_lstd unpacking, RolloutTransfer scalar raw_rewards, and ring-buf aliasing."""
    from collections import deque
    from cleanrl.shared.rollout_transfer import RolloutTransfer

    torch.manual_seed(9)
    device = torch.device("cuda")
    T, N, obs_dim, act_dim = 16, 4, 11, 4
    kda_lstd = DeepKernelKDALSTD(obs_dim=obs_dim, num_steps=T, gamma=0.99, gae_lambda=0.95, feat_dim=24, hidden_dim=24).to(device)
    transfer = RolloutTransfer(
        T, N, (obs_dim,), device,
        fields={
            "observations": (obs_dim,),
            "raw_observations": (obs_dim,),
            "native_actions": (act_dim,),
            "raw_rewards": (),
        },
    )
    v_ring = deque()
    dyn_ring = deque()
    try:
        for it in range(2):
            for step in range(T):
                obs = np.random.randn(N, obs_dim).astype(np.float32)
                nat = np.full((N, act_dim), 0.5, dtype=np.float32)
                rew = np.ones(N, dtype=np.float32)
                terms = np.zeros(N, dtype=bool)
                if it == 0 and step == 3:
                    terms[1] = True
                truncs = np.zeros(N, dtype=bool)
                transfer.push(step, rew, terms, truncs, observations=obs, raw_observations=obs, native_actions=nat, raw_rewards=rew)
            batch = transfer.upload()
            assert batch.fields["raw_rewards"].shape == (T, N)
            obs_tn = batch.fields["observations"].clone()
            tail_obs = torch.zeros((N, obs_dim), device=device)
            empty_trunc = torch.empty((0, obs_dim), device=device)
            empty_slots = torch.empty((0,), dtype=torch.long, device=device)
            (vals, _, _, w_loo, min_sv), (r_int, v_int_pack, _, _) = kda_lstd.solve_loo_lstd(
                obs_tn, tail_obs, empty_trunc, empty_slots,
                batch.rewards, batch.terminations, batch.truncations,
                v_ring, 0.5, 1.0, epistemic_coef=0.05, epistemic_lambda=0.1,
            )
            assert vals.shape == (T, N) and torch.isfinite(min_sv)
            if it == 1:
                assert r_int is not None and v_int_pack is not None
            v_ring.append({
                "obs": obs_tn, "tail_obs": tail_obs, "trunc_obs": empty_trunc, "trunc_slots": empty_slots,
                "rewards": batch.rewards.clone(), "terms": batch.terminations.clone(),
                "truncs": batch.truncations.clone(), "gae_returns": vals.clone(), "rew_inv_std": 1.0,
            })
            t_c_f = batch.terminations.reshape(T * N).clone()
            dyn_ring.append({"terms": t_c_f})
        # Iter 0 had a single termination at (step=3, env=1); iter 1 upload MUST NOT have overwritten dyn_ring[0]!
        assert dyn_ring[0]["terms"].sum().item() == 1.0
        assert dyn_ring[1]["terms"].sum().item() == 0.0
    finally:
        transfer.close()


def test_compiled_reduce_overhead_physq_actor_and_eager_dyn_cuda():
    """Verify compiled reduce-overhead All-Actions actor + eager TwinPhysicsModel + GPU renorm on CUDA."""
    torch.manual_seed(4)
    device = torch.device("cuda")
    B, obs_dim, act_dim, K = 128, 17, 6, 8
    args = Args(q_alpha=0.7, horizon_h=3, k_actions=K)
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim)).to(device)
    dyn = TwinPhysicsModel(obs_dim=obs_dim, act_dim=act_dim, hidden=128).to(device)
    actor_opt = torch.optim.Adam(agent.parameters(), lr=1e-3, fused=True)
    dyn_opt = torch.optim.AdamW(dyn.parameters(), lr=1e-3, fused=True)

    def a_fn(o, n, lp, ar, ak, lpk, advk, ek):
        return ppo_all_actions_actor_loss(agent, o, n, lp, ar, ak, lpk, advk, ek, args)

    c_a = torch.compile(a_fn, mode="reduce-overhead", fullgraph=True, dynamic=False)

    raw_obs = torch.randn(B, obs_dim, device=device) * 3.0 + 1.5
    mu_t = raw_obs.mean(dim=0)
    inv_std_t = 1.0 / (raw_obs.std(dim=0) + 1e-4)
    obs = _renorm_obs(raw_obs, mu_t, inv_std_t)
    assert obs.abs().max().item() <= 10.0

    with torch.no_grad():
        alp, bet = agent.get_policy(obs)
        nat = Beta(alp, bet).sample().clamp(1e-6, 1.0 - 1e-6)
        old_lp = agent.action_logprob(alp, bet, nat)
        a_k = Beta(alp, bet).sample((K,)).clamp(1e-6, 1.0 - 1e-6)
        old_lp_k = (Beta(alp.unsqueeze(0), bet.unsqueeze(0)).log_prob(a_k) - agent.log_action_scale).sum(-1)

    adv_r = torch.randn(B, device=device) * 0.1
    adv_k = torch.randn(K, B, device=device) * 0.05
    adv_k = adv_k - adv_k.mean(dim=0, keepdim=True)
    eta_k = torch.tensor(0.7, device=device)

    for _ in range(4):
        torch.compiler.cudagraph_mark_step_begin()
        loss, metrics = c_a(obs, nat, old_lp, adv_r, a_k, old_lp_k, adv_k, eta_k)
        actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
        assert torch.isfinite(gn) and gn.item() > 0.0
        assert torch.isfinite(metrics).all()
        actor_opt.step()

    # Eager GPU dyn update check
    ds_t = torch.randn(2, B, obs_dim, device=device) * 0.1
    r_t = torch.randn(2, B, device=device)
    t_t = torch.zeros(2, B, device=device)
    dyn.update_scales(ds_t[0], r_t[0])
    inv_ds = 1.0 / ds_t[0].std(dim=0, unbiased=False).clamp(min=0.02)
    inv_r = 1.0 / r_t[0].std(unbiased=False).clamp(min=0.1)
    for _ in range(4):
        dl = dyn.loss_step(
            obs.unsqueeze(0).expand(2, -1, -1), (2.0 * nat - 1.0).unsqueeze(0).expand(2, -1, -1),
            ds_t, r_t, t_t, inv_ds, inv_r, 2.0,
        )
        dyn_opt.zero_grad(set_to_none=True)
        dl.backward()
        gn = torch.nn.utils.clip_grad_norm_(dyn.parameters(), 0.5)
        assert torch.isfinite(gn) and gn.item() > 0.0
        dyn_opt.step()
