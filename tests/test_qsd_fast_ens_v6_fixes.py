"""Contracts for qsd_fast_ens_v6's two engine parity fixes.

1. fp32 Q readout: at Q ~ 1400 (fp16 ULP 1) per-head paired gains of |dQ| ~ 0.05 from the fp16 head
   chain match an all-fp32 reference within 1%; the old fp16 readout quantizes most of them to zero.
2. LAP priority update overwrites sampled rows like q_sale_hist_v1's scatter_reduce(amax,
   include_self=False): duplicates take their batch max, priorities can decrease, block sums move by
   the signed effective delta.
"""
import importlib.util
import os
from pathlib import Path

import pytest
import torch

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v1 import PackedTwinCritic
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import Critic, Encoder
from cleanrl.shared.runtime import configure_runtime

_TRAINER = Path(os.environ.get(
    "QSD_FAST_ENS_TRAINER",
    str(Path(__file__).resolve().parents[1] / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_v6.py"),
))
_spec = importlib.util.spec_from_file_location(f"cleanrl.{_TRAINER.stem}", _TRAINER)
ens = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ens)

DEVICE = torch.device("cuda")
S_DIM, A_DIM, HEADS = 17, 6, 8


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)


def head_values(encoder, critic, states, actions, dtype):
    _, zsa1, q0_s, q1_zs = ens.precompute_ensemble_state_terms(encoder, critic, states, dtype=dtype)
    with torch.no_grad():
        return ens.eval_heads_from_terms(
            encoder, critic, actions, zsa1, q0_s, q1_zs, state_dim=S_DIM, zs_dim=256, dtype=dtype,
        ).double()


def test_fp32_readout_keeps_small_gains_at_large_q():
    torch.manual_seed(0)
    encoder = Encoder(S_DIM, A_DIM).to(DEVICE)
    critic = ens.PackedEnsembleCritic(PackedTwinCritic(Critic(S_DIM, A_DIM, 256, 256)), S_DIM, A_DIM, 256, 256, HEADS, 0.0, 64, 1).to(DEVICE)
    with torch.no_grad():
        critic.q3_b += 1400.0
    n = 2048
    states = torch.randn(n, S_DIM, device=DEVICE)
    base = 1.6 * torch.rand(n, A_DIM, device=DEVICE) - 0.8
    direction = torch.nn.functional.normalize(torch.randn(n, A_DIM, device=DEVICE), dim=-1)
    probe = head_values(encoder, critic, states, torch.stack((base, base + 1e-2 * direction)), torch.float32)
    step = 1e-2 * 0.05 / (probe[1] - probe[0]).square().mean().sqrt().item()  # linear regime: RMS |dQ| = 0.05
    actions = torch.stack((base, base + step * direction))

    q32 = head_values(encoder, critic, states, actions, torch.float32)
    q16 = head_values(encoder, critic, states, actions, torch.float16)
    assert 1300 < q32.mean().item() < 1500
    g32, g16 = q32[1] - q32[0], q16[1] - q16[0]  # [N, K]
    rms = g32.square().mean().sqrt().item()
    assert 0.04 < rms < 0.06
    # Per-head gains: the state-mean (what paired_gains feeds the trust) and every row, relative to RMS.
    head_err = ((g16.mean(0) - g32.mean(0)).abs() / g32.mean(0).abs().clamp_min(1e-3 * rms)).max().item()
    row_err = ((g16 - g32).square().mean().sqrt() / rms).item()
    assert head_err < 0.01, f"per-head mean gain rel err {head_err:.4f}"
    assert row_err < 0.01, f"per-row gain rel RMS err {row_err:.4f}"
    assert (g16 == 0).float().mean().item() < 0.01

    # What the v4 fp16 readout returned: Q rounded to fp16, ULP 1 at 1400, so most gains vanish.
    old = q16.half().double()
    assert ((old[1] - old[0]) == 0).double().mean().item() > 0.5


def reference_update(raw, eff, rec, idx, td, min_prio, lap_alpha):
    p = td[:, :2].abs().amax(1).clamp_min(min_prio).pow(lap_alpha)
    raw = raw.clone().scatter_reduce_(0, idx, p, reduce="amax", include_self=False)
    eff = eff.clone().scatter_reduce_(0, idx, p * rec[idx], reduce="amax", include_self=False)
    return raw, eff, eff.view(-1, 256).sum(1)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_priority_overwrite_matches_scatter_reduce(seed):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    cap, B, min_prio, lap_alpha = 256 * 64, 256, 1.0, 0.4
    raw = 1.0 + 9.0 * torch.rand(cap, device=DEVICE, generator=gen)  # large old priorities: updates decrease many
    rec = 0.5 + 0.5 * torch.rand(cap, device=DEVICE, generator=gen)
    eff = raw * rec
    bsum = eff.view(-1, 256).sum(1)
    start = raw.clone()
    for step in range(4):
        # Heavy duplication: 256 draws from 300 rows (several clustered in one block), plus one 8x repeat.
        idx = torch.randint(0, 300, (B,), device=DEVICE, generator=gen) * 37 % cap
        idx[:8] = idx[100]
        td = torch.randn(B, HEADS, device=DEVICE, generator=gen).abs() * (3.0 if step % 2 else 0.3)  # fwd stores |td|
        tgt = torch.randn(B, device=DEVICE, generator=gen)
        ref_raw, ref_eff, ref_bsum = reference_update(raw, eff, rec, idx, td, min_prio, lap_alpha)
        rmin, rmax = torch.full((1,), 1e9, device=DEVICE), torch.full((1,), -1e9, device=DEVICE)
        td_ms = torch.zeros((), device=DEVICE)
        ens._ens_update_priorities_kernel[(1,)](
            idx, td, tgt, raw.view(torch.int32), eff.view(torch.int32), rec, bsum, rmin, rmax, td_ms,
            min_prio, lap_alpha, 0.01, B=B, NH=HEADS, NHP=HEADS,
        )
        assert torch.allclose(raw, ref_raw, rtol=2e-6, atol=0), (raw - ref_raw).abs().max().item()  # exp(log*a) vs pow ULPs
        assert torch.allclose(eff, ref_eff, rtol=4e-6, atol=0), (eff - ref_eff).abs().max().item()
        assert torch.allclose(bsum, ref_bsum, rtol=1e-5, atol=1e-4), (bsum - ref_bsum).abs().max().item()
        assert rmin.item() == tgt.min().item() and rmax.item() == tgt.max().item()
        assert torch.allclose(td_ms, 0.01 * td.square().mean())
    # Sampled rows were lowered (the old atomic_max never lowered a priority).
    assert (raw < start).sum().item() > 100
