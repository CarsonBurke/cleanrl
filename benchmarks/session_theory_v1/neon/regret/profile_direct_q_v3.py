"""15s GPU profile: Direct-Q ONLY (flat-packed, autocast BF16 vs TF32, W=256 vs W=128, u_q_dq in {1,2,4}) + Plain ONLY (Dh=8)."""
import os
import sys
import time

import torch
import torch._dynamo
import torch.nn.functional as F

torch._dynamo.config.trace_autograd_ops = True

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v1 import Box  # noqa: E402
from cleanrl.one_life_sobolev_v2 import FlatLayout, adam_flat_1, mlp_fwd_and_bwd_input, mlp_fwd_only  # noqa: E402
from cleanrl.shared.graph_step import capture_steps  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

DEV = torch.device("cuda")
O, A, AW, B, Dh, H = 17, 6, 128, 256, 8, 30


def mlp_fwd_amp(Ws, bs, lws, lbs, x: torch.Tensor) -> torch.Tensor:
    h = x
    for l in range(len(lws)):
        u = torch.bmm(h, Ws[l]) + bs[l]
        g = F.layer_norm(u, (u.shape[-1],)) * lws[l] + lbs[l]
        h = F.silu(g)
    return torch.bmm(h, Ws[-1]) + bs[-1]


def bench_dq_only(W: int, u_q_dq: int, use_amp: bool, n_iters: int = 300):
    torch.cuda.empty_cache()
    Dq = Dh * H
    q_lay = FlatLayout(O + A, (W, W, W), 1)
    act_lay = FlatLayout(O, (AW, AW), A)
    q_P = (torch.randn(Dq, q_lay.total, device=DEV) * 0.02).requires_grad_(True)
    q_targ = q_P.detach().clone()
    q_m1, q_m2 = torch.zeros_like(q_P), torch.zeros_like(q_P)
    act_P = torch.randn(Dh, act_lay.total, device=DEV) * 0.02
    sc_P = act_P.clone().requires_grad_(True)
    scm1, scm2 = torch.zeros_like(sc_P), torch.zeros_like(sc_P)
    pow_q, pow_a = torch.ones(2, device=DEV), torch.ones(2, device=DEV)

    N_buf = 20000
    life_s = torch.randn(Dh, N_buf, O, device=DEV)
    life_a = torch.randn(Dh, N_buf, A, device=DEV).clamp(-1, 1)
    life_sn = torch.randn(Dh, N_buf, O, device=DEV)
    life_r = torch.randn(Dh, N_buf, device=DEV)
    idx_q = torch.randint(0, N_buf, (u_q_dq, Dh, H, B), device=DEV)
    idx_a = torch.randint(0, N_buf, (2, Dh, B), device=DEV)
    z_nx = torch.randn(u_q_dq, Dh, H - 1, B, A, device=DEV)
    e_act = torch.randn(2, Dh, B, A, device=DEV) * 0.1
    l3 = torch.arange(Dh, device=DEV)[:, None, None]
    l2 = torch.arange(Dh, device=DEV)[:, None]

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def dq_step(ix_q, zn):
        pow_q[0].mul_(0.9); pow_q[1].mul_(0.999)
        b1i, b2is = 1.0 / (1.0 - pow_q[0]), torch.rsqrt(1.0 - pow_q[1])
        sq, aq, snq, rq = life_s[l3, ix_q], life_a[l3, ix_q], life_sn[l3, ix_q[:, 1:]], life_r[l3, ix_q]
        with torch.no_grad():
            mu_n = mlp_fwd_only(*act_lay.unpack(act_P), snq.reshape(Dh, (H - 1) * B, O)).clamp(-1, 1).view(Dh, H - 1, B, A)
            an = (mu_n + 0.1 * zn).clamp(-1, 1)
            xn = torch.cat((snq, an), -1).reshape(Dh * (H - 1), B, O + A)
            qt_sub = q_targ.view(Dh, H, -1)[:, : H - 1].reshape(Dh * (H - 1), -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                qn = mlp_fwd_amp(*q_lay.unpack(qt_sub), xn).float().view(Dh, H - 1, B)
            yq = (rq + torch.cat((torch.zeros(Dh, 1, B, device=DEV), qn), dim=1)).reshape(Dq, B)
        xq = torch.cat((sq, aq), -1).reshape(Dq, B, O + A)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pq = mlp_fwd_amp(*q_lay.unpack(q_P), xq).float().squeeze(-1)
        (gq,) = torch.autograd.grad(0.5 * (pq - yq).square().mean(1).sum(), (q_P,))
        with torch.no_grad():
            adam_flat_1(q_P, gq, q_m1, q_m2, b1i, b2is, 3e-4, 10.0)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def a_step(ix_a, ea):
        pow_a[0].mul_(0.9); pow_a[1].mul_(0.999)
        b1i, b2is = 1.0 / (1.0 - pow_a[0]), torch.rsqrt(1.0 - pow_a[1])
        s_a = life_s[l2, ix_a]
        with torch.no_grad():
            m_a = mlp_fwd_only(*act_lay.unpack(act_P), s_a).clamp(-1, 1)
            u_raw = m_a + ea
            u_cl = u_raw.clamp(-1, 1)
            qH = q_targ.view(Dh, H, -1)[:, H - 1].contiguous()
            _, dq = mlp_fwd_and_bwd_input(*q_lay.unpack(qH), torch.cat((s_a, u_cl), -1), torch.ones(Dh, B, 1, device=DEV))
            g_a = dq[:, :, O:] * (u_raw.abs() < 1.0).float()
        sc = Box.apply(mlp_fwd_only(*act_lay.unpack(sc_P), s_a))
        d_a = sc - m_a
        (gsc,) = torch.autograd.grad((0.5 * d_a.square() - 0.1 * g_a * d_a).sum(-1).mean(1).sum(), (sc_P,))
        with torch.no_grad():
            adam_flat_1(sc_P, gsc, scm1, scm2, b1i, b2is, 3e-4, 0.5)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def tail():
        with torch.no_grad():
            q_targ.lerp_(q_P.detach(), 0.10)
            act_P.lerp_(sc_P.detach(), 0.01)

    def turn():
        for u in range(u_q_dq):
            dq_step(idx_q[u], z_nx[u])
        for u in range(2):
            a_step(idx_a[u], e_act[u])
        tail()

    g = capture_steps([turn], optimizers=[], state_tensors=[q_P, q_targ, q_m1, q_m2, act_P, sc_P, scm1, scm2, pow_q, pow_a], warmup=3)[0]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        g.replay()
    torch.cuda.synchronize()
    ms = 1000.0 * (time.perf_counter() - t0) / n_iters
    print(f"  [DQ-ONLY] W={W:3d} u_q={u_q_dq} {'AMP-BF16' if use_amp else 'TF32    '}: {ms:5.2f} ms/turn -> 100k = {ms*100/60:4.2f} min ({1000/ms:5.0f} t/s/life) | peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)


def main():
    configure_runtime()
    print("=== DIRECT-Q ONLY FLAT-PACKED AMP-BF16 vs TF32 PROFILE (H=30, M=1, Dh=8, indep per-reach draws) ===", flush=True)
    for W, u_q_dq, amp in (
        (256, 1, False),
        (256, 1, True),
        (256, 2, True),
        (256, 4, True),
        (128, 1, True),
        (128, 2, True),
        (128, 4, True),
    ):
        bench_dq_only(W, u_q_dq, amp)


if __name__ == "__main__":
    main()
