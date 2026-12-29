"""Diagnose why direct Q_30(s,a) jumped +0.46/+0.61 cos on life 3 (p2) over rb_body + Q_29(s2_body, mu_1(s2_body)).

Zero new training, ~20s GPU diagnostic across repeats 1-3 loading:
  - our saved Q_29, Q_30 from /var/tmp/oab/neon/one_life_sobolev_v2/finished_q_old_rows_v1_r{1,2,3}.pt
  - Lead's saved moving q1_path, q1_fresh, fresh from /var/tmp/oab/lead/old_rows_q_v1_r{1,2,3}.pt
Separates body_fresh landing error (s2_body vs s_next_REAL) from query form (mu_1 vs E_{a'} vs direct Q_30(s,a))
on the exact same 1,000 held-out episodes of today's actor (k = 30).

Pre-registered prediction BEFORE running:
  - If body_fresh landing error caused the p2 drop, then r_REAL + E[Q_29(s_next_REAL, a')] jumps from
    qf_path_E (.06) / qf_fresh_E (.52) up to ~.65 / ~.85 on p2, AND Lead's moving q1_path / q1_fresh
    direct Q_30(s,a) also jump sharply on p2 (75%).
  - Also check direct Q_30(s,a) of finished Q vs moving Q (q1_path_dir, q1_fresh_dir) to keep the moving-vs-finished
    comparison 100% apples-to-apples on BOTH queries (body+Q_29 AND direct Q_30)!
"""
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
import mid_reach_critic_v1 as mr  # noqa: E402
import one_step_miss_v1 as miss  # noqa: E402

fa, DEV, L = mr.fa, mr.DEV, mr.L
H, KH = 30, 30
LAY_Q = FlatLayout(fa.O_DIM + fa.A_DIM, (fa.W_DIM,) * 3, 1)
LAY_LEAD = FlatLayout(17 + 3 + 1 + 6, (fa.W_DIM,) * 3, 1)


def main():
    t0 = time.time()
    fa.configure_runtime()
    live, act = miss.live, miss.live["act_lay"]
    P1 = live["act_P"].detach()
    theta = P1.clone().requires_grad_(True)
    mean_act = lambda th, s: fa.mlp_fwd_only(*act.unpack(th), miss.norm(s)).clamp(-1, 1)
    blay = fa.LAY_BODY.unpack(torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=DEV, weights_only=False)["body_fresh"].to(DEV))
    cl = torch.load(f"{fa.SAVE_ROOT}/frozen_c_level_inv_h2_1M.pt", map_location=DEV, weights_only=False)
    va = [fa.LAY_VA.unpack(cl[k].to(DEV)) for k in ("vA_f0", "vA_f1")]
    data = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]

    # Load all 3 repeats' weights at once so we pass through the 1,000 episodes ONCE!
    q29_r, q30_r, lead_r = [], [], []
    for rep in (1, 2, 3):
        nd = torch.load(f"{fa.SAVE_ROOT}/finished_q_old_rows_v1_r{rep}.pt", map_location=DEV, weights_only=False)
        ld = torch.load(f"/var/tmp/oab/lead/old_rows_q_v1_r{rep}.pt", map_location=DEV, weights_only=False)
        q29_r.append([LAY_Q.unpack(nd["Q_29"][i * L : (i + 1) * L].contiguous()) for i in range(2)])
        q30_r.append([LAY_Q.unpack(nd["Q_30"][i * L : (i + 1) * L].contiguous()) for i in range(2)])
        # Lead ARMS order: ("untold", "told_age", "fresh", "v1_path", "q1_path", "q1_fresh") -> indices 2, 4, 5
        lavg = ld["avg"].to(DEV)
        lead_r.append({
            "fresh": LAY_LEAD.unpack(lavg[2 * L : 3 * L].contiguous()),
            "q1_path": LAY_LEAD.unpack(lavg[4 * L : 5 * L].contiguous()),
            "q1_fresh": LAY_LEAD.unpack(lavg[5 * L : 6 * L].contiguous()),
        })

    # Queries per repeat (11 queries -> 33 total + truth + body):
    Q_SPECS = [
        "qf_path_body_mu",
        "qf_path_real_mu",
        "qf_path_real_E",
        "qf_path_dir30",
        "qf_fresh_body_mu",
        "qf_fresh_real_mu",
        "qf_fresh_real_E",
        "qf_fresh_dir30",
        "q1_path_dir30",
        "q1_fresh_dir30",
        "fresh_V_real",
    ]
    n_q = len(Q_SPECS)
    NB, EB, T = 20, 50, 900
    blk = torch.zeros(NB, 2 + 3 * n_q, 2, L, theta.shape[1], dtype=torch.float64)
    gen_ev = torch.Generator(device=DEV).manual_seed(17500)

    def eval_q_exp(lay, s, ns, mu):
        acc = torch.zeros(L, s.shape[1], device=DEV, dtype=torch.float32)
        for _ in range(4):
            z = torch.randn(L, s.shape[1], fa.A_DIM, generator=gen_ev, device=DEV)
            for sgn in (1.0, -1.0):
                acc.add_(mlp_fwd_only(*lay, torch.cat((ns, (mu + (sgn * fa.SIG) * z).clamp(-1, 1)), -1)).squeeze(-1))
        return acc / 8.0

    def eval_lead_q(lay, ns, a_in, h_val: float, use_act: bool):
        n = ns.shape[1]
        hf = torch.full((L, n, 1), h_val, device=DEV)
        a_feat = a_in if use_act else torch.zeros(L, n, fa.A_DIM, device=DEV)
        x = torch.cat((ns, mr.feat_h(hf, float(H)), torch.zeros(L, n, 1, device=DEV), a_feat), -1)
        return h_val * mlp_fwd_only(*lay, x).squeeze(-1)

    for b in range(NB):
        s_e, a_e, r_e = (data[k][:, b * EB : (b + 1) * EB].to(DEV) for k in "SAR")
        pr = torch.zeros(L, EB, 1001, device=DEV, dtype=torch.float64)
        pr[:, :, 1:] = r_e.double().cumsum(-1)
        s = s_e[:, :, :T].reshape(L, EB * T, 17)
        s_real_nx = s_e[:, :, 1 : T + 1].reshape(L, EB * T, 17)
        a = a_e[:, :, :T].reshape(L, EB * T, 6)
        r_real = r_e[:, :, :T].reshape(L, EB * T)

        with torch.no_grad():
            ns = miss.norm(s).clamp(-10, 10)
            ns_rx = miss.norm(s_real_nx).clamp(-10, 10)
            mu_s = mean_act(theta, s)
            mu_rx = mean_act(theta, s_real_nx)
            sc = mr.clipped_gauss_rb_score(a, mu_s, fa.SIG)
            x = torch.cat((miss.norm(s), torch.full((L, EB * T, 1), KH / 1000.0, device=DEV)), -1)
            base = [KH * fa.mlp_fwd_only(*v, x).squeeze(-1) for v in va]
            b0 = base[1] if (b + 1) * EB <= 450 else base[0] if (b + 1) * EB <= 900 else (base[0] + base[1]) / 2
            body = fa.mlp_fwd_only(*blay, torch.cat((miss.norm(s), a), -1)) * live["ys"] + live["ym"]
            s2_b, rb_b = s + body[..., :17], body[..., 17]
            ns_b = miss.norm(s2_b).clamp(-10, 10)
            mu_b = mean_act(theta, s2_b)

            vals = [(pr[:, :, KH : T + KH] - pr[:, :, :T]).float().reshape(L, -1) - b0, rb_b]
            for ri in range(3):
                for ai in (0, 1):
                    l29, l30 = q29_r[ri][ai], q30_r[ri][ai]
                    q29_s = mlp_fwd_only(*l29, torch.cat((ns, mu_s), -1)).squeeze(-1)
                    vals.append(rb_b + mlp_fwd_only(*l29, torch.cat((ns_b, mu_b), -1)).squeeze(-1) - q29_s)
                    vals.append(r_real + mlp_fwd_only(*l29, torch.cat((ns_rx, mu_rx), -1)).squeeze(-1) - q29_s)
                    vals.append(r_real + eval_q_exp(l29, s_real_nx, ns_rx, mu_rx) - q29_s)
                    vals.append(mlp_fwd_only(*l30, torch.cat((ns, a), -1)).squeeze(-1) - mlp_fwd_only(*l30, torch.cat((ns, mu_s), -1)).squeeze(-1))
                # Lead moving q1_path, q1_fresh queried DIRECTLY at h=30 (body-free!) + fresh V at real landing!
                vals.append(eval_lead_q(lead_r[ri]["q1_path"], ns, a, 30.0, True) - eval_lead_q(lead_r[ri]["q1_path"], ns, mu_s, 30.0, True))
                vals.append(eval_lead_q(lead_r[ri]["q1_fresh"], ns, a, 30.0, True) - eval_lead_q(lead_r[ri]["q1_fresh"], ns, mu_s, 30.0, True))
                vals.append(r_real + eval_lead_q(lead_r[ri]["fresh"], ns_rx, mu_rx, 29.0, False) - eval_lead_q(lead_r[ri]["fresh"], ns, mu_s, 29.0, False))
            vals = [vals[0]] + [v - v.mean(1, keepdim=True) for v in vals[1:]]

        for hf, sl in enumerate((slice(0, EB * T // 2), slice(EB * T // 2, EB * T))):
            mu = mean_act(theta, s[:, sl])
            for j, v in enumerate(vals):
                w = sc[:, sl] * v[:, sl, None]
                blk[b, j, hf] = torch.autograd.grad((mu * w).sum(), theta, retain_graph=j + 1 < len(vals))[0].double().cpu() / (EB * T // 2)

    ip = lambda u, v: 0.5 * ((u[0] * v[1]).sum(-1) + (u[1] * v[0]).sum(-1))
    tot = blk.sum(0) / NB
    g, h = tot[0], tot[1]
    gg, dgdg = ip(g, g).clamp(min=1e-9), ip(g - h, g - h).clamp(min=1e-9)

    # Reshape 3 repeats x n_q queries
    res = np.zeros((3, n_q, 10))
    for ri in range(3):
        for qi in range(n_q):
            q = tot[2 + ri * n_q + qi]
            c = ip(g, q) / (gg * ip(q, q).clamp(min=1e-9)).sqrt()
            m = (2 * ip(g - h, q - h) - ip(q - h, q - h)) / dgdg
            res[ri, qi, :4] = c.numpy()
            res[ri, qi, 4] = float(c.mean())
            res[ri, qi, 5:9] = m.numpy()
            res[ri, qi, 9] = float(m.mean())

    print(f"=== QUERY & BODY-ERROR DECOMPOSITION (3-repeat mean ± SE of repeats, k=30, {time.time()-t0:.1f}s) ===", flush=True)
    for qi, nm in enumerate(Q_SPECS):
        m = res[:, qi].mean(0)
        se = res[:, qi].std(0, ddof=1) / np.sqrt(3)
        print(
            f"  {nm:17s} cos [" + " ".join(f"{m[k]:+.2f}±{se[k]:.2f}" for k in range(4)) + f"] eq={m[4]:+.3f}±{se[4]:.3f} | "
            f"mends [" + " ".join(f"{m[5+k]:+.2f}±{se[5+k]:.2f}" for k in range(4)) + f"] eq={m[9]:+.3f}±{se[9]:.3f}",
            flush=True,
        )
    # Direct apples-to-apples comparison on direct Q_30(s,a): finished vs moving!
    print("\n=== APPLES-TO-APPLES ON BODY-FREE DIRECT Q_30(s, a) (3-repeat paired diff ± SE of repeats) ===", flush=True)
    for a_nm, b_nm in (("qf_path_dir30", "q1_path_dir30"), ("qf_fresh_dir30", "q1_fresh_dir30"), ("qf_path_dir30", "qf_fresh_dir30")):
        ia, ib = Q_SPECS.index(a_nm), Q_SPECS.index(b_nm)
        ds = res[:, ia] - res[:, ib]
        m, se = ds.mean(0), ds.std(0, ddof=1) / np.sqrt(3)
        print(
            f"  {a_nm:15s} - {b_nm:15s}: cos eq={m[4]:+.3f}±{se[4]:.3f} (t={m[4]/max(se[4],1e-9):+.2f}) lives=["
            + " ".join(f"{x:+.2f}" for x in m[:4]) + f"] | mends eq={m[9]:+.3f}±{se[9]:.3f} (t={m[9]/max(se[9],1e-9):+.2f}) lives=["
            + " ".join(f"{x:+.2f}" for x in m[5:9]) + "]",
            flush=True,
        )


if __name__ == "__main__":
    main()
