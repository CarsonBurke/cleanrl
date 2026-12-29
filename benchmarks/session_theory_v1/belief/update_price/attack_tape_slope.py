"""Clean V(S_t)-centered decomposition of slope_left_on_the_tape.py (Point 5) & climb_in_the_misses.py (Point 4).

Exact algebraic identity (eliminates canceling +-4,000 state-value variance!):
  miss_t = R_t + disc * V_i(Sn_t) - Q_i(S_t, A_t)
         = R_t + (disc * V_i(Sn_t) - V_i(S_t)) - (Q_i(S_t, A_t) - V_i(S_t))
         = R_t + dV_t - A_crit_t
So:
  T_tot === T_R + T_dV + T_{-A} === T_phys + T_{-A}
where:
  - T_phys = T_R + T_dV = 1000 * E[u_t * (R_t + disc*V_i(Sn_t) - V_i(S_t))]  (on fresh m_i: equals claim + 1_miss!)
  - T_{-A} = -1000 * E[u_t * (Q_i(S_t, A_t) - V_i(S_t))]                     (on fresh m_i: equals -claim!)
  - T_{-A}_sav = fresh z' at held m_i on S_t (state shift only vs -claim)
  - T_{-A}_drf = fresh z' at live m_t on S_t (ZERO selection; drf_sh = _drf - _sav = pure rule drift down Q_i's hill!)
  - sel_A      = T_{-A}_act - T_{-A}_drf     (100% pure selection inside -A_crit, now with tiny SE!)
"""
import glob
import math
import os
import sys
import time

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = ["/home/marvin/Documents/repositories/cleanrl", "/var/tmp/oab/neon"]
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, short_life_name

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
SIG = 0.1
CHUNK = 500


def drawn_noise(a: dict, turns: int, dev: torch.device) -> torch.Tensor:
    rng = torch.Generator(device=dev).manual_seed(a["seed"] + 100)
    out = [torch.randn(1, 6, device=dev, generator=rng)]
    k = a["u_q"] + a["u_act"]
    for _ in range(turns // CHUNK):
        torch.empty((CHUNK, k, a["batch_size"]), dtype=torch.int32, device=dev).random_(generator=rng)
        out.append(torch.empty((CHUNK, 6), device=dev).normal_(generator=rng))
        torch.empty((CHUNK, k, a["batch_size"], 6), device=dev).normal_(generator=rng)
    return torch.cat(out)[:turns]


def fmt(x: np.ndarray, dec: int = 0) -> str:
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(len(x)))
    return f"{m:+.{dec}f}±{se:.{dec}f}"


@torch.no_grad()
def main():
    t0 = time.perf_counter()
    configure_runtime()
    dev = torch.device("cuda")

    lives = []
    all_23 = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39, 29)]
        if any(k in bn for k in SKIP) or not all(map(os.path.exists, cks)):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        er = np.asarray(D["ep_returns"], float)
        C_list = [torch.load(c, map_location=dev, weights_only=False) for c in cks]
        if len(er) < 95 or er[45:50].mean() < 2000 or C_list[0]["args"]["act_width"] != 128:
            continue
        nm = short_life_name(bn)
        all_23.append(nm)
        nets, qs = [], []
        for c in C_list:
            a = ActorNet(17, 6, 128).to(dev); a.load_state_dict(c["actor"]); nets.append(a.net)
            q = WorthNet(17, 6, c["args"]["q_width"]).to(dev); q.load_state_dict(c["worth"]); qs.append(q.requires_grad_(False))
        z_all = drawn_noise(C_list[0]["args"], 70000, dev).cpu()
        lives.append(dict(
            name=nm, nets=nets, qs=qs,
            om=[c["obs_mean"].float().to(dev) for c in C_list],
            os=[c["obs_std"].float().to(dev) for c in C_list],
            n=[int(c["step"]) for c in C_list],
            g=float(C_list[0]["args"].get("gamma") or 1.0),
            seed_sig=(C_list[0]["args"]["seed"], C_list[0]["args"]["u_q"], C_list[0]["args"]["u_act"], C_list[0]["args"]["batch_size"]),
            rows=[D[k][:70000].float() for k in ("S", "A", "R", "Sn")] + [z_all],
        ))
    J = len(lives)
    print(f"Loaded J={J} lives; unique RNG signatures (seed, u_q, u_act, B): {set(L['seed_sig'] for L in lives)}")

    npz = np.load("/var/tmp/oab/lead/climb_in_the_misses.npz")
    T_fr, C_fr, M1_fr = npz["true"], npz["claim"], npz["more"][:, :, 0]
    print(f"Fresh climb_in_the_misses (J={J}):")
    print(f"  at 39: true={fmt(T_fr[:,1])} | T_phys(claim+1miss)={fmt(C_fr[:,1]+M1_fr[:,1])} | -claim={fmt(-C_fr[:,1])} | 1-miss={fmt(M1_fr[:,1])}")
    print(f"  at 49: true={fmt(T_fr[:,0])} | T_phys(claim+1miss)={fmt(C_fr[:,0]+M1_fr[:,0])} | -claim={fmt(-C_fr[:,0])} | 1-miss={fmt(M1_fr[:,0])}")

    one_a, one_q = lives[0]["nets"][0], lives[0]["qs"][0].net
    P_a = [stack_module_state([L["nets"][i] for L in lives])[0] for i in (0, 1, 2)]
    P_q = [stack_module_state([L["qs"][i].net for L in lives])[0] for i in (0, 1, 2)]
    call_a = vmap(lambda p, x: functional_call(one_a, (p, {}), (x,)))
    call_q = vmap(lambda p, x: functional_call(one_q, (p, {}), (x,)))
    om = [torch.stack([L["om"][i] for L in lives])[:, None] for i in (0, 1, 2)]
    os_ = [torch.stack([L["os"][i] for L in lives])[:, None] for i in (0, 1, 2)]
    norm = lambda s, i: ((s - om[i]) / os_[i]).clamp(-10.0, 10.0)
    rule = lambda s, i: call_a(P_a[i], norm(s, i)).clamp(-1.0, 1.0)
    g_vec = torch.tensor([L["g"] for L in lives], device=dev)[:, None]

    Zh_64 = torch.randn((32, 1, 1, 6), generator=torch.Generator(device=dev).manual_seed(777), device=dev)
    Z_64 = torch.cat([Zh_64, -Zh_64], dim=0)

    def eval_V(S_in: torch.Tensor, qi: int) -> torch.Tensor:
        sn = norm(S_in, qi)
        m = rule(S_in, qi)
        v = torch.zeros((J, S_in.shape[1]), device=dev, dtype=torch.float64)
        for e in Z_64:
            v += call_q(P_q[qi], torch.cat((sn, (m + SIG * e).clamp(-1.0, 1.0)), 2))[..., 0].double()
        return v / 64.0

    def eval_TmA_fresh(S: torch.Tensor, m_center: torch.Tensor, V_s: torch.Tensor, d: torch.Tensor, qi: int, seed_z: int) -> np.ndarray:
        """Exact -1000 * E_{z'}[u' * (Q_qi(S, clip(m_center + SIG*z')) - V_s)] using 16 mirrored fresh z' (ZERO selection!)."""
        sn = norm(S, qi)
        gen_f = torch.Generator(device=dev).manual_seed(seed_z)
        T_len = S.shape[1]
        acc = torch.zeros((J, T_len), device=dev, dtype=torch.float64)
        for _ in range(8):
            zf0 = torch.randn((J, T_len, 6), generator=gen_f, device=dev)
            for sgn in (1.0, -1.0):
                zf = sgn * zf0
                uf = (zf * d).sum(2).double() / SIG
                af = (m_center + SIG * zf).clamp(-1.0, 1.0)
                adv = call_q(P_q[qi], torch.cat((sn, af), 2))[..., 0].double() - V_s
                acc += -1000.0 * uf * (adv - adv.mean(1, True))
        return (acc / 16.0).mean(1).cpu().numpy()

    def analyze(qi: int, dir_pair: tuple[int, int], off: int, sz: int, disc_mode: str = "undisc") -> dict:
        S, A, R, Sn, z = (
            torch.stack([L["rows"][k][L["n"][qi] + off : L["n"][qi] + off + sz] for L in lives]).to(dev)
            for k in range(5)
        )
        m_saved = rule(S, qi)
        d = rule(S, dir_pair[0]) - rule(S, dir_pair[1])
        u = (z * d).sum(2).double() / SIG
        sn_cur = norm(S, qi)
        q_act = call_q(P_q[qi], torch.cat((sn_cur, A.clamp(-1.0, 1.0)), 2))[..., 0].double()
        v_cur = eval_V(S, qi)
        v_nxt = eval_V(Sn, qi)
        disc = 1.0 if disc_mode == "undisc" else g_vec.double()

        Rd = R.view(J, -1).double()
        dV = disc * v_nxt - v_cur
        A_crit = q_act - v_cur
        phys = Rd + dV
        miss = phys - A_crit
        assert float((miss - (Rd + disc * v_nxt - q_act)).abs().max().item()) < 1e-10

        T_tot = (1000.0 * u * (miss - miss.mean(1, True))).mean(1).cpu().numpy()
        T_R = (1000.0 * u * (Rd - Rd.mean(1, True))).mean(1).cpu().numpy()
        T_dV = (1000.0 * u * (dV - dV.mean(1, True))).mean(1).cpu().numpy()
        T_phys = (1000.0 * u * (phys - phys.mean(1, True))).mean(1).cpu().numpy()
        T_mA_act = (-1000.0 * u * (A_crit - A_crit.mean(1, True))).mean(1).cpu().numpy()
        assert np.allclose(T_tot, T_phys + T_mA_act, atol=1e-4)
        assert np.allclose(T_phys, T_R + T_dV, atol=1e-4)

        is_clip = (A >= 1.0 - 1e-6) | (A <= -1.0 + 1e-6)
        m_live = (A - SIG * z).clamp(-1.0, 1.0)
        T_mA_sav = eval_TmA_fresh(S, m_saved, v_cur, d, qi, seed_z=9001)
        T_mA_drf = eval_TmA_fresh(S, m_live, v_cur, d, qi, seed_z=9002)

        delta_m = torch.where(is_clip, torch.zeros_like(m_saved), m_live - m_saved)
        d_int = torch.where(is_clip, torch.zeros_like(d), d)
        alpha = float(((delta_m * d_int).sum() / (d_int.square().sum() + 1e-12)).item())
        # Also check mean(u) * mean(miss) = 0 since miss is centered, AND check Cov(u, phys_uncentered) vs centered
        u_mean = (1000.0 * u.mean(1)).cpu().numpy()
        # Check whether the negative E[u] happens specifically on large-negative-miss rows!
        q25 = torch.quantile(miss, 0.25, dim=1, keepdim=True)
        q75 = torch.quantile(miss, 0.75, dim=1, keepdim=True)
        u_bot25 = (1000.0 * (u * (miss <= q25).double()).mean(1) * 4.0).cpu().numpy()
        u_top25 = (1000.0 * (u * (miss >= q75).double()).mean(1) * 4.0).cpu().numpy()

        return dict(
            T_tot=T_tot, T_R=T_R, T_dV=T_dV, T_phys=T_phys,
            T_mA_act=T_mA_act, T_mA_sav=T_mA_sav, T_mA_drf=T_mA_drf,
            drf_sh=T_mA_drf - T_mA_sav, sel_A=T_mA_act - T_mA_drf,
            u_mean=u_mean, u_bot25=u_bot25, u_top25=u_top25, alpha=alpha,
        )

    print("\n" + "=" * 144)
    print("CLEAN V(S)-CENTERED DECOMPOSITION: T_tot === T_phys (T_R + T_dV) + T_{-A} (undiscounted, 64 mirrored V draws)")
    print("  Fresh at 39: T_tot=+313±54, T_phys=+417±55, -claim=-104±25 | Fresh at 49: T_tot=-371±70, T_phys=-283±64, -claim=-88±17")
    print("=" * 144)
    for qi, lbl, dp, wins in [
        (1, "Q39 + d_{39->49}", (0, 1), [
            ("seen -10k..-5k ", -10000, 5000),
            ("seen  -5k..0   ",  -5000, 5000),
            ("NEXT   0..+5k* ",      0, 5000),
            ("NEXT  +5k..10k*",   5000, 5000),
            ("AFTER+10k..15k ",  10000, 5000),
            ("AFTER+15k..20k ",  15000, 5000),
        ]),
        (0, "Q49 + d_{39->49}", (0, 1), [
            ("seen -10k..-5k*", -10000, 5000),
            ("seen  -5k..0  *",  -5000, 5000),
            ("AFTER  0..+5k  ",      0, 5000),
            ("AFTER +5k..10k ",   5000, 5000),
            ("AFTER+10k..15k ",  10000, 5000),
        ]),
        (2, "Q29 + d_{29->39} (replicate of Q39+d_{39->49})", (1, 2), [
            ("seen  -5k..0   ",  -5000, 5000),
            ("NEXT   0..+5k* ",      0, 5000),
            ("NEXT  +5k..10k*",   5000, 5000),
            ("AFTER+10k..15k ",  10000, 5000),
        ]),
        (1, "Q39 + d_{29->39} (replicate of Q49+d_{39->49})", (1, 2), [
            ("seen  -5k..0  *",  -5000, 5000),
            ("AFTER  0..+5k  ",      0, 5000),
            ("AFTER +5k..10k ",   5000, 5000),
        ]),
    ]:
        print(f"\n  [{lbl}]")
        print(f"  {'window':15s} | {'T_tot':10s} | {'T_R':8s} {'T_dV':10s} {'T_phys':10s} | {'T_{-A}act':10s} {'-A_sav':9s} {'-A_drf':10s} {'drf_sh':10s} {'sel_A':9s} | {'E[u]1k':8s} {'u_bot25':9s} {'u_top25':9s} {'alpha':5s}")
        for wnm, off, sz in wins:
            r = analyze(qi, dp, off, sz)
            print(
                f"  {wnm:15s} | {fmt(r['T_tot']):10s} | {fmt(r['T_R']):8s} {fmt(r['T_dV']):10s} {fmt(r['T_phys']):10s} | "
                f"{fmt(r['T_mA_act']):10s} {fmt(r['T_mA_sav']):9s} {fmt(r['T_mA_drf']):10s} {fmt(r['drf_sh']):10s} {fmt(r['sel_A']):9s} | "
                f"{fmt(r['u_mean']):8s} {fmt(r['u_bot25']):9s} {fmt(r['u_top25']):9s} {r['alpha']:+.2f}"
            )

    # Episode-by-episode 1k blocks for Q39 + d_{39->49} with clean T_phys and T_{-A}!
    print("\n" + "=" * 144)
    print("EPISODE-BY-EPISODE CLEAN SPLIT (1k blocks, ep 39..54) FOR Q39 + d_{39->49}")
    print("=" * 144)
    print(f"  {'ep':11s} | {'T_tot':10s} | {'T_R':8s} {'T_dV':10s} {'T_phys':10s} | {'T_{-A}act':10s} {'-A_sav':9s} {'-A_drf':10s} {'drf_sh':10s} {'sel_A':9s} | {'E[u]1k':8s} {'alpha':5s}")
    for ep_rel in range(-1, 15):
        off = ep_rel * 1000
        ep_num = 40 + ep_rel
        tag = f"ep{ep_num:02d}({40+ep_rel}k){'*' if 0 <= ep_rel < 10 else ' '}"
        r = analyze(1, (0, 1), off, 1000)
        print(
            f"  {tag:11s} | {fmt(r['T_tot']):10s} | {fmt(r['T_R']):8s} {fmt(r['T_dV']):10s} {fmt(r['T_phys']):10s} | "
            f"{fmt(r['T_mA_act']):10s} {fmt(r['T_mA_sav']):9s} {fmt(r['T_mA_drf']):10s} {fmt(r['drf_sh']):10s} {fmt(r['sel_A']):9s} | "
            f"{fmt(r['u_mean']):8s} {r['alpha']:+.2f}"
        )

    # Also test Q39 + d_{39->49} on 40k..45k with OWN DISCOUNT vs UNDISCOUNTED summary
    r_g = analyze(1, (0, 1), 0, 5000, disc_mode="own_g")
    r_u = analyze(1, (0, 1), 0, 5000, disc_mode="undisc")
    print(f"\nOwn-discount check on Q39 NEXT 0..+5k: undisc T_tot={fmt(r_u['T_tot'])} (T_phys={fmt(r_u['T_phys'])}, T_-A={fmt(r_u['T_mA_act'])}) vs own_g T_tot={fmt(r_g['T_tot'])} (T_phys={fmt(r_g['T_phys'])})")
    print(f"Done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
