"""Exact uniform & no-memory (causal Dirichlet/Beta) baselines on all 5 streams (seeds 1-3)."""
import math
import numpy as np

LN2 = math.log(2.0)


def load_stream(path: str):
    with open(path, "rb") as fp:
        hdr = np.fromfile(fp, dtype=np.int32, count=2)
        L, T = int(hdr[0]), int(hdr[1])
        N = L * T
        a = np.fromfile(fp, dtype=np.uint8, count=N).reshape(L, T)
        w = np.fromfile(fp, dtype=np.uint8, count=N).reshape(L, T)
        nw = np.fromfile(fp, dtype=np.uint8, count=N).reshape(L, T)
        tl = np.fromfile(fp, dtype=np.float64, count=N).reshape(L, T)
    return L, T, a, w, nw, tl


def eval_body(body: str, W: int):
    marks = (1000, 3000, 10000, 30000)
    unif_all = {m: [] for m in marks}
    nomem_all = {m: [] for m in marks}
    nomem_w_all = {m: [] for m in marks}
    nomem_nw_all = {m: [] for m in marks}
    for seed in (1, 2, 3):
        L, T, a, w, nw, tl = load_stream(f"/var/tmp/oab/neon/stream_{body}_s{seed}.bin")
        for l in range(L):
            al, wl, nwl, tll = a[l], w[l], nw[l], tl[l]
            # Uniform: p(w)=1/W when a=1, p(nw)=0.5
            lp_unif = -al.astype(np.float64) * math.log(W) - math.log(2.0)
            b_unif = np.cumsum((tll - lp_unif) / LN2)

            # Causal zero-memory: Dirichlet(0.5) on w when a=1, Beta(0.5, 0.5) on nw | a
            cw = np.zeros(W, dtype=np.float64)
            ct = 0.0
            n1 = np.zeros(2, dtype=np.float64)
            nk = np.zeros(2, dtype=np.float64)
            lp_nm = np.empty(T, dtype=np.float64)
            lp_nm_w = np.empty(T, dtype=np.float64)
            lp_nm_nw = np.empty(T, dtype=np.float64)
            for t in range(T):
                ai = int(al[t]); wi = int(wl[t]); nwi = int(nwl[t])
                if ai:
                    pw = (cw[wi] + 0.5) / (ct + 0.5 * W)
                    lpw = math.log(pw)
                    cw[wi] += 1.0; ct += 1.0
                else:
                    lpw = 0.0
                pnw = (nk[ai] + 0.5 if nwi else n1[ai] - nk[ai] + 0.5) / (n1[ai] + 1.0)
                lpnw = math.log(pnw)
                n1[ai] += 1.0; nk[ai] += nwi
                lp_nm_w[t] = lpw; lp_nm_nw[t] = lpnw; lp_nm[t] = lpw + lpnw
            b_nm = np.cumsum((tll - lp_nm) / LN2)
            # True nw log-prob is known: REP={0.02, 0.03} on all 5 streams!
            rep = np.where(al == 1, 0.03, 0.02)
            tl_nw = np.log(np.where(nwl == 1, rep, 1.0 - rep))
            tl_w = tll - tl_nw
            b_nm_w = np.cumsum((tl_w - lp_nm_w) / LN2)
            b_nm_nw = np.cumsum((tl_nw - lp_nm_nw) / LN2)
            for m in marks:
                unif_all[m].append(b_unif[m - 1])
                nomem_all[m].append(b_nm[m - 1])
                nomem_w_all[m].append(b_nm_w[m - 1])
                nomem_nw_all[m].append(b_nm_nw[m - 1])

    def fmt(d):
        return " ".join(f"{m//1000}k:{np.mean(d[m]):.1f}/{np.median(d[m]):.1f}/{np.max(d[m]):.1f}" for m in marks)

    print(f"[{body:6s} W={W:2d} UNIFORM   ] {fmt(unif_all)}")
    print(f"[{body:6s} W={W:2d} NO-MEMORY ] {fmt(nomem_all)} (word30k={np.mean(nomem_w_all[30000]):.1f}, nw30k={np.mean(nomem_nw_all[30000]):.1f})")


if __name__ == "__main__":
    for body, W in (("384", 9), ("swap", 9), ("leaky", 9), ("hybrid", 9), ("wide8", 27)):
        eval_body(body, W)
