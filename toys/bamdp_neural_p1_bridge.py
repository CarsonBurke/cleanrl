"""Neural P1 Bridge Toy (Batched CUDA, 128 paired worlds): causal factorial + raw switch-head test.

Vectorized across all W=128 worlds simultaneously on CUDA (~10s total runtime).
Directly answers:
  1. Astra's causal-isolation controls: greedy_rff (representation), proj_rff_greedy_M12 (projection),
     twin_rff_ucb (fair RFF twin-UCB), plus paired world-by-world differences (+/- SE_paired).
  2. Claude's operational switch-predictor hypothesis: raw_switch_head_rff trains a head on realized
     post-update switch values without Lambda, testing the No-Prior Collapse & Sign-Flip Paradox.
"""

import math
import time

import torch
import torch.nn.functional as F

DEV = torch.device("cuda")

# Exact 4-bin Blackwell quartile conditional means E[Z | Z in quartile b]
_Q25 = -0.6744897501960817
_PHI_Q = math.exp(-0.5 * _Q25 * _Q25) / math.sqrt(2.0 * math.pi)
_PHI_0 = 1.0 / math.sqrt(2.0 * math.pi)
_Z4 = torch.tensor(
    [-_PHI_Q / 0.25, -(_PHI_0 - _PHI_Q) / 0.25, (_PHI_0 - _PHI_Q) / 0.25, _PHI_Q / 0.25],
    device=DEV,
    dtype=torch.float64,
)
_W4 = torch.full((4,), 0.25, device=DEV, dtype=torch.float64)


def make_batched_worlds(W: int, seed: int = 100, dim: int = 2):
    g = torch.Generator(device=DEV).manual_seed(seed)
    centers = torch.empty(W, 4, dim, device=DEV).uniform_(-0.85, 0.85, generator=g)
    heights = torch.tensor([2.2, 1.3, 1.1, 0.9], device=DEV)[None, None, :]  # (1, 1, 4)
    widths = torch.tensor([0.28, 0.35, 0.35, 0.35], device=DEV)[None, None, :]

    def reward_fn(a: torch.Tensor) -> torch.Tensor:
        # a: (W, M, d) -> (W, M)
        d2 = ((a.unsqueeze(2) - centers.unsqueeze(1)) ** 2).sum(-1)  # (W, M, 4)
        return (heights * torch.exp(-0.5 * d2 / (widths**2))).sum(-1)

    ax = torch.linspace(-1.0, 1.0, 33, device=DEV)
    gx, gy = torch.meshgrid(ax, ax, indexing="ij")
    grid = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)  # (1089, 2)
    opt_val = reward_fn(grid[None].expand(W, -1, -1)).amax(-1)  # (W,)
    return reward_fn, opt_val, grid


class BatchedMLPCritic:
    """W independent 2-layer ELU MLPs trained in parallel via batched matmuls."""

    def __init__(self, W: int, in_dim: int = 2, hdim: int = 32, rff_dim: int = 0, seed: int = 0):
        g = torch.Generator(device=DEV).manual_seed(seed + 1000)
        self.W, self.hdim, self.rff_dim = W, hdim, rff_dim
        self.p_dim = hdim + rff_dim
        self.w1 = (torch.randn(W, in_dim, hdim, device=DEV, generator=g) * math.sqrt(2.0 / in_dim)).requires_grad_(True)
        self.b1 = torch.zeros(W, 1, hdim, device=DEV, requires_grad=True)
        self.w2 = (torch.randn(W, hdim, hdim, device=DEV, generator=g) * math.sqrt(2.0 / hdim)).requires_grad_(True)
        self.b2 = torch.zeros(W, 1, hdim, device=DEV, requires_grad=True)
        self.wh = (torch.randn(W, self.p_dim, 1, device=DEV, generator=g) * (1.0 / math.sqrt(self.p_dim))).requires_grad_(True)
        self.bh = torch.zeros(W, 1, 1, device=DEV, requires_grad=True)
        if rff_dim > 0:
            self.rff_w = torch.randn(W, in_dim, rff_dim, device=DEV, generator=g) * 2.5
            self.rff_b = torch.empty(W, 1, rff_dim, device=DEV).uniform_(0.0, 2.0 * math.pi, generator=g)
        self.params = [self.w1, self.b1, self.w2, self.b2, self.wh, self.bh]
        self.opt = torch.optim.Adam(self.params, lr=3e-2, fused=True)

    def features(self, a: torch.Tensor) -> torch.Tensor:
        # a: (W, M, 2) -> (W, M, p_dim)
        h = F.elu(torch.bmm(a, self.w1) + self.b1)
        h = F.elu(torch.bmm(h, self.w2) + self.b2)
        if self.rff_dim > 0:
            rff = math.sqrt(2.0 / self.rff_dim) * torch.cos(torch.bmm(a, self.rff_w) + self.rff_b)
            return torch.cat((h, rff), dim=-1)
        return h

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return (torch.bmm(self.features(a), self.wh) + self.bh).squeeze(-1)


def batched_empirical_bayes_sigma(psi_hist: torch.Tensor, y_hist: torch.Tensor, head_w: torch.Tensor, y_pred: torch.Tensor):
    W, _, p = psi_hist.shape
    psi64 = psi_hist.double()
    resid = y_hist.double() - y_pred.double()
    sigma2 = resid.square().mean(-1).clamp(min=0.02, max=4.0)  # (W,)
    w_norm2 = head_w.squeeze(-1).double().square().sum(-1).clamp_min(1e-4)  # (W,)
    lam0 = ((p * sigma2) / w_norm2).clamp_min(1e-3)  # (W,)
    eye = torch.eye(p, device=DEV, dtype=torch.float64)[None]
    Lam = lam0[:, None, None] * eye + torch.bmm(psi64.transpose(1, 2), psi64) / sigma2[:, None, None]
    Lam = 0.5 * (Lam + Lam.transpose(-1, -2))
    Sigma = torch.linalg.solve(Lam, eye.expand(W, p, p))
    return Sigma, sigma2


def batched_switch_blackwell_kg_star(
    mu_cand: torch.Tensor,
    psi_cand: torch.Tensor,
    Sigma: torch.Tensor,
    sigma2: torch.Tensor,
    rem: int,
    depths=(1, 2, 4, 8),
) -> torch.Tensor:
    """Batched Astra Switch-invariant 4-bin Blackwell Correlated KG* over (W, C) candidates."""
    mu_c = mu_cand.double()  # (W, C)
    p_c = psi_cand.double()  # (W, C, P)
    W = mu_c.shape[0]
    inc_idx = mu_c.argmax(-1)  # (W,)
    rows = torch.arange(W, device=DEV)
    mu_max = mu_c[rows, inc_idx][:, None]  # (W, 1)
    regret = (mu_max - mu_c).clamp_min(0.0)
    if rem <= 1:
        return -regret
    S_c = torch.bmm(Sigma, p_c.transpose(1, 2))  # (W, P, C)
    v_c = (p_c.transpose(1, 2) * S_c).sum(1).clamp_min(1e-12)  # (W, C)
    cov_dc = torch.bmm(p_c, S_c)  # (W, D=C, C)
    c1 = (cov_dc / torch.sqrt(sigma2[:, None, None] + v_c[:, None, :])).transpose(1, 2)  # (W, C, D)
    c1_inc = c1[rows, :, inc_idx]  # (W, C)
    best = -regret
    for k in depths:
        if k >= rem:
            continue
        ak = torch.sqrt((sigma2[:, None] + v_c) / (sigma2[:, None] / float(k) + v_c))  # (W, C)
        ck = c1 * ak.unsqueeze(-1)  # (W, C, D)
        vals = mu_c[:, None, :, None] + ck.unsqueeze(-1) * _Z4[None, None, None, :]  # (W, C, D, 4)
        inc_vals = mu_max.unsqueeze(-1) + (c1_inc * ak).unsqueeze(-1) * _Z4[None, None, :]  # (W, C, 4)
        evsi_k = ((vals.amax(dim=2) - inc_vals) * _W4[None, None, :]).sum(-1).clamp_min(0.0)
        best = torch.maximum(best, -float(k) * regret + float(rem - k) * evsi_k)
    return best


def run_method(method: str, reward_fn, opt_val: torch.Tensor, grid: torch.Tensor, W: int = 128, T: int = 40, sigma_ale: float = 0.25):
    t0 = time.perf_counter()
    use_rff = "rff" in method
    rff_dim = 32 if use_rff else 0
    critic = BatchedMLPCritic(W, in_dim=2, hdim=32, rff_dim=rff_dim, seed=200)
    critic2 = BatchedMLPCritic(W, in_dim=2, hdim=32, rff_dim=rff_dim, seed=277) if method == "twin_rff_ucb" else None
    switch_head = BatchedMLPCritic(W, in_dim=2, hdim=32, rff_dim=rff_dim, seed=355) if method == "raw_switch_head_rff" else None

    g_act = torch.Generator(device=DEV).manual_seed(500)
    A = torch.empty(W, T, 2, device=DEV)
    Y = torch.empty(W, T, device=DEV)
    S_real = torch.zeros(W, T, device=DEV)  # realized switch values for raw_switch_head_rff
    # Identical 2 initial observations across ALL methods
    a0 = torch.empty(W, 2, 2, device=DEV).uniform_(-0.9, 0.9, generator=g_act)
    r0 = reward_fn(a0)
    y0 = r0 + sigma_ale * torch.randn(W, 2, device=DEV, generator=g_act)
    A[:, :2] = a0
    Y[:, :2] = y0
    cum_reg = (opt_val[:, None] - r0).sum(-1).double()

    p_dim = 32 + rff_dim
    stale_Lam = torch.eye(p_dim, device=DEV, dtype=torch.float64)[None].expand(W, p_dim, p_dim).clone()
    mu_pi = torch.zeros(W, 2, device=DEV)
    std_pi = torch.full((W, 2), 0.45, device=DEV)
    rows = torch.arange(W, device=DEV)
    ood_ratio = float("nan")
    eval_grid_b = grid[None].expand(W, -1, -1)
    # Fixed reference probe set for measuring realized switch value in raw_switch_head_rff
    g_ref = torch.Generator(device=DEV).manual_seed(888)
    ref_pts = torch.empty(W, 64, 2, device=DEV).uniform_(-1.0, 1.0, generator=g_ref)

    for t in range(2, T):
        rem = T - t
        A_t, Y_t = A[:, :t], Y[:, :t]

        if method == "raw_switch_head_rff":
            with torch.no_grad():
                old_inc_idx = critic.forward(ref_pts).argmax(-1)

        for _ in range(15):
            critic.opt.zero_grad(set_to_none=True)
            loss = ((critic.forward(A_t) - Y_t).square().mean(-1)).sum()
            loss.backward()
            critic.opt.step()
            if critic2 is not None:
                critic2.opt.zero_grad(set_to_none=True)
                ((critic2.forward(A_t) - Y_t).square().mean(-1)).sum().backward()
                critic2.opt.step()

        if switch_head is not None:
            with torch.no_grad():
                q_after = critic.forward(ref_pts)
                realized_sw = (q_after.amax(-1) - q_after[rows, old_inc_idx]).clamp_min(0.0)
                S_real[:, t - 1] = realized_sw
            S_t = S_real[:, :t]
            for _ in range(10):
                switch_head.opt.zero_grad(set_to_none=True)
                ((switch_head.forward(A_t) - S_t).square().mean(-1)).sum().backward()
                switch_head.opt.step()

        with torch.no_grad():
            psi_A = critic.features(A_t)
            pred_A = critic.forward(A_t)
            if method == "mlp_stale_lam":
                p_new = psi_A[:, -1].double()
                stale_Lam = stale_Lam + torch.bmm(p_new.unsqueeze(2), p_new.unsqueeze(1)) / (sigma_ale**2)
                eye_s = torch.eye(p_dim, device=DEV, dtype=torch.float64)[None].expand(W, p_dim, p_dim)
                Sigma = torch.linalg.solve(0.5 * (stale_Lam + stale_Lam.transpose(-1, -2)), eye_s)
                sigma2 = torch.full((W,), sigma_ale**2, device=DEV, dtype=torch.float64)
            elif method in ("mlp_fresh_kg", "mlp_rff_fresh_kg", "proj_rff_kg_M12"):
                Sigma, sigma2 = batched_empirical_bayes_sigma(psi_A, Y_t, critic.wh, pred_A)
            else:
                Sigma, sigma2 = None, None

            if t == 20 and Sigma is not None:
                psi_g = critic.features(eval_grid_b).double()  # (W, 1089, P)
                var_g = (torch.bmm(psi_g, Sigma) * psi_g).sum(-1).clamp_min(1e-12)
                psi_v = psi_A.double()
                var_v = (torch.bmm(psi_v, Sigma) * psi_v).sum(-1).clamp_min(1e-12)
                dists = torch.cdist(eval_grid_b, A_t).amin(-1)  # (W, 1089)
                far = dists > 0.5
                ratios = []
                for w in range(W):
                    if far[w].any():
                        ratios.append(float(var_g[w, far[w]].sqrt().mean() / var_v[w].sqrt().mean()))
                ood_ratio = sum(ratios) / max(1, len(ratios))

            if method in ("proj_rff_kg_M12", "proj_rff_greedy_M12"):
                a_loc = (mu_pi[:, None, :] + std_pi[:, None, :] * torch.randn(W, 8, 2, device=DEV, generator=g_act)).clamp(-1.0, 1.0)
                a_glo = torch.empty(W, 4, 2, device=DEV).uniform_(-1.0, 1.0, generator=g_act)
                cands = torch.cat((a_loc, a_glo), dim=1)  # (W, 12, 2)
                psi_c = critic.features(cands)
                mu_c = critic.forward(cands)
                if method == "proj_rff_kg_M12":
                    scores = batched_switch_blackwell_kg_star(mu_c, psi_c, Sigma, sigma2, rem)
                else:
                    scores = mu_c.double()
                a_next = cands[rows, scores.argmax(-1)]  # (W, 2)
                w_soft = torch.softmax(8.0 * (scores - scores.amax(-1, keepdim=True)), dim=-1).float()
                mu_pi = (w_soft.unsqueeze(-1) * cands).sum(1)
                std_pi = (w_soft.unsqueeze(-1) * (cands - mu_pi[:, None, :]).square()).sum(1).sqrt().clamp(0.08, 0.6)
            else:
                cands = torch.empty(W, 64, 2, device=DEV).uniform_(-1.0, 1.0, generator=g_act)
                psi_c = critic.features(cands)
                mu_c = critic.forward(cands)
                if method in ("greedy_mlp", "greedy_rff"):
                    a_next = cands[rows, mu_c.argmax(-1)]
                elif method == "twin_rff_ucb":
                    mu2 = critic2.forward(cands)
                    scores = 0.5 * (mu_c + mu2) + (mu_c - mu2).abs()
                    a_next = cands[rows, scores.argmax(-1)]
                elif method == "raw_switch_head_rff":
                    pred_sw = switch_head.forward(cands).clamp_min(0.0)
                    scores = mu_c + float(rem - 1) * pred_sw
                    a_next = cands[rows, scores.argmax(-1)]
                elif method in ("mlp_fresh_kg", "mlp_rff_fresh_kg", "mlp_stale_lam"):
                    scores = batched_switch_blackwell_kg_star(mu_c, psi_c, Sigma, sigma2, rem)
                    a_next = cands[rows, scores.argmax(-1)]
                else:
                    raise ValueError(method)

            r_next = reward_fn(a_next.unsqueeze(1)).squeeze(1)
            y_next = r_next + sigma_ale * torch.randn(W, device=DEV, generator=g_act)
            cum_reg += (opt_val - r_next).double()
            A[:, t] = a_next
            Y[:, t] = y_next

    torch.cuda.synchronize()
    return cum_reg.cpu(), ood_ratio, time.perf_counter() - t0


def paired_summary(a: torch.Tensor, b: torch.Tensor) -> str:
    diff = a - b
    mean = diff.mean().item()
    se = (diff.std(unbiased=True) / math.sqrt(diff.numel())).item()
    return f"{mean:+6.2f} +/- {se:.2f}"


if __name__ == "__main__":
    W = 128
    reward_fn, opt_val, grid = make_batched_worlds(W=W, seed=100, dim=2)
    methods = (
        "greedy_mlp",
        "mlp_fresh_kg",
        "mlp_stale_lam",
        "greedy_rff",
        "mlp_rff_fresh_kg",
        "twin_rff_ucb",
        "raw_switch_head_rff",
        "proj_rff_greedy_M12",
        "proj_rff_kg_M12",
    )
    print(f"=== Neural P1 Bridge (Batched CUDA, W={W} paired worlds, T=40, sigma_ale=0.25) ===", flush=True)
    results = {}
    for m in methods:
        reg, ood, ts = run_method(m, reward_fn, opt_val, grid, W=W, T=40, sigma_ale=0.25)
        results[m] = reg
        ood_s = f"  ood/vis={ood:4.2f}" if math.isfinite(ood) else " " * 14
        print(f"  {m:<22} regret={reg.mean().item():6.2f} +/- {(reg.std(unbiased=True)/math.sqrt(W)).item():.2f}{ood_s}  ({ts:.1f}s)", flush=True)

    print("\n=== Paired Factorial Isolations (negative = first beats second) ===", flush=True)
    pairs = [
        ("RFF representation alone (greedy_rff - greedy_mlp)", "greedy_rff", "greedy_mlp"),
        ("KG* on plain MLP (mlp_fresh_kg - greedy_mlp)", "mlp_fresh_kg", "greedy_mlp"),
        ("Stale Lambda on plain MLP (mlp_stale_lam - greedy_mlp)", "mlp_stale_lam", "greedy_mlp"),
        ("KG* on RFF MLP, 64-pt (mlp_rff_fresh_kg - greedy_rff)", "mlp_rff_fresh_kg", "greedy_rff"),
        ("Twin-UCB on RFF MLP, 64-pt (twin_rff_ucb - greedy_rff)", "twin_rff_ucb", "greedy_rff"),
        ("Raw switch head on RFF (raw_switch_head_rff - greedy_rff)", "raw_switch_head_rff", "greedy_rff"),
        ("Projection alone on RFF (proj_rff_greedy_M12 - greedy_rff)", "proj_rff_greedy_M12", "greedy_rff"),
        ("KG* inside projection (proj_rff_kg_M12 - proj_rff_greedy_M12)", "proj_rff_kg_M12", "proj_rff_greedy_M12"),
        ("Full vs RFF greedy (proj_rff_kg_M12 - greedy_rff)", "proj_rff_kg_M12", "greedy_rff"),
    ]
    for label, a, b in pairs:
        print(f"  {label:<64} {paired_summary(results[a], results[b])}", flush=True)
