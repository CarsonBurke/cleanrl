"""Where does torch._standard_gamma_grad turn nonfinite in fp32 on CUDA, and how far is it from x/alpha before."""
import torch
for log_alpha in [10, 12, 14, 15, 16, 16.5, 17, 17.5, 18, 18.5, 19, 20]:
    alpha = torch.full((100000,), float(torch.tensor(log_alpha).exp()), device="cuda")
    x = torch._standard_gamma(alpha)
    g = torch._standard_gamma_grad(alpha, x)
    ratio = g / (x / alpha)
    ok = torch.isfinite(g)
    print(f"log_alpha {log_alpha:5}: nonfinite {(~ok).float().mean().item():.4f}  grad/(x/alpha) "
          f"mean {ratio[ok].mean().item() if ok.any() else float('nan'):.6f} std {ratio[ok].std().item() if ok.sum() > 1 else float('nan'):.2e}")
