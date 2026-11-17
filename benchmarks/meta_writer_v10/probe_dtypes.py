import torch, torch.nn as nn, torch.nn.functional as F
x = torch.randn(4, 8, device="cuda")
n = nn.RMSNorm(8).cuda()
with torch.autocast("cuda", dtype=torch.bfloat16):
    xb = nn.Linear(8, 8).cuda()(x)
    print("lin", xb.dtype, "rms(bf16)", n(xb).dtype, "F.rms", F.rms_norm(xb, (8,)).dtype)
    w = torch.randn(2, 8, 8, device="cuda"); b = torch.randn(2, 8, device="cuda")
    print("baddbmm", torch.baddbmm(b[:, None], x.view(2, 2, 8), w).dtype)
    print("ln", F.layer_norm(xb, (8,)).dtype)
