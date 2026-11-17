"""Assert a trust-tree checkpoint's rule and critic equal the v13 baseline's untrained rule_ps.pt."""
import sys
import torch
ref = torch.load("benchmarks/mwdiag_v13/checkpoints/rule_ps.pt", weights_only=True)
for path in sys.argv[1:]:
    ours = torch.load(path, weights_only=True)
    for part in ("rule", "critic"):
        for k, v in ref[part].items():
            assert torch.equal(ours[part][k].cpu(), v.cpu()), (path, part, k)
    print(path, "same init as baseline")
