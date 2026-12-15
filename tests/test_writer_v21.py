import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v21 import (
    FEATURES, GENES, PAIRS, WRITABLE, orthogonalize,
)


def test_birth_geometry():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    raw = torch.randn(PAIRS, GENES, device="cuda")
    state = torch.cuda.get_rng_state()
    for geometry in ("global", "output"):
        y = orthogonalize(raw, geometry)
        torch.testing.assert_close(y.norm(dim=1), raw.norm(dim=1))
        torch.testing.assert_close(y[0], raw[0])
        u = torch.nn.functional.normalize(y)
        torch.testing.assert_close(u @ u.T, torch.eye(PAIRS, device="cuda"), atol=2e-5, rtol=0)
        if geometry == "output":
            def columns(x):
                return x[:, WRITABLE:].reshape(PAIRS, FEATURES, WRITABLE).permute(2, 0, 1)
            torch.testing.assert_close(columns(y).norm(dim=2), columns(raw).norm(dim=2))
            z = torch.nn.functional.normalize(columns(y), dim=2)
            torch.testing.assert_close(z @ z.mT, torch.eye(PAIRS, device="cuda").expand(WRITABLE, -1, -1),
                                       atol=2e-5, rtol=0)
    assert torch.equal(state, torch.cuda.get_rng_state())
