import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v35 import LocalPopulation


@torch.no_grad()
def test_identity_layout_and_mask():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    n = 13
    base = LocalPopulation(n)
    keyed = LocalPopulation(n, identity=True)
    masked = LocalPopulation(n, identity=False)
    assert keyed.genes == masked.genes == base.genes + 124*32
    genomes = torch.randn(n, keyed.genes, device="cuda")*.1
    x = torch.randn(n, 18, device="cuda")
    for p in (base, masked, keyed):
        p.reset(genomes[:, :p.genes])
        p.step(x)
    torch.testing.assert_close(masked.delta, base.delta, rtol=0, atol=0)
    # Isolate the key and readout with zero input to all shared preactivations.
    genomes[:, keyed.writable:base.genes-32] = 0
    keyed.reset(genomes)
    keyed.step(x)
    identity = genomes[:, base.genes:].view(n, 32, 124)
    output = genomes[:, base.genes-32:base.genes]
    expected = (output[:, None] @ identity.relu().square()).view_as(keyed.w)
    torch.testing.assert_close(keyed.delta, expected, rtol=1e-5, atol=1e-6)
