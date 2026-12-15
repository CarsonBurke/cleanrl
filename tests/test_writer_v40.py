import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v35 import LocalPopulation


@torch.no_grad()
def test_individual_output_weights_and_mask():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    n = 17
    p = LocalPopulation(n, local_inputs=True)
    masked = LocalPopulation(n, local_inputs=False)
    genome = .1*torch.randn(n, p.genes, device="cuda")
    x = torch.randn(n, 18, device="cuda")
    p.reset(genome)
    masked.reset(genome)
    inp = torch.cat((x[:, :17]*p.units, p.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
    context = torch.cat((inp, p.w.flatten(1)), 1)[:, None] @ p.encoder
    output = genome[:, p.split+128:].view(n, 32, 124)
    bare = context.relu().square() @ output
    masked.step(x)
    torch.testing.assert_close(masked.delta, bare.view_as(p.w), rtol=1e-5, atol=1e-6)
    w = p.w.flatten(1).clone()
    p.readout[:, 1:4].zero_()
    local = w[:, :, None] * p.readout[:, :1]
    expected = ((context+local).relu().square()*output.mT).sum(2)
    p.step(x)
    torch.testing.assert_close(p.delta.flatten(1), expected, rtol=1e-5, atol=1e-6)
