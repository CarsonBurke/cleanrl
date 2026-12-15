import torch
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v33 import HistoryPopulation


@torch.no_grad()
def test_history_is_causal_and_clock_only_counts_resets():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    for mode, size in [("compact", 28), ("full", 152), ("none", 0)]:
        p = HistoryPopulation(8, 4, 32, history=mode, countdown=True)
        p.reset(torch.randn(8, p.genes, device="cuda") * .1)
        for remaining in (1., .75, .5, .25, 0.):
            old = p.w.clone()
            p.boundary()
            assert not p.trace.any() and not p.previous.any()
            assert torch.equal(p.w, old)
            x = torch.randn(8, 18, device="cuda")
            inp = torch.cat((x[:, :17]*p.units, p.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
            h = (inp[:, None] @ old[:, :25]).tanh().squeeze(1)
            p.step(x)
            assert (p.remaining == remaining).all()
            expected = torch.cat((inp[:, :24], h, old.flatten(1)), 1)
            torch.testing.assert_close(p.trace, expected[:, :size])


@torch.no_grad()
def test_second_decision_reads_trace_without_clock():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    p = HistoryPopulation(8, 4, 32, history="compact", countdown=False)
    # Route only the previous observation's first coordinate to the write.
    genome = torch.zeros(8, p.genes, device="cuda")
    genome[:, 1] = 1.
    genome[:, p.writable + (25+p.writable)*32] = 1.
    genome[:, p.split] = 1.
    p.reset(genome)
    p.boundary()
    assert p.remaining.shape == (8, 0)
    x = torch.zeros(8, 18, device="cuda")
    x[:, 0] = 2.
    p.step(x)
    torch.testing.assert_close(p.w, p.initial)
    p.step(x.zero_())
    torch.testing.assert_close(p.w[:, 0, 0], torch.full((8,), 4 / 17**.5, device="cuda"))
