import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v50 import AdaptivePopulation


def test_adaptive_scalar_and_all_rows():
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    torch.manual_seed(1)
    p = AdaptivePopulation(16,native=True)
    fixed = AdaptivePopulation(16,native=True,adaptive=False)
    g = torch.randn(16,p.genes,device="cuda")*.3
    x = torch.randn(16,18,device="cuda")
    for m in (p,fixed):
        m.reset(g)
        m.step(x)
    w = g.view(16,41,4)
    f = torch.cat((x[:,:8],.1*x[:,8:17],x.new_zeros(16,6),x[:,17:],x.new_ones(16,1)),1)
    h = (f[:,None]@w[:,:25]).tanh().squeeze(1)
    alpha = torch.nn.functional.softplus((h*w[:,40]).sum(1)-6.9072552373)
    torch.testing.assert_close(alpha,p.stats[:,0],atol=1e-8,rtol=1e-5)
    torch.testing.assert_close(p.previous,fixed.previous)
    torch.testing.assert_close(p.delta,fixed.delta*(alpha[:,None,None]/.001),atol=1e-8,rtol=1e-5)
    assert p.delta[:,40].abs().min()>0
    torch.testing.assert_close(p.w.flatten(1).norm(dim=1),g.norm(dim=1))


def test_clocks_final_episode_and_terminal():
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    p = AdaptivePopulation(16,native=True,clocks=True,visible=True)
    g = p.w.new_zeros(16,p.genes)
    g[:,164:176:5] = 1
    g[:,160:163] = 1
    p.lengths = (3,4,2)
    p.reset(g)
    p.enabled.zero_()
    for k,length in enumerate(p.lengths):
        p.boundary()
        for t in range(length+1):
            p.step(g.new_zeros(16,18))
            elapsed = min(t,length-1)
            inputs = g.new_tensor([(sum(p.lengths[:k])+elapsed)/8,elapsed/(length-1),float(k==2)])
            alpha = torch.nn.functional.softplus(inputs.tanh().sum()-6.9072552373)
            torch.testing.assert_close(p.stats[:,0],alpha.expand(16),atol=1e-8,rtol=1e-5)
