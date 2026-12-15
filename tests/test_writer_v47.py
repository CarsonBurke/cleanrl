import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v47 import BlankMotors


def test_motor_symmetry():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = BlankMotors(16,native=True)
    g = torch.randn(1,p.genes,device="cuda").repeat(16,1)*.15
    p.reset(g)
    x = torch.randn(1,18,device="cuda").repeat(16,1)
    p.step(x)
    assert p.previous.count_nonzero()==0
    assert p.delta[:,32:38].count_nonzero()==0
    assert p.w[:,32:38].count_nonzero()>0
    # Query the ensemble before the next noise draw. Changing motor coordinates
    # must send the proposed write and command through the same transformation.
    idx = torch.tensor([2,4,1,3,0,5],device="cuda")
    signs = g.new_tensor([1,-1,-1,1,-1,1])
    def change(rows):
        other = rows.clone()
        for start in (17,32):
            other[start:start+6] = rows[start+idx]*signs[:,None]
        return other
    p.w[1].copy_(change(p.w[0]))
    p.previous[0].normal_()
    p.previous[1].copy_(p.previous[0,idx]*signs)
    p.step(x)
    torch.testing.assert_close(p.previous[1],p.previous[0,idx]*signs)
    torch.testing.assert_close(p.delta[1],change(p.delta[0]))
