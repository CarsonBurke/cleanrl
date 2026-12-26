import sys, pickle, torch
import stub
from stub import *
path, out = sys.argv[1], sys.argv[2]; sys.argv = ["old.py"] + sys.argv[3:]
src = open(path).read().replace('assert torch.cuda.is_available(), "CUDA is required"', '')
FAKE = '''
import stub as _st
class _M:
    def __init__(s, g, m=None): s.g, s.m = g, m
    def state_dict(s): return {**(s.m.state_dict() if s.m else {}), "v": torch.tensor([s.g.steps])}
    def named_parameters(s): return s.m.named_parameters()
class TD7Agent:
    def __init__(s, sd, ad, coords, mx, args, device, writer):
        s.args = args; s.f = _st.FakeLearner([0], None, sd, ad, 18, 0, 1000); s.steps = 0; s.staged = 0; s.staging_np = s.f.staging_np[0]
        s.state_dim, s.action_dim = sd, ad; s.sync()
    def sync(s):
        first = not hasattr(s, "real")
        if first: s.real = {"fixed_encoder": Encoder(25, 6), "actor": Actor(25, 6, 18, state_dependent=True)}  # the same modules for life
        e, a = s.real["fixed_encoder"], s.real["actor"]; v = [torch.tensor(x.T.copy()) for x in s.f.v[0]]
        with torch.no_grad():
            for i, l in enumerate((e.zs1, e.zs2, e.zs3, a.l0, a.l1, a.l2)): l.weight.copy_(v[2*i]); l.bias.copy_(v[2*i+1][:, 0])
            a.l3.weight.copy_(v[12][:6]); a.l3_logstd.weight.copy_(v[12][6:]); a.l3.bias.copy_(v[13][:6, 0]); a.l3_logstd.bias.copy_(v[13][6:, 0])
        if first: s.policy = HostPolicy(e, a)
        s.policy.refresh()
    stage = _REAL.stage; select_action = _REAL.select_action
    encoder = critic = property(lambda s: _M(s))
    actor, fixed_encoder = (property(lambda s, n=n: _M(s, s.real[n])) for n in ("actor", "fixed_encoder"))
    change_scale = property(lambda s: s.f.S["change_scale"][0].clone())
    def set_allocation(s, x): s.f.set_allocation(0, x)
    def practise(s, x): assert s.f.ev[0][-1][0] == "rows"; s.f.set_goal(0, x); s.f.ev[0][-2:] = s.f.ev[0][:-3:-1]  # the stack sets the goal before it uploads
    def flush(s): s.f.append([s.staged]); s.staged = 0
    def train_burst(s, n): s.f.train([n]); s.f.refresh_policy(); s.steps = s.f.steps[0]; s.sync()
'''
src = src.replace('\nif __name__ == "__main__":', '\n_REAL = TD7Agent\n' + FAKE + '\nif __name__ == "__main__":')
import types; m = types.ModuleType("__main__x"); m.__file__ = path; m.__dict__["__name__"] = "__main__"
sys.modules["__main__"].__dict__.update({}); exec(compile(src, path, "exec"), m.__dict__)
pickle.dump(m.agent.f.ev[0], open(out, "wb"))
