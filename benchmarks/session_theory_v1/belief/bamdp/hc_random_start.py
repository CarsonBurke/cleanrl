"""Measurement only. A one-life agent (v4 or v5) whose first N acts are drawn evenly from the box, as TD7's are. It learns from every row from the start, by its own rules.
Usage: hc_random_start.py {v4|v5} N [the agent's own arguments]"""
import importlib,inspect,sys
import numpy as np
sys.path.insert(0,'.');version,N=sys.argv[1],int(sys.argv[2]);sys.argv=[sys.argv[0]]+sys.argv[3:]
M=importlib.import_module('cleanrl.one_life_neural_'+version);g=np.random.default_rng(1)
agent,=[c for _,c in inspect.getmembers(M,inspect.isclass) if c.__module__==M.__name__ and 'act' in vars(c) and 'learn' in vars(c)]
own=agent.act
def act(self):
    a=own(self);return g.uniform(-1,1,a.shape).astype(a.dtype) if self.turn_count<N else a
agent.act=act;M.main()
