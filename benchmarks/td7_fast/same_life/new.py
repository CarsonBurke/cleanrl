import importlib, os, sys, pickle, torch
import stub
from stub import *
if __name__ == "__main__":
    m = importlib.import_module("cleanrl.td7.fast." + os.environ.get("STACK", "td7_practice_stack_v1"))
    torch.cuda.is_available = lambda: True
    keep = []
    def mk(*a, **k): keep.append(FakeLearner(*a, **k)); return keep[0]
    m.StackedTD7 = mk; out = sys.argv.pop(1)
    m.main(); pickle.dump(keep[0].ev, open(out, "wb"))
