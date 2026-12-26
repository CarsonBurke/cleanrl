"""The old control trainer, unchanged but for where its batches' random numbers come from: usage old.py STREAM [its own options].
The seed is a constant of the captured graph, so it is set just before the capture; weights, bodies and action noise stay at --seed."""

import sys
from pathlib import Path

stream, path = int(sys.argv.pop(1)), Path("cleanrl/td7/selves/td7_practice_control_v2.py").resolve()
source, at = path.read_text(), "        self.graphs = capture_steps("
assert source.count(at) == 1
sys.path[0], sys.argv[0] = str(path.parent), str(path)
source = source.replace(at, f"        torch.cuda.manual_seed({stream})\n{at}")
globals()["__file__"] = str(path)
exec(compile(source, str(path), "exec"), globals())
