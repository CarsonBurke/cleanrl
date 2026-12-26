"""The stacked trainer, unchanged but for its arms' learners: arm i draws its batches from stream FIRST + i. Usage new.py FIRST [its own options]."""

import itertools
import sys
from pathlib import Path

stream, path = itertools.count(int(sys.argv.pop(1))), Path("cleanrl/td7/fast/td7_practice_stack_v1.py").resolve()
source, at = path.read_text(), "for f in fields(LearnerArm) if hasattr(arm, f.name)})"
assert source.count(at) == 1, source.count(at)
sys.path[0], sys.argv[0] = str(path.parent), str(path)
source = source.replace(at, at[:-2] + "} | {'seed': next(stream)})")
globals()["__file__"] = str(path)
exec(compile(source, str(path), "exec"), globals())
