"""Keep compiler caches on disk even when tests compile outside a trainer."""

import os
from pathlib import Path
import shutil
import tempfile

from cleanrl.shared.runtime import configure_compile_cache


def pytest_configure(config):
    configure_compile_cache()
    # Tests write throwaway run logs; their scalar-cache entries must not join the real one.
    root = Path(__file__).resolve().parents[1] / ".cache"
    root.mkdir(exist_ok=True)
    config._scalar_cache = tempfile.mkdtemp(prefix="pytest_scalars_", dir=root)
    os.environ["CLEANRL_SCALAR_CACHE"] = config._scalar_cache


def pytest_unconfigure(config):
    shutil.rmtree(config._scalar_cache, ignore_errors=True)
