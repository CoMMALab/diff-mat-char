"""Shared test configuration: tests marked ``cuda`` are skipped where newton_mk cannot run."""

import os

# The GPU is shared. JAX otherwise reserves most of the card on first use, which fails (as an
# out-of-memory deep inside a kernel) the moment another job is on it. Set before JAX loads.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import pytest  # noqa: E402


def _has_newton_mk() -> bool:
    try:
        import jax
        from diff_vbd.solver.newton_mk import library

        return jax.default_backend() == "gpu" and library.jaxlib_cuda()[1] is not None
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    if _has_newton_mk():
        return
    skip = pytest.mark.skip(reason="needs a CUDA device and the newton_mk libraries")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)
