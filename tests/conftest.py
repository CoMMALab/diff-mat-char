"""Shared test configuration: tests marked ``cuda`` are skipped where newton_mk cannot run."""

import pytest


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
