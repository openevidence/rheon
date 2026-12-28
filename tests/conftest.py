"""A device for the tests that need one: CuPy, or with RHEON_TEST_TORCH set what stands in for it if only Torch is installed."""
import os
import sys

import pytest

if os.environ.get("RHEON_TEST_TORCH"):
    sys.modules["cupy"] = None


@pytest.fixture
def cp():
    from rheon.device import cuda_array

    array = cuda_array("cuda")
    if array is None or int(array.cuda.Device().compute_capability) < 80:
        pytest.skip("CUDA device with integer matrix instructions required")
    if array.__name__ != "cupy":
        import torch

        array.cuda.Stream = lambda non_blocking: torch.cuda.stream(torch.cuda.Stream())
    return array


@pytest.fixture
def pool(cp, monkeypatch):
    """The memory of everything that asks for a pool of its own. Torch has a single one."""
    if cp.__name__ != "cupy":
        pytest.skip("CuPy required")
    pool = cp.cuda.MemoryPool()
    monkeypatch.setattr(cp.cuda, "MemoryPool", lambda: pool)
    return pool
