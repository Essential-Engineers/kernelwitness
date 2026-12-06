import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a CUDA GPU (correctness only; load is fine)")
    config.addinivalue_line("markers", "idle_gpu: timing tests; run only when the GPU is idle")
    config.addinivalue_line("markers", "slow: takes minutes")


@pytest.fixture(scope="session")
def cuda():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    return torch
