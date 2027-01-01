"""Settings of all tests."""

import os

import pytest


@pytest.fixture(autouse=True)
def no_shared_cache():
    """No test finds the shared cache that a training run of an earlier one named in the environment."""
    os.environ.pop("SLAP2_F0_CACHE", None)
    yield
    os.environ.pop("SLAP2_F0_CACHE", None)
    os.environ.pop("SLAP2_F0_DEPTH", None)
