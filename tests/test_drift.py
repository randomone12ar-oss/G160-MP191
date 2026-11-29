import numpy as np

from src.mp191.drift import psi


def test_psi_same_data_is_near_zero():
    arr = np.random.default_rng(0).normal(10, 2, 500)
    assert psi(arr, arr) < 0.01


def test_psi_shifted_data_is_large():
    rng = np.random.default_rng(0)
    tr = rng.normal(10, 2, 500)
    lt = rng.normal(15, 2, 500)
    assert psi(tr, lt) > 0.25