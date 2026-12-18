import numpy as np
import pytest


@pytest.fixture
def setup():
    rng = np.random.default_rng(1)
    n = 400
    t = np.sort(rng.uniform(0, 20, n))            # irregular sampling
    sigma = rng.uniform(0.5, 1.5, n)
    freqs = np.linspace(0.0537, 3.011, 60)
    A = np.column_stack([np.sin(2 * np.pi * t / 15 + 1), np.cos(2 * np.pi * t / 9),
                         (t - 10) / 10, np.sin(2 * np.pi * t / 4)])
    y = 3 * np.sin(2 * np.pi * 0.7 * t) + A @ np.array([2.0, -1.0, 3.0, 0.5]) + 5.0 + sigma * rng.standard_normal(n)
    return dict(t=t, sigma=sigma, freqs=freqs, A=A, y=y, rng=rng)
