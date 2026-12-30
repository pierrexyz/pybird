"""pybird.utils: finite differences with per-axis steps."""
import numpy as np

from pybird.utils import diff_all


def test_diff_all_uses_per_axis_steps():
    def f(x): return np.array([x[0]**2 * x[1] + 3 * x[1]**3 + x[0] * x[1]])
    x0 = np.array([2.0, 0.5])
    _, J, H, T = diff_all(f, x0, max_order=3, epsilon=np.array([1e-2, 3e-3]))
    a, b = x0
    np.testing.assert_allclose(J[0], [2 * a * b + b, a**2 + 9 * b**2 + a], rtol=1e-4)
    np.testing.assert_allclose(H[0], [[2 * b, 2 * a + 1], [2 * a + 1, 18 * b]], rtol=1e-6)
    np.testing.assert_allclose(T[0], [[[0, 2], [2, 0]], [[2, 0], [0, 18]]], atol=1e-5)
