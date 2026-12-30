"""Closure-split quadrature of triangle bins, and (k1, k2) bins for tripoSH."""

import inspect

import numpy as np
import pytest

from pybird.bk_projection import precompute_gauss_geometry_k12, precompute_geometry_k123


def _bins(dk, kmin=0.01, kmax=0.20):
    c = np.arange(kmin + dk / 2, kmax - dk / 2 + 1e-9, dk)  # kmin, kmax are bin edges
    return np.array([(a, b, d) for i, a in enumerate(c) for j, b in enumerate(c[i:], i) for d in c[j:] if d <= a + b + 1e-9]).T


def _sorted_leg_function(*k):  # smooth in the sorted legs, kinked on the isosceles planes in the unsorted ones
    q1, q2, q3 = np.sort(k, axis=0)
    return np.exp(3 * q1 / q3 - 2 * q2 / q3) * np.sin(40 * q3 + 10 * q1)


def _average(pre, f):
    k1, k2, mu = pre["k1"], pre["k2"], pre["mu"]
    return np.add.reduceat(f(k1, k2, np.sqrt(k1**2 + k2**2 + 2 * k1 * k2 * mu)) * pre["M"] * pre["W"], pre["offsets"][:-1]) / pre["binvol"]


@pytest.mark.parametrize("dk, kmin", [(0.01, 0.01), (0.02, 0.01), (0.02, 0.005)])
def test_k123_bin_volume_and_average(dk, kmin):
    """Exact bin volumes (analytic on closed bins), product rule on plain bins, fast convergence for kinked integrands."""
    k123 = _bins(dk, kmin=kmin)
    c1, c2, c3 = k123
    closed = np.minimum.reduce([c1 + c2 - c3, c2 + c3 - c1, c3 + c1 - c2]) > 1.5 * dk * (1 + 1e-9)  # no closure plane crosses the box
    plain = closed & ~np.isclose(c1, c2) & ~np.isclose(c2, c3)  # no isosceles plane either
    assert plain.any() and (~closed).any()
    pre, ref = precompute_geometry_k123(k123, dk), precompute_geometry_k123(k123, dk, nk=12, nmu=12)
    nk, nmu = (inspect.signature(precompute_geometry_k123).parameters[n].default for n in ("nk", "nmu"))
    np.testing.assert_array_equal(np.diff(pre["offsets"])[plain], nk**2 * nmu) # plain bins: the nk x nk x nmu product rule
    a, b = np.maximum(k123 - dk / 2, 0), k123 + dk / 2
    np.testing.assert_allclose(pre["binvol"][closed], np.prod((b**2 - a**2) / 2, axis=0)[closed], rtol=1e-12)
    np.testing.assert_allclose(pre["binvol"], ref["binvol"], rtol=1e-12)
    np.testing.assert_allclose(_average(pre, _sorted_leg_function), _average(ref, _sorted_leg_function), rtol=0, atol=1e-3)


def test_k123_geometry_float32_centres():
    """Bin centres rounded to float32 (data k123 under JAX float32) give the same quadrature as the exact centres: adjacent bins stay adjacent, not overlapping."""
    k123 = _bins(0.01)
    pre, pre32 = (precompute_geometry_k123(k, 0.01) for k in (k123, k123.astype(np.float32).astype(float)))
    assert pre32["k1"].size < 1.01 * pre["k1"].size  # a few extra panel splits at most (a mirrored rule nearly doubles the nodes)
    np.testing.assert_allclose(_average(pre32, _sorted_leg_function), _average(pre, _sorted_leg_function), rtol=0, atol=1e-6)


def test_k12_bin_volume_and_average():
    c = np.arange(0.015, 0.15, 0.01)
    k12 = np.array([(a, b) for i, a in enumerate(c) for b in c[i:]]).T
    f = lambda pre: (lambda q1, q2: np.exp(3 * q1 / q2) * np.sin(40 * q2 + 10 * q1))(*np.sort([pre["k1_2d"], pre["k2_2d"]], axis=0))
    average = lambda pre: np.sum(f(pre) * pre["M"] * pre["W"], axis=(1, 2)) / pre["binvol"]
    pre, ref = precompute_gauss_geometry_k12(k12, 0.01, 4), precompute_gauss_geometry_k12(k12, 0.01, 20)
    a, b = k12 - 0.005, k12 + 0.005
    np.testing.assert_allclose(pre["binvol"], np.prod((b**3 - a**3) / 3, axis=0), rtol=1e-13)
    np.testing.assert_allclose(average(pre), average(ref), rtol=0, atol=1e-5)


def test_k12_bins_of_labelled_functions():
    """A labelled (asymmetric) function f(k1, k2) binned on (a, b) equals f(k2, k1) on (b, a), and on diagonal bins both averages agree (B_022(k, k) = B_202(k, k))."""
    c = np.arange(0.015, 0.15, 0.01)
    k12 = np.array([(a, b) for a in c for b in c]).T
    f = lambda q1, q2: (1 + q1 / (q1 + q2)) * np.sin(40 * q2 + 10 * q1)
    average = lambda pre, g: np.sum(g(pre["k1_2d"], pre["k2_2d"]) * pre["M"] * pre["W"], axis=(1, 2)) / pre["binvol"]
    pre, swap = precompute_gauss_geometry_k12(k12, 0.01, 4), precompute_gauss_geometry_k12(k12[::-1], 0.01, 4)
    np.testing.assert_allclose(average(pre, f), average(swap, lambda q1, q2: f(q2, q1)), rtol=1e-12, atol=1e-14)
    ref = precompute_gauss_geometry_k12(k12, 0.01, 20)
    np.testing.assert_allclose(average(pre, f), average(ref, f), rtol=0, atol=1e-5)


@pytest.mark.slow
def test_triposh_binned_partners(linear_cosmology):
    """Binned tripoSH: B_022(a, b) = B_202(b, a), and B_022 = B_202 on k1 = k2 (the binning once sorted the labelled nodes: 15% off on the first diagonal bin)."""
    from pybird.correlator import Correlator
    k12 = np.array([[0.015, 0.045, 0.1, 0.05, 0.08], [0.015, 0.045, 0.1, 0.08, 0.05]])
    c = Correlator(dict(output='bBk', bk_basis='tripoSH', k12=k12, bk_binsize=0.01, with_bk_binning=True, bk_tripoSH_multipole=[dict(l1=0, l2=2, L=2), dict(l1=2, l2=0, L=2)],
                        with_bk_tree_level=True, with_bk_resum=False, eft_basis='eth', z=linear_cosmology['z']))
    c.compute(linear_cosmology); B = np.asarray(c.get({'Bb1': 2., 'Bb2': 0.5, 'Bb5': 0.3, 'Bd1': 0.5, 'Be1': 0.2, 'Be5': 0.1}))
    np.testing.assert_allclose(B[0, :3], B[1, :3], rtol=1e-3)
    np.testing.assert_allclose(B[0, 3:], B[1, 3:][::-1], rtol=1e-3)
