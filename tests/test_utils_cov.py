"""Gaussian bispectrum covariances on finite bins (utils_cov)."""

import numpy as np

from pybird.bk_projection import get_mat_leg_to_tSH
from pybird.utils import gauss_legendre_interval
from pybird.utils_cov import get_cov_b_PPP, get_cov_bk_legendre, get_cov_tSH_gauss, tSH_kernel

MULTIPOLES = [{'l1': 0, 'l2': 0, 'L': 0}, {'l1': 1, 'l2': 1, 'L': 0}, {'l1': 2, 'l2': 0, 'L': 2}, {'l1': 0, 'l2': 2, 'L': 2}, {'l1': 1, 'l2': 1, 'L': 2}]
ipk = lambda k: 2e4 * k / (1 + (k / 0.02) ** 2.5)


def test_tSH_kernel_matches_projection_matrix():
    k1, k2 = np.array([0.05, 0.08, 0.1]), np.array([0.07, 0.08, 0.15])
    _, _, k123, mat = get_mat_leg_to_tSH((k1, k2), l1l2L=MULTIPOLES, nmu=16)
    w = gauss_legendre_interval(16, -1., 1.)[1]
    np.testing.assert_allclose(mat, 0.5 * w * tSH_kernel(*k123, MULTIPOLES), rtol=0, atol=1e-13)


def test_tSH_covariance_projection_and_equal_leg_degeneracy():
    c = np.arange(0.015, 0.08, 0.01)
    k12 = np.array([(a, b) for i, a in enumerate(c) for b in c[i:]]).T
    n, eq = k12.shape[1], np.isclose(*k12)
    D, R = get_cov_tSH_gauss(k12, 0.01, ipk, 2., 0.8, MULTIPOLES, nk=4, nmu=4, rotated=True)
    s = np.sqrt(np.diag(D))
    np.testing.assert_array_equal(D, D.T)
    np.testing.assert_allclose((R - D)[:n, :n] / np.outer(s[:n], s[:n]), 0, atol=1e-12)  # B000: the projection of the Legendre covariance is exact
    np.testing.assert_allclose(D[2 * n + np.where(eq)[0]], D[3 * n + np.where(eq)[0]], rtol=1e-4)  # B202 = B022 on k1 = k2, up to the quadrature


def test_legendre_covariance_symmetries_and_thin_shell_limit():
    k123 = np.array([[0.05, 0.05, 0.05], [0.04, 0.04, 0.07], [0.03, 0.05, 0.07]]).T
    C = get_cov_bk_legendre(k123, 0.01, ipk, 2., 0.8, nk=4, nmu=4)
    np.testing.assert_allclose(C, np.swapaxes(C, 1, 2), rtol=1e-8)
    np.testing.assert_allclose(C[0, [1, 2, 3], [1, 2, 3]], C[0, 1, 1], rtol=1e-8)  # equilateral: Q1, Q2, Q3 alike
    np.testing.assert_allclose(C[1, 1, 1], C[1, 2, 2], rtol=1e-10)  # isosceles k1 = k2
    k = np.array([[0.1], [0.13], [0.17]])  # scalene, thin shell, f = 0: monopole of the thin-shell Kaiser formula
    np.testing.assert_allclose(get_cov_bk_legendre(k, 0.001, ipk, 2., 0., nk=4, nmu=4)[0, 0, 0], get_cov_b_PPP(k, 0.001, ipk, 2., 0.)[0, 0], rtol=1e-3)


def test_thin_shell_symmetry_factors_survive_round_off():
    """The 6 (equilateral) and 2 (isosceles) of the thin-shell variance are found on effective sides equal up to round-off (exact equality missed them: 0 of 84 BOSS
    isosceles bins), and no 0.5 factor halves the flattened bins (the finite-bin variance is larger there, not smaller)."""
    from pybird.utils_cov import _ppp_symmetry, get_cov_b_PPP_full
    K = np.array([[0.05, 0.05, 0.05], [0.04, 0.04, 0.07], [0.03, 0.07, 0.07], [0.03, 0.05, 0.08], [0.03, 0.05, 0.07]]).T
    Ke = K * (1 + 1e-13 * np.array([[1, -2, 3, 1, 2], [-1, 1, -3, 2, 1], [2, 1, 1, -1, 3]]))
    np.testing.assert_array_equal(_ppp_symmetry(Ke), [6., 2., 2., 1., 1.])
    for fn in (get_cov_b_PPP, get_cov_b_PPP_full): np.testing.assert_allclose(np.diag(fn(Ke, 0.01, ipk, 2., 0.8)), np.diag(fn(K, 0.01, ipk, 2., 0.8)), rtol=1e-10)


def test_analytic_fake_bk_covariance_is_the_finite_bin_gaussian(tmp_path):
    """Fake: the B0 variance is that of the finite bins at the centres (get_cov_bk_legendre), not the thin-shell formula at the effective sides"""
    from types import SimpleNamespace
    from pybird.fake import Fake
    K = np.array([[0.05, 0.05, 0.05], [0.04, 0.04, 0.07], [0.03, 0.05, 0.08], [0.03, 0.05, 0.07]]).T
    kin = np.geomspace(1e-4, 1., 400)
    class Engine:
        bird = SimpleNamespace(f=0.8, kin=kin, Pin=ipk(kin))
        def compute(self, *_a, **_k): pass
        def get(self, _n): return np.ones((1, K.shape[1]))
    class Writer:
        def write_common(self, *_a, **_k): pass
        def write_bk(self, _sky, values, **kw): self.bk = kw
    fake = Fake.__new__(Fake)
    fake.n_sky, fake.c, fake.fiducial_nuisance = 1, {"output": "bBk", "bk_multipole": [{"l": 0, "mu_i": 1}], "eft_prior": {}}, [{"Bb1": 2.0}]
    fake.cosmo, fake.boltzmann, fake.e, fake.io = {}, "Symbolic", [Engine()], Writer()
    fake.cov, fake.cov_bk, fake.cov_pkbk = None, None, None
    fake.k123, fake.k123_eff, fake.bk_binsize = [K], [K * (1 + 1e-13)], 0.01
    fake.save_dict_to_hdf5 = lambda *_a, **_k: None
    fake.zmin = fake.zmax = fake.zeff = [0.5]; fake.Omega_m_fid = 0.31; fake.H_fid = fake.D_fid = [1.0]; fake.Veff, fake.nbar = [1e9], [3e-4]
    fake.kd, fake.dk, fake.path = np.array([0.05]), 0.01, str(tmp_path)
    fake.fake_data_filename = "f.h5"; fake.path_to_file = str(tmp_path / "f.h5"); fake.path_to_config = str(tmp_path / "f.yaml")
    fake.set()
    np.testing.assert_allclose(np.diag(fake.io.bk["cov_bk"]), get_cov_bk_legendre(K, 0.01, ipk, 2.0, 0.8, Vs=1e9, nbar=3e-4)[:, 0, 0], rtol=1e-3) # the fake interpolates P_lin linearly
