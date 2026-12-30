"""CAMB engines: 'camb' against CLASS (growth, distances, P_cb, through the Correlator), and 'camb2017_PTsettings', the 2017 code with the PT challenge physics."""
import numpy as np
import pytest

from pybird.correlator import Correlator

camb = pytest.importorskip("camb")
classy = pytest.importorskip("classy")
from pybird.cosmo import Camb

BASE = {'h': 0.654083, 'omega_b': 0.0214394, 'omega_cdm': 0.115, 'ln10^{10}A_s': 3.05147, 'n_s': 0.9649}
CASES = {'lcdm': {}, 'mnu': {'m_ncdm': 0.06, 'N_ncdm': 1, 'N_ur': 2.0328}, 'w0wa': {'w0_fld': -0.9, 'wa_fld': -0.3, 'Omega_Lambda': 0.}, 'curved': {'Omega_k': 0.02}}


def _engines(extra, z=0.61):
    out = []
    for E in (classy.Class, Camb):
        M = E(); M.set({**BASE, **extra}); M.set({'output': 'mPk', 'P_k_max_h/Mpc': 2., 'z_max_pk': z}); M.compute(); out.append(M)
    return out


@pytest.mark.parametrize("case", CASES)
def test_camb_growth_distances_and_power_match_class(case):
    """CLASS's scale-independent growth (cdm + baryon source), distances and sound horizon to 1e-5; P(k) to the CAMB-CLASS difference (~1e-3), down to 1e-5 h/Mpc (CAMB extrapolated as k^n_s)"""
    C, M, z = *_engines(CASES[case]), 0.61
    for name in ('scale_independent_growth_factor', 'scale_independent_growth_factor_f', 'Hubble', 'angular_distance'):
        np.testing.assert_allclose(getattr(M, name)(z), getattr(C, name)(z), rtol=1e-5, err_msg=name)
    np.testing.assert_allclose([M.rs_drag(), M.Omega0_m()], [C.rs_drag(), C.Omega0_m()], rtol=1e-4)
    np.testing.assert_allclose(M.Omega_nu(), C.Omega_nu, rtol=2e-3, atol=1e-12)  # the m_nu -> omega_nu constants differ by 1e-3
    k, h = np.geomspace(1e-4 if case == 'curved' else 1e-5, 2., 60), C.h()  # below the curvature scale (~5e-5 h/Mpc) CLASS departs from P ∝ k^n_s
    pk = 'pk_cb_lin' if CASES[case].get('m_ncdm') else 'pk_lin'
    np.testing.assert_allclose([getattr(M, pk)(q * h, z) for q in k], [getattr(C, pk)(q * h, z) for q in k], rtol=3e-3)


def test_camb_correlator_matches_class(make_bias):
    """Correlator with cosmo_module='camb' (massive neutrinos: P_cb) against 'class': P0, P2 to the CAMB-CLASS difference"""
    cosmo, xdata, out = {**BASE, **CASES['mnu']}, np.linspace(0.02, 0.2, 10), []
    for module in ('class', 'camb'):
        c = Correlator({'output': 'bPk', 'multipole': 2, 'xdata': xdata, 'z': .61, 'eft_basis': 'eth'}); c.compute(cosmo, cosmo_module=module)
        out.append((c.get(make_bias(c)), c.cosmo))
    (a, ca), (b, cb) = out
    np.testing.assert_allclose(cb['f'], ca['f'], rtol=1e-5)
    np.testing.assert_allclose(cb['pk_lin'], ca['pk_lin'], rtol=3e-3)  # P_cb with massive neutrinos
    assert np.max(np.abs(b - a)) / np.max(np.abs(a[0])) < 3e-3


def _camb2017_or_skip():
    from pybird.cosmo import camb2017_binary
    if not camb2017_binary().exists(): pytest.skip("CAMB Aug2017 executable not built (pybird.cosmo.build_camb2017())")


def test_camb2017_ptsettings_is_the_2017_code_with_the_challenge_physics():
    """camb2017_PTsettings: background and growth of CAMB 2 with the ini's physics; P(k) within the 2017-to-today CAMB difference (~1e-3) but not equal to it"""
    _camb2017_or_skip()
    from pybird.cosmo import Camb2017PT
    out = []
    for E, extra in ((Camb2017PT, {}), (Camb, {'N_ur': 3.046, 'YHe': 0.2454, 'tau_reio': 0.09})):
        M = E(); M.set({**BASE, **extra, 'output': 'mPk', 'P_k_max_h/Mpc': 2., 'z_max_pk': 0.61}); M.compute(); out.append(M)
    A, B, h, k = *out, out[0].h(), np.geomspace(1e-5, 2., 80)
    for name in ('scale_independent_growth_factor', 'scale_independent_growth_factor_f', 'Hubble', 'angular_distance'):
        np.testing.assert_allclose(getattr(A, name)(0.61), getattr(B, name)(0.61), rtol=1e-12, err_msg=name)
    r = np.array([A.pk_lin(q * h, 0.61) / B.pk_lin(q * h, 0.61) for q in k]) - 1
    assert 1e-4 < np.abs(r).max() < 3e-3
    np.testing.assert_allclose([A.pk_lin(q * h, 0.) / A.pk_lin(q * h, 0.61) for q in (1e-3, 0.1)], (1. / A.scale_independent_growth_factor(0.61))**2, rtol=2e-4)  # scale-independent growth between the two outputs


def test_camb2017_ptsettings_rejects_physics_outside_the_challenge_ini():
    _camb2017_or_skip()
    from pybird.cosmo import Camb2017PT
    for extra in ({'m_ncdm': 0.06}, {'w0_fld': -0.9}, {'Omega_k': 0.01}):
        M = Camb2017PT(); M.set({**BASE, **extra})
        with pytest.raises(ValueError): M.compute()
