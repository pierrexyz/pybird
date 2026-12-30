"""Bispectrum IR resummation: the anisotropic damping of each leg, its reduction to the isotropic one (no wiggles, real space, one loop), and the tabulated B321_I tadpole."""
import numpy as np
import pytest

from pybird.correlator import Correlator

K123 = np.array([[.03, .05, .08, .1, .06], [.04, .06, .09, .12, .1], [.05, .08, .1, .15, .14]])
MULT = [{'l': 0, 'mu_i': 1}] + [{'l': 2, 'mu_i': i} for i in (1, 2, 3)]


def _tree(cosmo, method, force_grid=False, **updates):
    c = Correlator({**dict(output='bBk', z=0.57, k123=K123, k123_eff=K123, bk_multipole=MULT, with_bk_tree_level=True, with_bk_binning=False, bk_resum_method=method), **updates})
    if force_grid: c.bk_treelevel.resum_aniso = True  # same angular quadrature as 'aniso'
    c.compute(cosmo)
    return c, np.asarray(c.bird.B211).sum(axis=1)


def test_leg_spectrum_is_the_anisotropic_resummed_one(linear_cosmology):
    """iPBtree(k, mu) = Pnw + D(k, mu) Pw, with D = e^{-k^2 S(mu)} at tree level and (1 + k^2 S(mu)) e^{-k^2 S(mu)} at one loop."""
    c, _ = _tree(linear_cosmology, 'aniso'); b = c.bird
    k, mu = b.kin[(b.kin > .02) & (b.kin < .3)][::7], .6
    S, Savg = b.Sigmat2(mu), b.Sigmat2avg
    i = np.searchsorted(b.kin, k); Pnw, Pw = np.asarray(b.Pnw)[i], np.asarray(b.Pw)[i]
    np.testing.assert_allclose(b.iPBtree(k, mu), Pnw + np.exp(-k**2 * S) * Pw, rtol=1e-10)
    x, w = np.polynomial.legendre.leggauss(4); np.testing.assert_allclose(Savg, w @ b.Sigmat2(x) / 2, rtol=1e-12)  # angular average
    b.tree_level = False
    np.testing.assert_allclose(b.iPBtree(k, mu), Pnw + (1 + k**2 * S) * np.exp(-k**2 * S) * Pw, rtol=1e-10)


def test_without_wiggles_aniso_equals_iso(linear_cosmology):
    cosmo = {**linear_cosmology, 'Pnw': linear_cosmology['pk_lin'], 'Pw': 0. * linear_cosmology['pk_lin']}
    np.testing.assert_allclose(_tree(cosmo, 'aniso')[1], _tree(cosmo, 'iso', force_grid=True)[1], rtol=1e-10)


def test_aniso_moves_the_quadrupoles_not_the_monopole(linear_cosmology):
    Biso, Baniso = _tree(linear_cosmology, 'iso', force_grid=True)[1], _tree(linear_cosmology, 'aniso')[1]
    r = np.abs(Baniso / Biso - 1)
    assert r[0].max() < 2e-3 and r[1:].max() > 5e-3


def test_real_space_aniso_is_iso(linear_cosmology):
    np.testing.assert_allclose(*(_tree(linear_cosmology, m, real_space=True, bk_multipole=MULT[:1])[1] for m in ('aniso', 'iso')), rtol=1e-12)


def test_aniso_default_and_fallback():
    base = dict(output='bBk', z=0.57, k123=K123)
    assert Correlator(base, load_engines=False).c['bk_resum_method'] == 'aniso'
    assert Correlator({**base, 'with_exact_tree_tripoSH': True}, load_engines=False).c['bk_resum_method'] == 'iso'  # no angular grid
    Correlator({**base, 'with_bk_resum': False}, load_engines=False)  # no resummation: the method is unused


LOOP = ['B321_I', 'B321_II', 'B411', 'Bctr1', 'Bctr2', 'Bstoch2']

@pytest.mark.slow
@pytest.mark.parametrize('merge', [True, False])
def test_one_loop_aniso_reduces_to_iso(linear_cosmology, monkeypatch, merge):
    """the leg decomposition and the 4x4 operators are exact for an isotropic damping (up to the interpolation of Pnw, Pw / Pnw instead of their damped sum), and without wiggles;
    merged templates: the closed form of the damping on Bloop"""
    import pybird.bk_bird as bb
    LOOP = ['Bloop', 'Bstoch2'] if merge else globals()['LOOP']
    run = lambda cosmo, method: (lambda c: (c.compute(cosmo), {n: np.asarray(getattr(c.bird, n)) for n in LOOP})[1])(Correlator(dict(output='bBk', z=0.57, k123=K123, k123_eff=K123, bk_multipole=MULT, with_bk_binning=False, bk_resum_method=method, bk_merge_templates=merge)))
    close = lambda a, b, rtol: [np.testing.assert_allclose(a[n], b[n], atol=rtol * np.abs(b[n]).max()) for n in LOOP]
    nowiggle = {**linear_cosmology, 'Pnw': linear_cosmology['pk_lin'], 'Pw': 0. * linear_cosmology['pk_lin']}
    close(run(nowiggle, 'aniso'), run(nowiggle, 'iso'), 1e-10)
    iso, aniso = run(linear_cosmology, 'iso'), run(linear_cosmology, 'aniso')
    assert all(np.abs(aniso[n] - iso[n]).max() > 1e-3 * np.abs(iso[n]).max() for n in LOOP)  # the damping is anisotropic
    _set = bb.Bispectrum.setcosmo
    def setcosmo(self, cosmo): _set(self, cosmo); self.Sigmat2 = lambda mu: self.Sigmat2avg + 0. * mu
    monkeypatch.setattr(bb.Bispectrum, 'setcosmo', setcosmo)
    close(run(linear_cosmology, 'aniso'), iso, 1e-4)

@pytest.mark.slow
def test_tabulated_tadpole_is_the_closed_form(linear_cosmology):
    from pybird.bk_uv import UV321_I
    c = Correlator(dict(output='bBk', z=0.57, k123=K123, k123_eff=K123, bk_multipole=MULT, with_bk_binning=False)); c.compute(linear_cosmology); b, nl = c.bird, c.bk_nonlinear
    direct = np.array([UV321_I(*nl.k123, 0., 0.7, 0., 0., b.P1, b.P2, b.P3, lm) for lm in c.co.bk_multipole])
    np.testing.assert_allclose(0.7 * np.einsum('lant,at->lnt', nl.Mtadpole, np.array([b.P1, b.P2, b.P3])), direct, rtol=1e-10, atol=1e-12 * np.abs(direct).max())
