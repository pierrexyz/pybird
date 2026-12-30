"""Spherical-harmonic bispectrum basis (bk_harmonics.py): the per-triangle rotation from the Legendre multipoles against direct angular projection, permutations,
flattened triangles, SH outputs and marginalisation, and the JAX path."""
from itertools import permutations

import numpy as np
import pytest

from pybird.bk_common import AP_MULTIPOLES
from pybird.bk_harmonics import (
    SH_MULTIPOLES, legendre_to_sh_matrix, sh_to_legendre_matrix,
    sh_permutation_matrix, harmonic_geometry,
)
from pybird.correlator import Correlator

K = np.array([[.045, .07, .06], [.063, .055, .08], [.081, .095, .10]])


def config(**updates):
    result = dict(output='bBk', z=.57, bk_basis='sh', bk_sh_multipole=SH_MULTIPOLES,
                  k123=K, k123_eff=K, bk_binsize=.005, with_bk_tree_level=True,
                  with_bk_resum=False, with_exact_time=False)
    result.update(updates)
    return result


def test_rotation_matches_independent_angular_projection():
    z, w = np.polynomial.legendre.leggauss(32)
    z = z[:, None]
    phi = np.arange(64)[None, :] * 2*np.pi/64
    for k1, k2, k3 in K.T:
        y = (k3*k3-k1*k1-k2*k2)/(2*k1*k2)
        mu1 = np.broadcast_to(z, (32, 64))
        mu2 = y*z + np.sqrt((1-y*y)*(1-z*z))*np.cos(phi)
        mu3 = -(k1*mu1+k2*mu2)/k3
        b = 2 + .3*mu1**2 + .7*mu2**2 + .2*mu1*mu2 + .1*mu3**4
        average = lambda x: np.sum(w[:, None]*x)/(2*64)
        q = np.array([average(b)] + [5*average((3*mu*mu-1)*b/2) for mu in [mu1, mu2, mu3]])
        h = np.array([average(b), 5*average((3*mu1*mu1-1)*b/2),
                      5*average(-np.sqrt(1.5)*mu1*np.sqrt(1-mu1*mu1)*np.cos(phi)*b),
                      5*average(np.sqrt(3/8)*(1-mu1*mu1)*np.cos(2*phi)*b)])
        np.testing.assert_allclose(legendre_to_sh_matrix(np.array([[k1], [k2], [k3]]), eps=0)[:, :, 0] @ q,
                                   h, atol=1.e-13)


def test_permutation_and_roundtrip():
    k = np.sort(K, axis=0)
    h = np.arange(12).reshape(4, 3)/10
    q = np.einsum('abk,bk->ak', sh_to_legendre_matrix(k), h)
    for perm in permutations(range(3)):
        kp = k[list(perm)]
        expected = np.einsum('abk,bk->ak', legendre_to_sh_matrix(kp, eps=0), q[[0]+[i+1 for i in perm]])
        actual = np.einsum('abk,bk->ak', sh_permutation_matrix(kp, eps=0), h)
        np.testing.assert_allclose(actual, expected, atol=1.e-13)
    np.testing.assert_array_equal(sh_permutation_matrix(k), np.broadcast_to(np.eye(4)[:, :, None], (4, 4, 3)))


def test_flattened_boundary_and_nearby_physical_modes():
    for y in [-1., -1.+1.e-6, 1.-1.e-6, 1.]:
        k1, k2 = .06, .09
        k3 = np.sqrt(k1*k1+k2*k2+2*k1*k2*y)
        k = np.array([[k1], [k2], [k3]])
        h = np.array([[1.], [.4], [.2*np.sqrt(1-y*y)], [.1*(1-y*y)]])
        q = np.einsum('abk,bk->ak', sh_to_legendre_matrix(k), h)
        actual = np.einsum('abk,bk->ak', legendre_to_sh_matrix(k), q)
        assert np.isfinite(actual).all()
        if abs(y) == 1:
            np.testing.assert_array_equal(actual[2:], 0.)
            for perm in permutations(range(3)):
                np.testing.assert_array_equal(sh_permutation_matrix(k[list(perm)])[2:], 0.)
        else:
            # Test the specified regularization, not an exact inverse near the boundary.
            _, _, a1, a2, _, b1, b2 = harmonic_geometry(k)
            determinant = 2*(a2*b1-a1*b2)
            expected = h.copy()
            expected[2:] *= np.abs(determinant)/(np.abs(determinant)+1.e-11)
            np.testing.assert_allclose(actual, expected, atol=1.e-10)
            assert np.any(actual[2:] != 0.)


def test_basis_options_and_legacy_alias():
    c = Correlator(config(), load_engines=False)
    assert c.c['bk_basis'] == 'sh' and c.c['with_bk_sh']
    assert c.co.bk_multipole == AP_MULTIPOLES
    assert len(c.c['bk_loop_matrix_path'] or []) == 0  # tree only
    c = Correlator(config(real_space=True), load_engines=False)
    assert c.co.sh_multipole == SH_MULTIPOLES[:1]
    c = Correlator(dict(output='bBk', with_bk_tripoSH=True, k12=K[:2]), load_engines=False)
    assert c.c['bk_basis'] == 'tripoSH'
    for updates in [dict(with_bk_tripoSH=True), dict(bk_sh_multipole=[{'l': 4, 'm': 0}]),
                    dict(bk_basis='invalid'), dict(bk_sh_multipole=[]),
                    dict(bk_sh_multipole=[SH_MULTIPOLES[0]]*2)]:
        with pytest.raises(ValueError): Correlator(config(**updates), load_engines=False)


@pytest.mark.slow
@pytest.mark.parametrize('binning', [False, True])
@pytest.mark.parametrize('ap_method', [None, 'linear', 'tree:integral loop:linear'])
def test_sh_tree_output_and_marginalization(binning, ap_method, linear_cosmology, make_bias):
    c = Correlator(config(with_bk_binning=binning, with_bk_ap=ap_method is not None,
        with_bk_ap_method=ap_method or 'linear',
        H_fid=float(linear_cosmology['H'])*.99, D_fid=float(linear_cosmology['DA'])/1.01))
    c.compute(linear_cosmology)
    bias = make_bias(c)
    base = np.asarray(c.get(bias))
    assert base.shape == (4, K.shape[1]) and np.isfinite(base).all()
    for name in ['Bd1', 'Be1', 'Be5']:
        row = np.asarray(c.getmarg(bias, [name]))[0].reshape(base.shape)
        shifted = np.asarray(c.get({**bias, name: bias[name]+.1}))
        np.testing.assert_allclose(shifted-base, .1*row, rtol=1.e-7, atol=1.e-5)


@pytest.mark.slow
def test_sh_monopole_and_selection(linear_cosmology, make_bias):
    full = Correlator(config())
    subset = Correlator(config(bk_sh_multipole=[SH_MULTIPOLES[3], SH_MULTIPOLES[0]]))
    mono = Correlator(config(bk_sh_multipole=SH_MULTIPOLES[:1]))
    for c in [full, subset, mono]: c.compute(linear_cosmology)
    expected = np.asarray(full.get(make_bias(full)))
    np.testing.assert_allclose(subset.get(make_bias(subset)), expected[[3, 0]])
    np.testing.assert_allclose(mono.get(make_bias(mono)), expected[:1], rtol=1.e-10, atol=1.e-6)


@pytest.mark.slow
def test_sh_spline_matches_rotated_direct_tree(linear_cosmology, make_bias):
    leg = Correlator(config(bk_basis='legendre', bk_multipole=AP_MULTIPOLES))
    sh = Correlator(config())
    for c in [leg, sh]: c.compute(linear_cosmology)
    expected = np.einsum('abk,bk->ak', legendre_to_sh_matrix(K), leg.get(make_bias(leg)))
    actual = sh.get(make_bias(sh))
    # Different order of spline/rotation: allow the intermediate-spline error (1.1e-3 of B00 on the default tree grid, 5.5e-4 with bk_accboost=2: the level of the Legendre
    # interpolation error, ~0.02 sigma of a Stage IV bin)
    np.testing.assert_allclose((actual-expected)/expected[0], 0., atol=1.5e-3)


@pytest.mark.parametrize('high', [False, True])
@pytest.mark.parametrize('middle', [(2,), (2, 3)])
def test_shared_sh_spline_with_precomputed_geometry(high, middle, monkeypatch):
    c = Correlator(config())
    co = c.co
    k = co._k123 if high else co._k123_low
    values = np.arange(1., 4*np.prod(middle)+1).reshape(4, *middle, 1) * np.sum(k, axis=0)
    requested = [SH_MULTIPOLES[3], SH_MULTIPOLES[0]]
    spline = co.get_spline_3d_sh(values, method='linear', output_multipoles=requested)
    raw = co.get_spline_3d(values, method='linear')(np.sort(K, axis=0))
    expected = np.einsum('abk,b...k->a...k', sh_permutation_matrix(K), raw)[[3, 0]]
    np.testing.assert_allclose(spline(K), expected)
    # Geometry must be reused, not recomputed per template or cosmology.
    monkeypatch.setattr('pybird.bk_harmonics.sh_permutation_matrix',
                        lambda *a, **kw: pytest.fail('must reuse prepared geometry'))
    prepared = co.get_spline_3d_sh(values, method='linear', output_multipoles=requested)
    np.testing.assert_allclose(prepared(K, geometry=c.bk_projection.sh_queries['output']), expected)
    with pytest.raises(ValueError, match='internal SH components'):
        co.get_spline_3d_sh(values[:1])


@pytest.mark.slow
@pytest.mark.parametrize('binning', [False, True])
def test_sh_png_tree(binning, cosmological_parameters, make_bias):
    c = Correlator(config(with_bk_binning=binning, with_fnl=True,
                          fnl_shape=['eq']))
    c.compute(cosmological_parameters, cosmo_module='Symbolic')
    result = c.get(make_bias(c, fnl_eq=1.))
    assert result.shape == (4, K.shape[1]) and np.isfinite(result).all()
    assert c.bird.B211fnl.shape == (4, 1, 20, K.shape[1])
    assert c.bird.Bnnlo1.shape == (4, c.co.Nnnlo1, K.shape[1])
    np.testing.assert_array_equal(c.bird.Bnnlo1, 0.)


@pytest.mark.slow
@pytest.mark.parametrize('effective', [None, K])
@pytest.mark.parametrize('png', [False, True])
def test_identity_legendre_window_is_the_unwindowed_model(effective, png, linear_cosmology, make_bias):
    """An identity Legendre window at the output triangles reproduces the model without window (its outputs are labelled inputs)"""
    from pybird.bk_common import AP_MULTIPOLES
    out = [{'l': 0, 'mu_i': 1}, {'l': 2, 'mu_i': 3}]
    matrix = np.einsum('ab,kp->abkp', np.eye(4)[[0, 3]], np.eye(K.shape[1]))
    window = dict(arr_k=K, arr_p=K, mat_kp=matrix, input_multipoles=AP_MULTIPOLES, output_multipoles=out)
    extra = dict(with_fnl=png, fnl_shape=['eq', 'lo'] if png else None, bk_basis='legendre', bk_multipole=out)
    c = Correlator(config(**extra, k123_eff=effective, with_bk_survey_mask=True, bk_survey_mask=window))
    assert c.c['bk_basis'] == 'legendre' and not c.c['with_bk_sh']
    ref = Correlator(config(**extra, k123_eff=K, bk_kmax=c.c['bk_kmax']))
    cosmo = dict(linear_cosmology)
    if png: cosmo['alphain'] = {'k (h/Mpc)': cosmo['kk'], 'alpha': 1000*cosmo['kk']**2}
    for model in [c, ref]: model.compute(cosmo)
    bias = dict(fnl_eq=1., fnl_lo=2.) if png else {}
    np.testing.assert_allclose(c.get(make_bias(c, **bias)), ref.get(make_bias(ref, **bias)), rtol=2.e-3) # the reference is analytic at K: the tree-level grid spline error (~8e-4)


@pytest.mark.parametrize('merge', [False, True])
@pytest.mark.parametrize('binning', [False, True])
@pytest.mark.parametrize('high_stochastic', [False, True])
def test_all_template_families_use_their_internal_grid(binning, high_stochastic, merge):
    from types import SimpleNamespace
    c = Correlator(config(with_bk_binning=binning))
    p = c.bk_projection
    c.co.set_bk_diagrams(with_fnl=True, with_bk_nnlo=True, merge=merge)  # every template family (merged: the one-loop ones in Bloop)
    bird = SimpleNamespace(tree_level=False, with_bk_nnlo=True, with_fnl=True)
    for name, family in p._output_templates:
        high = family in ('tree', 'png') or family == 'stoch' and high_stochastic
        k = c.co._k123 if high else c.co._k123_low
        h = np.stack([np.ones(k.shape[1]), np.full(k.shape[1], .4),
                      np.zeros(k.shape[1]), np.zeros(k.shape[1])])
        q = np.einsum('abk,bk->ak', sh_to_legendre_matrix(k), h)
        q = np.repeat(q[:, None], 2, axis=1)
        if family == 'png': q = q[:, None]
        setattr(bird, name, q)
    p.spherical_harmonics(bird)
    if binning: p.binning(bird)
    else: p.output(bird)
    def expected_at(k):
        return np.einsum('abk,b->ak', sh_permutation_matrix(k), [1., .4, 0., 0.])
    expected = (p._binning_k123(expected_at, k123_input=p.k123_3d_unsorted)
                if binning else expected_at(K))
    for name, _ in p._output_templates:
        if name not in c.co.bk_diagrams: continue
        values = getattr(bird, name)
        assert values.shape[0] == 4 and values.shape[-1] == K.shape[1]
        target = np.broadcast_to(expected.reshape((4,) + (1,)*(values.ndim-2) + (K.shape[1],)), values.shape)
        np.testing.assert_allclose(values, target, atol=1.e-8)


@pytest.mark.slow
@pytest.mark.jax
def test_jax_sh_projection_jit_and_gradient(child_env):
    import subprocess
    import sys
    for name in ('jax', 'equinox', 'interpax'): pytest.importorskip(name)
    script = '''
from pybird.config import set_jax_enabled
set_jax_enabled(True)
import jax, jax.numpy as jnp, numpy as np
from pybird.bk_common import bk_Common
from pybird.bk_harmonics import SH_MULTIPOLES, legendre_to_sh_matrix
from pybird.bk_projection import bk_Projection
from pybird.bk_treelevel import bk_TreeLevel
from types import SimpleNamespace
k = np.array([[.07,.04],[.04,.07],[.09,.11]])
co = bk_Common(with_bk=True, bk_basis='sh', sh_multipole=SH_MULTIPOLES,
               k123_cen=k, k123_eff=k, with_bk_tree_level=True, with_fnl=True)  # as the stub bird below
p = bk_Projection(co=co)
tree_engine = bk_TreeLevel.__new__(bk_TreeLevel)
tree_engine.co, tree_engine.k123, tree_engine.with_ap, tree_engine.mm = co, co._k123, False, None
tree_engine.getB211AP = lambda k, bird, fnl: jnp.ones((4, 1, k.shape[1])) * fnl
def predict(amplitude):
    tree = jnp.ones((4,1,co._k123.shape[1])) * amplitude
    stoch = jnp.ones((4,1,co._k123_low.shape[1])) * amplitude
    bird = SimpleNamespace(tree_level=True, with_fnl=True, with_bk_nnlo=False,
                           B211=tree, Bstoch1=stoch, Bstoch2=stoch,
                           B211fnl=jnp.zeros((4, 2, 1, co._k123.shape[1])))
    tree_engine.makeB211(bird, fnl=amplitude, idx_fnl_shape=0)
    tree_engine.makeB211(bird, fnl=2*amplitude, idx_fnl_shape=1)
    p.spherical_harmonics(bird)
    p.output(bird)
    return bird.B211fnl + (bird.B211 + bird.Bstoch1)[:, None]
f = jax.jit(predict)
y = f(1.); d = jax.jacfwd(f)(1.)
assert np.isfinite(y).all() and np.isfinite(d).all()
assert y.shape == (4, 2, 1, 2)
np.testing.assert_allclose(y[0, 1], y[0, 0]*4/3, rtol=1e-10, atol=1e-10)
np.testing.assert_allclose(d, (f(1.0001)-f(.9999))/.0002, rtol=1e-7, atol=1e-8)
rotation = jax.jit(legendre_to_sh_matrix)(jnp.asarray(k))
assert np.isfinite(rotation).all()
spline = co.get_spline_3d_sh(jnp.ones((4, 2, 1, co._k123.shape[1])))
dynamic = jax.jit(lambda query: spline(query))
np.testing.assert_allclose(dynamic(jnp.asarray(k)), spline(k, geometry=p.sh_queries['output']),
                           rtol=1e-10, atol=1e-10)
'''
    result = subprocess.run([sys.executable, '-c', script], env=child_env(), capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
