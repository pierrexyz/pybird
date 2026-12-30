"""Mixed one-loop stochastic bispectrum Bstloop (with_bk_stoch_loop): weights against the specification's formula,
polarisation identities, projections against direct angular integration, getmarg against get, merged against unmerged, the cubic modes."""
import itertools
import numpy as np
import pytest

from pybird.bk_bird import BK_VARIABLES, bk_stloop_weights
from pybird.correlator import Correlator

ALLM = [{'l': 0, 'mu_i': 1}] + [{'l': 2, 'mu_i': i} for i in (1, 2, 3)]
PAR = dict(Bb1=1.9, Bb2=-.7, Bb3=.8, Bb5=.3, Bb8=.11, Be1=1.3, Be5=.9, s2=.5, s3=.4, s5=-.6)
auto = lambda a, b, c, d: np.array([1, a, b, c, d, a * a, a * b, a * c, a * d, b * b, b * d, d * d]) # the Nloop = 12 Pk loop rows


def spec_weights(Bb1, Bb2, Bb3, Bb5, Bb8, Be1, Be5, s2, s3, s5):
    """the 12 weights of the specification (reference.weights), with the physical s3"""
    a, b, c, d, e, u, v, w, x = Bb1, Bb2, Bb3 + 15 * Bb8, Bb5, Be1, Be5 - Be1, s2, s3, s5
    return np.array([e, (e*a+u)/2, (e*b+v)/2, (e*c+w)/2, (e*d+x)/2, a*u, (a*v+b*u)/2, (a*w+c*u)/2, (a*x+d*u)/2, b*v, (b*x+d*v)/2, d*x])


def local(p, **kw):
    """local variables of bk_stloop_weights from the specification's parameters: Bs3 = s3 + e g3"""
    v = {n: 0. for n in BK_VARIABLES}; g3 = p['Bb3'] + 15 * p['Bb8']
    v.update(b1=p['Bb1'], b2=p['Bb2'], b3=p['Bb3'], b8=p['Bb8'], b5=p['Bb5'], e1=p['Be1'], e5=p['Be5'], s2=p['s2'], s5=p['s5'], s3=p['s3'] + p['Be1'] * g3,
             s3a=g3 * (p['Be5'] - p['Be1'] - p['Bb1'] * p['Be1'])); v.update(kw); return v


def test_weights_match_the_specification_in_both_cubic_modes():
    ref = spec_weights(**PAR)
    for cubic in ('exact', 'linear'): np.testing.assert_allclose(bk_stloop_weights(local(PAR), cubic), ref, rtol=1e-14, atol=1e-15)
    assert not np.allclose(bk_stloop_weights(local(PAR, s3a=0.), 'linear'), ref) # Bs3a is the only freedom beyond the specification


def test_poisson_and_three_auto_identities():
    g = np.array([1.9, -.7, .8 + 15 * .11, .3]); p = dict(PAR, Bb3=.8, Bb8=.11)
    np.testing.assert_allclose(bk_stloop_weights(local(dict(p, Be1=1., Be5=1. + g[0], s2=g[1], s3=g[2], s5=g[3])), 'exact'), auto(*g), rtol=1e-14)
    h, e = np.array([.9 - 1.3, .5, .4, -.6]) / 1.3, 1.3 # noise field e (delta_h): P^{g x eps} = e (2 P_{(g+h)/2} - (P_g + P_h)/2)
    np.testing.assert_allclose(bk_stloop_weights(local(dict(p, Be1=e, Be5=e * (1 + h[0]), s2=e * h[1], s3=e * h[2], s5=e * h[3])), 'exact'),
                               e * (2 * auto(*(g + h) / 2) - (auto(*g) + auto(*h)) / 2), rtol=1e-13)
    np.testing.assert_allclose(bk_stloop_weights(local(dict(p, Bb3=p['Bb3'] + 15, Bb8=p['Bb8'] - 1)), 'exact'), bk_stloop_weights(local(p), 'exact'), rtol=1e-13) # only g3 = Bb3 + 15 Bb8


def k123_from(nodes): return np.array([t for t in itertools.combinations_with_replacement(nodes, 3) if t[2] <= t[0] + t[1] * (1 + 1e-12)]).T
NODES = [0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.2]


def make(cosmo, **kw):
    k = np.asarray(Correlator(dict(output='bPk', z=0.57)).co.k); kn = k123_from(k[np.searchsorted(k, NODES)]) # legs on the Pk loop nodes
    c = Correlator(dict(dict(output='bPk,bBk', z=0.57, multipole=2, k123=kn, k123_eff=kn, bk_binsize=0.01, with_bk_binning=False, with_exact_time=False, bk_multipole=ALLM,
                             with_resum=False, with_bk_resum=False, with_bk_stoch_loop=True), **kw)); c.compute(cosmo); return c, k, kn


def bias(c, seed=0):
    rng = np.random.default_rng(seed); b = {n: rng.uniform(-1., 1.) for n in sorted(c.eft_parameters_list)}; b.update(Bb1=1.95, Bb2=0.41, Bb5=0.37); return b


def test_projections_match_direct_angular_integration(linear_cosmology):
    """Bstloop[comp, row] = 1/nd sum_i of the orientation average of (1, 5 L2(mu_n)) x [P0 + P2 L2(mu_i)](k_i), legs on the native Pk nodes (the spline is exact there)"""
    c, k, kn = make(linear_cosmology); T, P = np.asarray(c.bird.Bstloop), np.asarray(c.bird.Ploopl)[:2]
    mu, w = np.polynomial.legendre.leggauss(12); phi = np.arange(24) * 2 * np.pi / 24
    los = np.stack([np.outer(np.sqrt(1 - mu**2), fn(phi)) for fn in (np.cos, np.sin)] + [np.outer(mu, np.ones_like(phi))], axis=-1)
    for n, (a, b, cc) in enumerate(kn.T):
        x = np.clip((cc * cc - a * a - b * b) / (2 * a * b), -1, 1); u, v = np.array([a, 0, 0]), np.array([b * x, b * np.sqrt(1 - x * x), 0])
        L = (3 * (los @ np.array([u / a, v / b, (-u - v) / cc]).T)**2 - 1) / 2; j = np.searchsorted(k, kn[:, n])
        sky = P[0][:, j].sum(axis=1) + L @ P[1][:, j].T; basis = np.concatenate([np.ones_like(L[:, :, :1]), 5 * L], axis=-1)
        np.testing.assert_allclose(np.einsum("ijr,ijm,i->mr", sky, basis, w) / 48 / c.co.nd, T[:, :, n], rtol=0, atol=1e-12 * np.max(np.abs(T)))


def _marg_vs_get(c, b, names):
    G = np.asarray(c.getmarg(dict(b), names)); g0 = np.asarray(c.get(dict(b, **{p: 0. for p in names}), concatenated=True))
    fd = np.stack([np.asarray(c.get(dict(b, **{q: float(q == p) for q in names}), concatenated=True)) - g0 for p in names])
    np.testing.assert_allclose(G, fd, rtol=0, atol=1e-12 * np.max(np.abs(fd)))


def test_getmarg_matches_get_and_the_exact_mode(linear_cosmology):
    c, _, _ = make(linear_cosmology); b = bias(c)
    assert {'Bs2', 'Bs3', 'Bs3a', 'Bs5'} <= set(c.gauss_eft_parameters_list)
    _marg_vs_get(c, b, list(c.gauss_eft_parameters_list))
    ce, _, _ = make(linear_cosmology, bk_stoch_loop_cubic='exact'); assert 'Bs3a' not in ce.gauss_eft_parameters_list
    g3 = b['Bb3'] + 15 * b['Bb8']
    np.testing.assert_allclose(ce.get(dict(b), concatenated=True), c.get(dict(b, Bs3a=g3 * (b['Be5'] - b['Be1'] - b['Bb1'] * b['Be1'])), concatenated=True), rtol=1e-13)
    with pytest.raises(ValueError, match='bilinear'): ce.getmarg(dict(b), list(ce.gauss_eft_parameters_list))
    _marg_vs_get(ce, b, [p for p in ce.gauss_eft_parameters_list if p not in ('Bb3', 'Bb8')])


def test_merged_equals_unmerged_and_flag_off(linear_cosmology):
    out = []
    for merge in (True, False):
        c, _, _ = make(linear_cosmology, bk_merge_templates=merge, with_resum=True, with_bk_resum=True, bk_resum_method='iso'); b = bias(c)
        out.append((np.asarray(c.get(dict(b), concatenated=True)), np.asarray(c.getmarg(dict(b), list(c.gauss_eft_parameters_list)))))
    (g, m), (g0, m0) = out
    assert np.max(np.abs(g - g0)) <= 1e-12 * np.max(np.abs(g0)) and np.all(np.max(np.abs(m - m0), axis=1) <= 1e-12 * np.max(np.abs(m0), axis=1))
    off, _, _ = make(linear_cosmology, with_bk_stoch_loop=False)
    assert 'Bstloop' not in off.co.bk_diagrams and not hasattr(off.bird, 'Bstloop') and 'Bs2' not in off.gauss_eft_parameters_list


### Pk loop layouts, Bk-only runs, the Bk paths

@pytest.mark.slow
@pytest.mark.parametrize('kw', [dict(with_time=False), dict(with_time=False, with_exact_time=True), dict(with_time=False, with_quintessence=True)], ids=['Nloop22', 'Nloop35', 'Nloop35_quintessence'])
def test_loop_layouts_reduce_to_the_twelve_monomials(linear_cosmology, kw):
    """stloop_reduction reproduces bird.bloop, and Bstloop equals that of the same physics in the Nloop = 12 layout (time functions inside the templates; G1 != 1 with clustering quintessence)"""
    from pybird.bk_treelevel import stloop_reduction
    cosmo = dict(linear_cosmology, w0_fld=-0.8) if kw.get('with_quintessence') else linear_cosmology
    c, _, _ = make(cosmo, **kw); ref, _, _ = make(cosmo, **dict(kw, with_time=True)); bd = c.bird
    assert c.co.Nloop == (22 if kw == dict(with_time=False) else 35) and ref.co.Nloop == 12
    if kw.get('with_quintessence'): assert abs(bd.G1 - 1.) > 0.03
    R, g = stloop_reduction(c.co.Nloop, bd.f, bd.G1t, bd.Y1, bd.V12t, bd.G1), np.array([1.7, -0.4, 0.9, 0.6])
    bd.setBias(dict(bias(c), Bb1=g[0], Bb2=g[1], Bb3=g[2], Bb8=0., Bb5=g[3])); np.testing.assert_allclose(bd.bloop, auto(*g) @ R, rtol=1e-14)
    np.testing.assert_allclose(c.bird.Bstloop, ref.bird.Bstloop, rtol=0, atol=1e-12 * np.max(np.abs(ref.bird.Bstloop)))


@pytest.mark.slow
@pytest.mark.parametrize('cutoff', [-1, 0.5])
def test_bk_only_run_matches_the_joint_run(linear_cosmology, cutoff):
    """a Bk-only run builds the Pk loop table internally: same Bstloop and Bk model as the joint run, with the Pk UV matching at a finite cutoff (Bs3 rows were 21% off)"""
    kw = dict(with_resum=True, with_bk_resum=True, bk_resum_method='iso', renorm_cutoff=cutoff)
    j, _, _ = make(linear_cosmology, **kw); bo, _, _ = make(linear_cosmology, output='bBk', **kw); b = bias(j)
    np.testing.assert_allclose(bo.bird.Bstloop, j.bird.Bstloop, rtol=1e-13)
    g = np.asarray(bo.get(dict(b), concatenated=True)); np.testing.assert_allclose(g, np.asarray(j.get(dict(b), concatenated=True))[-g.size:], rtol=1e-12)


def _stacked_as_bstoch2(monkeypatch, cosmo, **kw):
    """Bstloop and the same rows appended to Bstoch2 before the Bk pipeline, after it"""
    from pybird.bk_treelevel import bk_TreeLevel
    orig = bk_TreeLevel.makeBstoch2
    def stacked(self, k1, k2, k3, bird): orig(self, k1, k2, k3, bird); bird.Bstoch2 = np.concatenate([np.asarray(bird.Bstoch2), np.asarray(bird.Bstloop)], axis=1)
    monkeypatch.setattr(bk_TreeLevel, 'makeBstoch2', stacked)
    k123 = k123_from(np.arange(0.02, 0.2, 0.03))
    c = Correlator(dict(dict(output='bPk,bBk', z=0.57, multipole=2, k123=k123, bk_binsize=0.03, with_bk_binning=False, with_exact_time=False, bk_multipole=ALLM, bk_resum_method='iso',
                             with_bk_stoch_loop=True), **kw)); c.compute(dict(cosmo))
    return np.asarray(c.bird.Bstoch2)[:, -12:], np.asarray(c.bird.Bstloop)


@pytest.mark.slow
@pytest.mark.parametrize('output', ['bPk,bBk', 'bBk'])
def test_binning_treats_bstloop_as_bstoch2(linear_cosmology, monkeypatch, output):
    B2, B = _stacked_as_bstoch2(monkeypatch, linear_cosmology, output=output, with_bk_binning=True)
    np.testing.assert_allclose(B2, B, rtol=0, atol=1e-13 * np.max(np.abs(B)))


K12 = np.array([[a, b] for a in np.arange(0.02, 0.2, 0.03) for b in np.arange(0.02, 0.2, 0.03) if a <= b]).T
SLOW_PATHS = {'radial': dict(with_bk_binning=True, bk_binning=dict(binsize=0.03, boxsize=2000.)),
              'sh': dict(bk_basis='sh', bk_sh_multipole=[{'l': 0, 'm': 0}, {'l': 2, 'm': 0}, {'l': 2, 'm': 1}, {'l': 2, 'm': 2}]),
              'tripoSH': dict(with_bk_tripoSH=True, k12=K12, with_bk_binning=True, bk_tripoSH_multipole=[{'l1': 0, 'l2': 0, 'L': 0}, {'l1': 0, 'l2': 2, 'L': 2}]),
              'ap': dict(with_ap=True, with_bk_ap=True, H_fid=1.3, D_fid=0.4)}


@pytest.mark.slow
@pytest.mark.parametrize('name', list(SLOW_PATHS))
def test_bk_paths_treat_bstloop_as_bstoch2(linear_cosmology, monkeypatch, name):
    B2, B = _stacked_as_bstoch2(monkeypatch, linear_cosmology, **SLOW_PATHS[name])
    np.testing.assert_allclose(B2, B, rtol=0, atol=1e-13 * np.max(np.abs(B)))


### IR resummation: the k^0 legs of Bstoch2 take the one-loop tree factor with Bstloop on

@pytest.mark.slow
@pytest.mark.parametrize('method', ['iso', 'aniso'])
def test_k0_stochastic_legs_take_the_one_loop_tree_factor(linear_cosmology, method):
    """only the k^0 rows (Be1, Be5) change, by the resummation of their wiggles; merged (closed form) = unmerged (7 runs)"""
    kw = dict(with_resum=True, with_bk_resum=True, bk_resum_method=method)
    on = [np.asarray(make(linear_cosmology, bk_merge_templates=m, **kw)[0].bird.Bstoch2) for m in (True, False)]
    off = np.asarray(make(linear_cosmology, with_bk_stoch_loop=False, **kw)[0].bird.Bstoch2)
    np.testing.assert_allclose(on[0], on[1], rtol=0, atol=1e-13 * np.max(np.abs(on[1])))
    k0 = np.array([0, 1, 2, 3, 16, 17]); rest = np.setdiff1d(np.arange(32), k0)
    np.testing.assert_allclose(on[0][:, rest], off[:, rest], rtol=0, atol=1e-14 * np.max(np.abs(off)))
    d = np.max(np.abs(on[0][:, k0] - off[:, k0])) / np.max(np.abs(off[:, k0])); assert 1e-4 < d < 0.1 # (1 + K) e^{-K} - e^{-K} = K e^{-K} on the wiggles only


def test_real_space_resummation_methods_agree_with_the_stoch_loop(linear_cosmology):
    """real space (f = 0): Sigma_tot^2(mu) is its angular average, so 'aniso' must equal 'iso', including the (1 + K) e^{-K} factor of the k^0 Bstoch2 legs (was missing with 'aniso': 3e-3 of max Bstoch2)"""
    out = {}
    for method in ('aniso', 'iso'):
        c, _, _ = make(linear_cosmology, output='bBk', real_space=True, multipole=1, bk_multipole=[ALLM[0]], with_bk_resum=True, bk_resum_method=method)
        out[method] = np.asarray(c.bird.Bstoch2), np.asarray(c.get(bias(c), concatenated=True))
    for a, b in zip(out['aniso'], out['iso']): np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * np.abs(b).max())
