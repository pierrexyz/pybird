"""Power-spectrum binning (pybird/_binning.py): Gauss-Legendre quadrature, box-mode operators, data/config precedence."""
import warnings
import numpy as np
import pytest
from scipy.special import eval_legendre
from pybird._binning import _bk_gram, bk_mode_window, binning_spec, box_modes, config_binning, data_binning, pk_window, quadrature_matrix, resolve_binning

X = np.arange(0.015, 0.1, 0.01)


def brute_modes(boxsize, edges):
    """All modes 2 pi n / L (L per axis) of the bins lo <= |q| < hi: (q, mu, bin)."""
    kf, (lo, hi) = 2 * np.pi / np.broadcast_to(boxsize, 3), edges; n = int(hi.max() / kf.min()) + 1; i = np.arange(-n, n + 1)
    v = np.stack(np.meshgrid(i, i, i, indexing='ij'), -1).reshape(-1, 3) * kf; q = np.linalg.norm(v, axis=-1); e = 1e-8 * kf.min()
    b = np.searchsorted(hi - e, q, side='right'); ok = (b < len(lo)) & (q > 0) & (q >= lo[np.minimum(b, len(lo) - 1)] - e)
    return q[ok], v[ok, 2] / q[ok], b[ok]


def test_spec():
    s = binning_spec({'binsize': .01}, X)
    assert s['scheme'] == 'smooth' and s['method'] == 'quadrature' and np.allclose(s['edges'], [X - .005, X + .005])
    assert binning_spec(s, X)['edges'].tolist() == s['edges'].tolist() # idempotent
    e = np.append(X - .005, X[-1] + .005)
    assert np.allclose(binning_spec({'edges': e, 'boxsize': 1000.}, X)['edges'], s['edges']) and binning_spec({'edges': e, 'boxsize': 1000.})['scheme'] == 'modes'
    assert binning_spec({'binsize': .01, 'boxsize': [1e3] * 3}, X)['boxsize'] == 1e3 and binning_spec({'binsize': .01, 'boxsize': (1e3, 1e3, 9e2)}, X)['boxsize'] == (1e3, 1e3, 9e2)
    for bad in ({'binsize': .01, 'boxsize': (1e3, 9e2, 9e2)}, {'binsize': .01, 'scheme': 'radial'}, {'binsize': .01, 'boxsize': 1e3, 'method': 'quadrature', 'scheme': 'modes'}, {'binsize': .01, 'foo': 1}, {'edges': e[:-1]}):
        with pytest.raises(ValueError): binning_spec(bad, X)


def test_precedence():
    data, config = {'binsize': .01, 'boxsize': 1000.}, {'binsize': .02, 'method': 'window', 'dp': .002}
    with pytest.warns(UserWarning, match='data'): r = resolve_binning(data, config)
    assert r == {'binsize': .01, 'boxsize': 1000., 'method': 'window', 'dp': .002}
    with warnings.catch_warnings(): warnings.simplefilter('error'); assert resolve_binning(data, {'method': 'window'})['binsize'] == .01
    assert resolve_binning(None, config) is config
    assert data_binning({'binsize': .01}) == {'binsize': .01} and data_binning({'binning': data, 'binsize': .02}) == data and data_binning({}) is None
    assert config_binning({'binsize': .01, 'binning': {'dp': .002}}) == {'binsize': .01, 'dp': .002} and config_binning({}) is None


def test_quadrature_exact():
    """Gauss-Legendre split at the knots integrates the cubic spline of the internal grid exactly"""
    k = np.concatenate([np.arange(.001, .03, .0025), np.arange(.03, .2, .005)])
    s = binning_spec({'binsize': .01}, X); q, W = quadrature_matrix(s['edges'], k)
    from scipy.interpolate import make_interp_spline
    f = make_interp_spline(k, np.sin(40 * k) * k**-1.5) # reference: 40 Gauss-Legendre nodes per spline piece
    t, w = np.polynomial.legendre.leggauss(40)
    exact = [sum(0.5 * (c - a) * w @ (f(0.5 * (c - a) * t + 0.5 * (c + a)) * (0.5 * (c - a) * t + 0.5 * (c + a))**2) for a, c in zip(br[:-1], br[1:])) / ((hi**3 - lo**3) / 3)
             for lo, hi in s['edges'].T for br in [np.unique(np.r_[lo, hi, k[(k > lo) & (k < hi)]])]]
    assert np.allclose(W @ f(q), exact, rtol=1e-12, atol=0)


@pytest.mark.parametrize('scheme, box', [('radial', 700.), ('modes', 700.), ('modes', (705., 705., 712.))])
def test_box_window(scheme, box):
    """Box-mode operators (cubic, or anisotropic: fiducial coordinates) against the brute-force mode average of P(k, mu) = sum_l P_l(k) L_l(mu), P_l cubic in k (exact
    on the arr_p spline)"""
    s = binning_spec({'binsize': .01, 'boxsize': box, 'scheme': scheme, 'dp': .004}, X)
    arr_p, M = pk_window(s, (0, 2, 4))
    Pl = lambda k: np.array([1 + 3 * k - 20 * k**2 + 50 * k**3, 2 - k + 10 * k**3, .5 + k**2])
    q, mu, b = brute_modes(box, s['edges'])
    Pmu = np.einsum('lq,lq->q', Pl(q), np.array([eval_legendre(l, mu) for l in (0, 2, 4)])) if scheme == 'modes' else None
    for i, l in enumerate((0, 2, 4)):
        brute = (np.bincount(b, (2 * l + 1) * eval_legendre(l, mu) * Pmu) if scheme == 'modes' else np.bincount(b, Pl(q)[i])) / np.bincount(b)
        assert np.allclose(np.einsum('lkp,lp->k', M[i], Pl(arr_p)), brute, rtol=1e-10, atol=1e-12)
    assert (np.allclose(M[0, 1], 0., atol=1e-12) and np.allclose(M[1, 0], 0., atol=1e-12)) == (np.ndim(box) == 0) # <L2> = 0 on every shell of a cubic box only
    assert (np.abs(M[0, 2]).max() > 1e-3) == (scheme == 'modes') # 'modes': P4 leaks into P0 (<L4> != 0 on the shells)
    assert np.allclose(box_modes(box, X[-1] + .005, with_mu=False)[2].sum(), len(brute_modes(box, np.array([[1e-9], [X[-1] + .005]]))[0]))


def test_correlator():
    """'modes' binning computes the hexadecapole; the 'window' method of 'smooth' agrees with the quadrature"""
    from pybird.correlator import Correlator
    kk = np.logspace(-4, 0, 200); pk = 2e4 * (kk / .02) / (1 + (kk / .02)**2.5)
    bias = dict(b1=2., b2=.5, b3=0., b4=.2, cct=.2, cr1=-.5, cr2=.3, ce0=0., ce1=0., ce2=0.)
    P = {}
    for name, b in [('quadrature', {'binsize': .01}), ('window', {'binsize': .01, 'method': 'window'}), ('modes', {'binsize': .01, 'boxsize': 1000.})]:
        c = Correlator(); c.set(dict(output='bPk', multipole=2, z=.5, xdata=X, with_binning=True, binning=b, eft_basis='eftoflss', km=.7, kr=.25, nd=3e-4, with_resum=False))
        c.compute({'kk': kk, 'pk_lin': pk, 'f': .7}); P[name] = np.asarray(c.get(bias))
        assert c.c['multipole_model'] == (3 if name == 'modes' else 2) and P[name].shape == (2, len(X))
    assert np.allclose(P['window'], P['quadrature'], rtol=2e-4)
    assert not np.allclose(P['modes'][1], P['quadrature'][1], rtol=1e-2)


### bispectrum

def test_bk_spec():
    from pybird._binning import bk_binning_spec
    K = np.array([[.02, .02, .04], [.02, .04, .04], [.04, .04, .06]])
    s = bk_binning_spec({'binsize': .02, 'boxsize': 500., 'scheme': 'modes'}, K)
    assert s['scheme'] == 'radial' and np.allclose(s['hi'] - s['lo'], .02) and bk_binning_spec(None, K)['scheme'] == 'smooth'
    assert np.allclose(bk_binning_spec({'edges': np.arange(.01, .08, .02)}, K)['lo'], K - .01)
    for bad in ({'binsize': .02, 'scheme': 'radial'}, {'binsize': .02, 'dp': .01}, {'edges': [.03, .05]}):
        with pytest.raises(ValueError): bk_binning_spec(bad, K)


def test_bk_radial_geometry():
    """'radial' triangle bins against the brute-force double sum over the mode norms of legs 1, 2 (closure angle integrated), with f = k3^2 k1 k2^2 (linear in mu)"""
    from pybird.bk_projection import precompute_geometry_k123
    K = np.array([[.02, .02, .02, .04], [.02, .04, .04, .04], [.02, .04, .06, .06]]); dk, L = .02, 500.
    f = lambda k1, k2, mu: (k1**2 + k2**2 + 2 * k1 * k2 * mu) * k1 * k2**2
    q, _, c = box_modes(L, K.max() + dk, with_mu=False); eps = 1e-8 * 2 * np.pi / L
    for n, rtol in ((40, 1e-12), (3, 1e-5)):
        pre = precompute_geometry_k123(K, dk, nk=n, boxsize=L)
        avg = np.add.reduceat(f(pre['k1'], pre['k2'], pre['mu']) * pre['M'] * pre['W'], pre['offsets'][:-1]) / pre['binvol']
        for t in range(K.shape[1]):
            leg = [(q >= K[i, t] - dk / 2 - eps) & (q < K[i, t] + dk / 2 - eps) for i in range(2)]
            Q1, Q2 = np.meshgrid(q[leg[0]], q[leg[1]], indexing='ij'); C12 = np.outer(c[leg[0]], c[leg[1]])
            lo3, hi3 = np.maximum(np.abs(Q1 - Q2), K[2, t] - dk / 2), np.minimum(Q1 + Q2, K[2, t] + dk / 2)
            mlo, mhi = [np.clip((x**2 - Q1**2 - Q2**2) / (2 * Q1 * Q2), -1, 1) for x in (lo3, hi3)]; ok = hi3 > lo3
            F = lambda m: (Q1**2 + Q2**2) * Q1 * Q2**2 * m + Q1**2 * Q2**3 * m**2 # primitive in mu
            assert np.isclose(avg[t], np.sum((C12 * (F(mhi) - F(mlo)))[ok]) / np.sum((C12 * (mhi - mlo))[ok]), rtol=rtol, atol=0)


def test_bk_correlator_radial():
    """bk_binning reaches the projection: 'modes' falls back to 'radial', which differs from continuous shells; tripoSH takes a binsize only"""
    from pybird.correlator import Correlator
    K = np.array([[.02, .02, .04], [.02, .04, .04], [.04, .04, .06]])
    base = dict(output='bBk', z=.5, k123=K, with_bk_tree_level=True, with_bk_resum=False, with_bk_binning=True, bk_kmin=.001, bk_kmax=.1)
    c = Correlator(); c.set({**base, 'bk_binning': {'binsize': .02, 'boxsize': 500., 'scheme': 'modes'}})
    assert c.c['bk_binning_spec']['scheme'] == 'radial' and c.bk_projection.binning_spec['boxsize'] == 500.
    with pytest.raises(ValueError): Correlator().set({**base, 'with_bk_tripoSH': True, 'k12': K[:2], 'bk_binning': {'binsize': .02, 'boxsize': 500.}})


def test_resample_window():
    """A fine survey mask resampled on dp = 0.005: exact on splines of the coarse arr_p, close on a smooth model; coarse masks are kept; the Correlator applies it"""
    from pybird._binning import resample_window
    rng = np.random.default_rng(1); p = np.arange(.001, .3, .002); M = rng.normal(size=(3, 3, 5, len(p)))
    q, R = resample_window(p, M)
    assert np.isclose(q[1] - q[0], .005, rtol=.05) and q[0] == p[0] and q[-1] == p[-1] and R.shape == (3, 3, 5, len(q))
    from scipy.interpolate import make_interp_spline
    s = make_interp_spline(q, np.sin(30 * q)) # a spline of the coarse arr_p: exact
    assert np.allclose(R @ s(q), M @ s(p), rtol=1e-12, atol=1e-12)
    assert len(resample_window(q, R)[0]) == len(q) and len(resample_window(p, M, dp=0)[0]) == len(p)
    from pybird.correlator import Correlator
    W = np.zeros((3, 3, len(X), len(p))); W[[0, 1, 2], [0, 1, 2]] = 1. / len(p)
    c = Correlator(); c.set(dict(output='bPk', multipole=3, z=.5, xdata=X, with_survey_mask=True, survey_mask_arr_p=p, survey_mask_mat_kp=W, eft_basis='eftoflss'))
    assert len(c.projection.arr_p) == len(q) and np.allclose(c.projection.mat_kp.sum(-1), W.sum(-1))


def brute_bk_mode(boxsize, k_edges, B):
    """B_0, B_2 of the box estimator by direct enumeration of the grid triangles of each bin; B(q1, q2, q3) a function of the (N, 3) legs."""
    kf = 2 * np.pi / np.broadcast_to(np.asarray(boxsize, dtype=float), 3); n = int(k_edges.max() / kf.min()) + 1; i = np.arange(-n, n + 1)
    v = np.stack(np.meshgrid(i, i, i, indexing='ij'), -1).reshape(-1, 3) * kf; q = np.linalg.norm(v, axis=-1); e = 1e-8 * kf.min()
    out = np.zeros((2, len(k_edges))); cnt = np.zeros(len(k_edges))
    for ib, ((a1, b1), (a2, b2), (a3, b3)) in enumerate(k_edges):
        v1, v2 = v[(q >= a1 - e) & (q < b1 - e)], v[(q >= a2 - e) & (q < b2 - e)]
        V1, V2 = np.repeat(v1, len(v2), 0), np.tile(v2, (len(v1), 1)); V3 = -V1 - V2; q3 = np.linalg.norm(V3, axis=-1); ok = (q3 >= a3 - e) & (q3 < b3 - e)
        b = B(V1[ok], V2[ok], V3[ok]); mu3 = V3[ok, 2] / q3[ok]
        cnt[ib] = ok.sum(); out[:, ib] = b.mean(), 5 * (b * eval_legendre(2, mu3)).mean()
    return out, cnt


@pytest.mark.parametrize('box', [200., (200., 200., 180.)])
def test_bk_mode_window(box):
    """Counts, mean sides and the operator against brute force, for a model of exactly the assumed form B = c0 + sum_j a_j L2(mu_j) (lam = 0, no collinear triangle)."""
    kf = 2 * np.pi / 200.; sh = kf * np.array([[1., 3.], [3., 5.], [5., 7.]])
    k_edges = np.array([sh[[0, 1, 1]], sh[[1, 1, 1]], sh[[1, 1, 2]], sh[[1, 2, 2]], sh[[2, 2, 2]]])
    c0, a = 1.3, np.array([0.4, -0.7, 0.9])
    L2 = lambda v: eval_legendre(2, v[:, 2] / np.linalg.norm(v, axis=-1))
    ref, cnt = brute_bk_mode(box, k_edges, lambda v1, v2, v3: c0 + a[0] * L2(v1) + a[1] * L2(v2) + a[2] * L2(v3))
    w = bk_mode_window(k_edges, box, dsub=kf / 2, lam=0.)
    assert np.allclose(w['ntriangles'], cnt, rtol=0, atol=1e-6)
    Q = np.einsum('nij,j->in', _bk_gram(w['arr_p']), a)                              # Q = G a at the cell triangles
    out = np.einsum('oikp,ip->ok', w['mat_kp'], np.vstack([np.full(w['arr_p'].shape[1], c0), Q]))
    assert np.allclose(out, ref, rtol=0, atol=1e-10)
    S = brute_bk_mode(box, k_edges, lambda v1, v2, v3: np.linalg.norm(v1, axis=-1))[0][0]
    assert np.allclose(w['k_eff'][0], S, rtol=1e-12)


def test_binsize_refuses_points_outside_their_bins():
    """'binsize' places contiguous bins back from the last centre: data with gaps would put a point outside its own bin ([0.01, 0.03, 0.04]: first bin [0.015, 0.025])"""
    from pybird._binning import binning_spec
    np.testing.assert_allclose(binning_spec({'binsize': 0.01}, [0.01, 0.02, 0.03])['edges'][0], [0.005, 0.015, 0.025])
    with pytest.raises(ValueError, match='outside their bins'): binning_spec({'binsize': 0.01}, [0.01, 0.03, 0.04])
    binning_spec({'edges': [0.005, 0.015, 0.025, 0.045]}, [0.01, 0.02, 0.035])


def test_triposh_binning_refuses_a_zero_inferred_width():
    """TripoSH binning infers dk from the last two k1 centres: repeated centres gave zero bin volumes and NaN"""
    from pybird.bk_projection import bk_Projection
    P = bk_Projection.__new__(bk_Projection)
    with pytest.raises(ValueError, match='not positive'): P.set_binning_k12(np.array([[0.05, 0.06, 0.06], [0.05, 0.06, 0.07]]))
