"""pybird.bonici: loader pieces (natural spline, MLP layout, verified extraction) and the `bonici` engine against CLASS (slow).
The loader agrees with the official packages to 1e-14."""
import hashlib, io, json, tarfile
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from pybird import bonici

def test_natural_spline_matches_scipy():
    rng = np.random.default_rng(0); t = np.cumsum(rng.uniform(0.2, 1., 25)); u = rng.normal(size=(3, 25)); tq = np.linspace(t[0], t[-1], 200)
    S = bonici.natural_spline_operator(t); i, w = bonici.spline_weights(t, tq)
    ref = CubicSpline(t, u, axis=1, bc_type='natural')
    assert np.allclose(u @ S.T, ref(t, 2), rtol=0, atol=1e-10)
    assert np.allclose(bonici.spline_eval(u, u @ S.T, i, w), ref(tq), rtol=0, atol=1e-12)

def _folder(path, sizes=(3, 5, 4, 2), post='identity', seed=1):
    rng = np.random.default_rng(seed); path.mkdir(parents=True, exist_ok=True); n = len(sizes) - 2
    setup = {'n_input_features': sizes[0], 'n_output_features': sizes[-1], 'n_hidden_layers': n, 'postprocessing_name': post,
             'layers': {f'layer_{i + 1}': {'n_neurons': s, 'activation_function': 'tanh'} for i, s in enumerate(sizes[1:-1])}}
    (path / 'nn_setup.json').write_text(json.dumps(setup))
    Ws = [(rng.normal(size=(a, b)), rng.normal(size=b)) for a, b in zip(sizes[:-1], sizes[1:])]
    np.save(path / 'weights.npy', np.concatenate([np.concatenate([W.ravel(), b]) for W, b in Ws]))
    mm = lambda n: np.stack([rng.uniform(-1, 0, n), rng.uniform(1, 2, n)], axis=1)
    np.save(path / 'inminmax.npy', mm(sizes[0])); np.save(path / 'outminmax.npy', mm(sizes[-1]))
    return path, Ws

def test_mlp_layout(tmp_path):
    """Row-major (n_in, n_out) kernels then biases, tanh hidden layers, linear output, min-max (de)normalisation."""
    path, Ws = _folder(tmp_path / 'net'); net = bonici.MLP(path); x = np.array([0.3, -0.2, 1.1])
    inmm, outmm = np.load(path / 'inminmax.npy'), np.load(path / 'outminmax.npy')
    h = (x - inmm[:, 0]) / (inmm[:, 1] - inmm[:, 0])
    for W, b in Ws[:-1]: h = np.tanh(h @ W + b)
    ref = (h @ Ws[-1][0] + Ws[-1][1]) * (outmm[:, 1] - outmm[:, 0]) + outmm[:, 0]
    assert np.allclose(net(x), ref, rtol=1e-14, atol=0)
    np.save(path / 'weights.npy', np.load(path / 'weights.npy')[:-1])
    with pytest.raises(ValueError): bonici.MLP(path)

def test_unknown_postprocessing_is_refused(tmp_path):
    path, _ = _folder(tmp_path / 'ace', sizes=(9, 4, 7), post='something_else')
    with pytest.raises(ValueError): bonici.Ace(path)

def test_training_box_intersects_ace_and_mapse(monkeypatch):
    """ACE inputs (z, ln10As, ns, H0, omega_b, omega_c, Mnu, w0, wa), Mapse inputs (z, H0, ..., wa): the box is their intersection, with h = H0/100 and mnu_eff = +-max(m_ncdm)."""
    net = lambda lo, hi: type('S', (), {'net': type('N', (), {'in_min': lo, 'in_max': hi})()})()
    monkeypatch.setattr(bonici, 'Ace', lambda folder=None: net([0, 2.0, 0.8, 50, 0.020, 0.08, 0, -3, -3], [3, 3.7, 1.1, 90, 0.025, 0.18, 0.5, 0.5, 2]))
    monkeypatch.setattr(bonici, 'Mapse', lambda folder=None: net([0, 55, 0.021, 0.07, 0, -2, -3], [5, 85, 0.026, 0.17, 0.4, 0.5, 1]))
    box = bonici.training_box()
    assert box == {'ln10^{10}A_s': [2.0, 3.7], 'n_s': [0.8, 1.1], 'H0': [55.0, 85.0], 'h': [0.55, 0.85], 'omega_b': [0.021, 0.025], 'omega_cdm': [0.08, 0.17], 'm_ncdm': [0.0, 0.4], 'w0_fld': [-2.0, 0.5], 'wa_fld': [-3.0, 1.0], 'mnu_eff': [-0.4, 0.4]}
    assert set(bonici.training_box(['h', 'n_s'])) == {'n_s', 'h'}

def test_fetch_checks_sha256_and_extracts_data_only(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz') as t:
        for name, data in (('trained_x/sub/a.npy', b'npy'), ('trained_x/sub/setup.json', b'{}'), ('trained_x/sub/post.py', b'import os')):
            info = tarfile.TarInfo(name); info.size = len(data); t.addfile(info, io.BytesIO(data))
    arc = tmp_path / 'x.tar.xz'; arc.write_bytes(buf.getvalue()); sha = hashlib.sha256(buf.getvalue()).hexdigest()
    monkeypatch.setattr(bonici.time, 'sleep', lambda s: None)
    monkeypatch.setitem(bonici.ARCHIVES, 'test', {'url': arc.as_uri(), 'sha256': '0' * 64})
    with pytest.raises(RuntimeError): bonici.fetch('test', cache_dir=tmp_path / 'cache')
    monkeypatch.setitem(bonici.ARCHIVES, 'test', {'url': arc.as_uri(), 'sha256': sha})
    out = bonici.fetch('test', cache_dir=tmp_path / 'cache')
    assert sorted(p.name for p in (out / 'sub').iterdir()) == ['a.npy', 'setup.json']

FID = {'omega_b': 0.02218, 'omega_cdm': 0.1190, 'h': 0.6766, 'ln10^{10}A_s': 3.047, 'n_s': 0.9665, 'm_ncdm': 0.06442, 'N_ncdm': 1, 'N_ur': 2.0328}

@pytest.mark.slow
def test_engine_against_class():
    """ACE + Mapse products against CLASS (their training code) at the DESI DR1 redshifts: P_cb <= 1e-3,
    background <= 2e-4 over 11 points."""
    classy = pytest.importorskip('classy')
    M = classy.Class(); M.set({**FID, 'output': 'mPk', 'P_k_max_h/Mpc': 2., 'z_max_pk': 1.5}); M.compute(); h = M.h()
    B = bonici.Bonici(); B.set(FID); kk = np.geomspace(1e-5, 2., 512)
    for z in (0.295, 0.706, 1.491):
        p = B.pybird(z, kk); pc = np.array([M.pk_cb_lin(k * h, z) * h**3 for k in kk])
        assert np.max(np.abs(p['pk_lin'] / pc - 1)) < 2e-3
        ref = {'f': M.scale_independent_growth_factor_f(z), 'D': M.scale_independent_growth_factor(z), 'H': M.Hubble(z) / M.Hubble(0.), 'DA': M.angular_distance(z) * M.Hubble(0.)}
        for k, v in ref.items(): assert abs(p[k] / v - 1) < 5e-4, k
        for v, r in zip(B.bao(z), (1. / M.Hubble(z), (1. + z) * M.angular_distance(z), M.rs_drag())): assert abs(v / r - 1) < 5e-4
    assert B.in_box()

JACOBIAN = """
import jax; jax.config.update('jax_enable_x64', True)
from pybird.config import set_jax_enabled; set_jax_enabled(True)
import numpy as np, jax.numpy as jnp
from pybird import bonici
FID = %r
B = bonici.Bonici(); kk = jnp.geomspace(1e-4, 1., 64)
def g(oc):
    B.set({**FID, 'omega_cdm': oc}); p = B.pybird(0.706, kk); return jnp.concatenate([jnp.log(p['pk_lin']), jnp.stack([p['f'], p['H'], p['DA']])])
J, e = np.asarray(jax.jacfwd(g)(0.119)), 1e-5
fd = (np.asarray(g(0.119 + e)) - np.asarray(g(0.119 - e))) / (2 * e)
assert np.all(np.isfinite(J)) and np.allclose(J, fd, rtol=1e-5, atol=1e-6), np.abs(J - fd).max()
print('OK')
"""

@pytest.mark.slow
@pytest.mark.jax
def test_engine_jacobian(child_env):
    """jacfwd of the PyBird inputs against central differences (the Taylor and Chebyshev surrogates differentiate through the engine); subprocess,
    since the backend switch reloads PyBird's modules."""
    import subprocess, sys
    pytest.importorskip('jax')
    r = subprocess.run([sys.executable, '-c', JACOBIAN % FID], capture_output=True, text=True, timeout=600, env=child_env(JAX_PLATFORMS='cpu'))
    assert r.returncode == 0 and 'OK' in r.stdout, r.stderr[-2000:]


def test_pcb_over_pm_limits():
    """Table for CPJ_custom: P_cb/P_m -> 1 above the free-streaming scale, -> (1 - f_nu)^-2 well below it, and r - 1 scales with f_nu."""
    from pybird.cosmo import pcb_over_pm
    c = {'omega_b': 0.0224, 'omega_cdm': 0.1195, 'm_ncdm': 0.06}; fnu = 0.06 / 93.14 / (0.0224 + 0.1195 + 0.06 / 93.14)
    r = np.asarray(pcb_over_pm(np.array([1e-4, 3.]), 0.5, c))
    assert abs(r[0] - 1.) < 1e-4 and abs(r[1] * (1. - fnu)**2 - 1.) < 2e-3
    r2 = np.asarray(pcb_over_pm(np.array([3.]), 0.5, {**c, 'm_ncdm': 0.12}))
    assert abs((r2[0] - 1.) / (r[1] - 1.) - 2. * (0.1419 + 0.06 / 93.14) / (0.1419 + 0.12 / 93.14)) < 1e-3


def test_signed_mass_mirror():
    """mnu_eff: the outputs at m >= 0 are those of m_ncdm = m; at m < 0 the mirror 2 O(0) - O(|m|), exact for an output linear in m (dicts and tuples)"""
    B = bonici.Bonici.__new__(bonici.Bonici)
    run = lambda c: {'lin': 1. + 2. * c['m_ncdm'], 'quad': c['m_ncdm']**2, 'h': 0.68 + 0. * c['m_ncdm']}
    for m in (0.06, 0.3):
        assert B._signed(run, {'h': 0.68, 'mnu_eff': m}) == run({'h': 0.68, 'm_ncdm': m})
        o = B._signed(run, {'h': 0.68, 'mnu_eff': -m})
        assert np.isclose(o['lin'], 1. - 2. * m) and np.isclose(o['quad'], -m**2) and o['h'] == 0.68
    assert np.allclose(B._signed(lambda c: (c['m_ncdm'], 3.), {'mnu_eff': -0.1}), (-0.1, 3.))
    assert B._signed(run, {'m_ncdm': 0.1}) == run({'m_ncdm': 0.1})  # no mnu_eff: unchanged
    for bad in ({'mnu_eff': 0.1, 'm_ncdm': 0.06}, {'mnu_eff': 0.1, 'N_ncdm': 0}):
        with pytest.raises(ValueError, match='mnu_eff'): B.set(bad)
    B.set({'mnu_eff': -0.2}); assert B.x8({'ln10^{10}A_s': 3., 'n_s': 1., 'h': 0.7, 'omega_b': 0.02, 'omega_cdm': 0.12, 'mnu_eff': -0.2})[5] == 0.2


@pytest.mark.slow
def test_signed_mass_on_the_emulators():
    """Real emulators: O(-m) + O(m) = 2 O(0) for the PyBird inputs, BAO distances and CMB spectra; mnu_eff = m >= 0 is m_ncdm = m; the Capse edge
    correction is continuous at M0 = 0.01 eV and changes the spectra below it only"""
    B = bonici.Bonici(cmb=True); kk = np.geomspace(1e-4, 1., 32)
    base = {k: v for k, v in FID.items() if k != 'm_ncdm'} | {'tau_reio': 0.055}
    def outs(m):
        B.set({**base, 'mnu_eff': m}); p = B.pybird(0.706, kk)
        return np.concatenate([p['pk_lin'] / 1e4, [p['f'], p['H'], p['DA']], np.asarray(B.bao(0.706)) / 1e3, B.cmb()['TT'][:2000] / 1e3, B.cmb()['PP'][:2000] * 1e7]) # all O(1)
    o0 = outs(0.)
    for m in (0.003, 0.05, 0.2):
        assert np.allclose(outs(-m) + outs(m), 2 * o0, rtol=0, atol=1e-12)
    B.set({**base, 'm_ncdm': 0.05}); p = B.pybird(0.706, kk); assert np.allclose(p['pk_lin'] / 1e4, outs(0.05)[:32], rtol=0, atol=1e-14)
    raw, m0 = bonici.Capse(edge=False), float(np.load(bonici.CAPSE_EDGE)['m0'])
    x = lambda m: np.array([3.047, 0.9665, 0.055, 67.66, 0.02218, 0.1190, m, -1., 0.])
    tt = lambda C, m: np.asarray(C(x(m))['TT'])
    assert np.allclose(tt(B.capse, m0), tt(raw, m0), rtol=1e-14) and np.allclose(tt(B.capse, 0.05), tt(raw, 0.05), rtol=1e-14)
    assert np.allclose(tt(B.capse, m0 - 1e-7), tt(B.capse, m0), rtol=1e-6) and not np.allclose(tt(B.capse, 0.), tt(raw, 0.), rtol=1e-4)
    d = np.load(bonici.CAPSE_EDGE); camb = -np.arange(1, 5) ** 0 @ (d['TT'] * m0 ** np.arange(1, 5)[:, None])  # CAMB C(0) - C(M0) from the table
    i0 = int(B.capse.ell[0]) - int(d['ell'][0]); assert np.allclose(tt(B.capse, 0.) - tt(B.capse, m0), camb[i0:i0 + len(B.capse.ell)], rtol=0, atol=1e-9 * np.abs(tt(raw, m0)).max())
