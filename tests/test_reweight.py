"""Importance reweighting (pybird.reweight): weights and diagnostics on a Gaussian toy, and the exact posterior rebuilt in the workers
equal to the in-process one (uniform weights when the chain's log p is already exact)."""
from pathlib import Path
import numpy as np, pytest, yaml
from pybird import reweight as rw

def test_diagnostics_gaussian_shift():
    """x ~ N(0, 1) reweighted to N(mu, s^2): weighted mean mu, std ratio s, ESS/N = 1 / E_0[w^2] (normalised), within the Monte Carlo noise"""
    rng = np.random.default_rng(1); N, mu, s = 200000, 0.1, 1.05; x = rng.standard_normal((N, 1))
    lp0, lp1 = -.5 * x[:, 0]**2, -.5 * ((x[:, 0] - mu) / s)**2 - np.log(s)
    r = rw.diagnostics(x, lp0, lp1, names=['a'])
    ew2 = np.exp(mu**2 / (2 * s**2 - 1)) * s**2 / np.sqrt(2 * s**2 - 1) # E_0[(p1/p0)^2]
    assert abs(r['mean_w'][0] - mu) < 5 / np.sqrt(r['ess']) and abs(r['std_ratio'][0] - s) < 0.01
    assert abs(r['shift_sigma'][0] - mu) < 0.01 and abs(r['ess_over_n'] - 1 / ew2) < 0.005 and r['n_failed'] == 0
    lp1[:10] = -np.inf; r = rw.diagnostics(x, lp0, lp1); assert r['n_failed'] == 10 and np.all(r['weights'][:10] == 0)

def test_thin_and_exact_config():
    x, idx = rw.thin(np.arange(60.).reshape(10, 3, 2), 7, seed=3)
    assert x.shape == (7, 2) and np.array_equal(x[:, 0], 2 * idx) and len(set(idx)) == 7
    c = np.arange(60.).reshape(10, 3, 2); x, idx = rw.thin(c, 0, step=4) # every 4th draw of each of the 3 chains
    assert np.array_equal(x, c[::4].reshape(-1, 2)) and np.array_equal(x[:, 0], 2 * idx)
    rc = rw.exact_run_config({'taylor': True, 'jax_jit': True, 'chebyshev': 'all', 'reweight': {'n': 5}, 'boltzmann': 'bonici', 'cosmo_prior': True})
    assert rc == {'boltzmann': 'class', 'cosmo_prior': True}
    with pytest.raises(NotImplementedError): rw.exact_run_config({'measure': True})

@pytest.mark.slow
def test_reweight_identity_in_workers():
    """Chain log p from the exact posterior in this process: the workers' rebuilt posterior (priors included) gives log w = 0 and ESS/N = 1"""
    from pybird.run import Run
    root = Path(__file__).resolve().parents[1]
    lc = yaml.safe_load(open(root / 'data/desi_dr1/likelihood_config_v1/LRG2.yaml')); lc['data_path'] = str(root / 'data/desi_dr1') + '/'
    lc.setdefault('write', {}).update({'save': False, 'plot': False, 'show': False})
    rc = {'free_cosmo_name': ['omega_cdm', 'h'], 'fiducial_cosmo': {'omega_b': 0.0224, 'omega_cdm': 0.12, 'h': 0.676, 'ln10^{10}A_s': 3.04, 'n_s': 0.965, 'm_ncdm': 0.06},
          'boltzmann': 'Symbolic', 'cosmo_prior': True, 'cosmo_prior_config': {'name': ['omega_cdm'], 'mean': [0.118], 'inv_mat': [[1e5]]}}
    R = Run(dict(rc), dict(lc), '/tmp', verbose=False); name, x0 = R.I.get_param_name_and_pos(verbose=False)
    lp = R.I.init(cosmo_prior=True, verbose=False)[0] # init: the covariance (Hartlap, Percival) correction, which the workers apply too
    X = np.asarray(x0, dtype=float) + np.random.default_rng(0).normal(0, 1e-2, (4, len(x0))) * np.maximum(np.abs(np.asarray(x0, dtype=float)), 0.1)
    r = rw.reweight(rc, lc, X, np.array([float(lp(x)) for x in X]), names=name, boltzmann='Symbolic', n=4, n_workers=2, chunk=2, verbose=False)
    assert np.allclose(r["logw"], 0, atol=1e-8) and np.isclose(r['ess_over_n'], 1) and np.allclose(r['shift_sigma'], 0, atol=1e-8)

@pytest.mark.slow
@pytest.mark.jax
def test_reweight_same_engine_in_process():
    """Run.reweight with boltzmann 'same' (JAX engine, jitted and vmapped in batches, last batch padded), each chain thinned: a chain whose log p is the
    exact one gets log w = 0; the chain log p comes from the NUTS-like extras (draws, chains)"""
    from pybird.config import set_jax_enabled; set_jax_enabled(True)
    try:
        from pybird.run import Run
        import jax; jax.config.update('jax_enable_x64', True)
        root = Path(__file__).resolve().parents[1]
        lc = yaml.safe_load(open(root / 'data/desi_dr1/likelihood_config_v1/LRG2.yaml')); lc['data_path'] = str(root / 'data/desi_dr1') + '/'
        lc.setdefault('write', {}).update({'save': False, 'plot': False, 'show': False})
        rc = {'free_cosmo_name': ['omega_cdm', 'h'], 'fiducial_cosmo': {'omega_b': 0.0224, 'omega_cdm': 0.12, 'h': 0.676, 'ln10^{10}A_s': 3.04, 'n_s': 0.965, 'm_ncdm': 0.06},
              'boltzmann': 'Symbolic', 'jax_jit': True, 'cosmo_prior': True, 'cosmo_prior_config': {'name': ['omega_cdm'], 'mean': [0.118], 'inv_mat': [[1e5]]},
              'reweight': {'boltzmann': 'same', 'thin': 2, 'batch': 3}}
        R = Run(dict(rc), dict(lc), '/tmp', verbose=False); name, x0 = R.I.get_param_name_and_pos(verbose=False)
        lp = R.I.init(cosmo_prior=True, verbose=False)[0]; x0 = np.asarray(x0, dtype=float)
        chain = x0 + np.random.default_rng(0).normal(0, 1e-2, (5, 2, len(x0))) * np.maximum(np.abs(x0), 0.1) # (draws, chains, n)
        logp = np.array([[float(lp(x)) for x in c] for c in chain])
        r = R.reweight('nuts', chain.reshape(-1, len(x0)), name, extras={'chain': chain, 'logp': logp}, verbose=False)
        assert r['n'] == 6 and np.array_equal(r['samples'], chain[::2].reshape(-1, len(x0))) and r['boltzmann'] == 'Symbolic'
        assert np.allclose(r['logw'], 0, atol=1e-6) and np.isclose(r['ess_over_n'], 1)
    finally: set_jax_enabled(False) # later tests in this process run on NumPy

def test_saved_chunks_need_the_same_target(tmp_path):
    """Resumed reweighting reuses a saved chunk only for the same points and the same target (configs, settings): a changed prior, or a chunk saved
    without a fingerprint, is evaluated again"""
    x = np.arange(8.).reshape(4, 2); rc, lc = {'boltzmann': 'class', 'flat_prior': {'h': [0.6, 0.8]}}, {'sky': {'a': {}}}
    fp = rw.fingerprint(rc, lc); np.savez(tmp_path / 'reweight_00000.npz', x=x[:2], logp=np.array([-1., -2.]), fingerprint=fp)
    np.savez(tmp_path / 'reweight_00001.npz', x=x[2:], logp=np.array([-3., -4.])) # legacy chunk, no fingerprint
    lp, jobs = rw.saved_chunks(x, 2, str(tmp_path), fp)
    assert np.array_equal(lp[:2], [-1., -2.]) and np.all(np.isnan(lp[2:])) and [j[0] for j in jobs] == [2]
    lp, jobs = rw.saved_chunks(x, 2, str(tmp_path), rw.fingerprint({**rc, 'flat_prior': {'h': [0.7, 0.8]}}, lc))
    assert np.all(np.isnan(lp)) and [j[0] for j in jobs] == [0, 2]
    assert rw.fingerprint(rc, lc, {'tol_background_integration': 1e-3}) != fp

def test_failed_sentinel_gets_zero_weight():
    """The -1e30 log posterior of a failed model (Inference._safe) is a failure: zero weight, counted in n_failed; all failed raises (no perfect ESS)"""
    x = np.arange(4.)[:, None]; lc = np.zeros(4)
    r = rw.diagnostics(x, lc, np.array([0., -1e30, 0., 0.]))
    assert r['n_failed'] == 1 and r['weights'][1] == 0 and np.isclose(r['ess'], 3)
    with pytest.raises(ValueError, match='no usable weight'): rw.diagnostics(x, lc, np.full(4, -1e30))
    with pytest.raises(ValueError, match='no usable weight'): rw.diagnostics(x, lc, np.full(4, -np.inf))
