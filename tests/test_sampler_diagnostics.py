"""Sampler diagnostics: effective sample sizes, timing, and the MCLMC and NUTS samplers (BlackJAX)."""
import numpy as np
import pytest

from pybird._sampler_diagnostics import chain_ess, efficiency
from pybird.inference import Inference


def test_ess_distinguishes_independent_and_correlated_draws():
    rng = np.random.default_rng(17)
    independent = rng.normal(size=(10000, 2))
    correlated = independent.copy()
    for i in range(1, len(correlated)):
        correlated[i] += 0.9 * correlated[i - 1]
    iid, ar = chain_ess(independent), chain_ess(correlated)
    assert iid['ess_min'] > 6000
    assert 200 < ar['ess_min'] < 1200
    assert ar['ess_reliable']


def test_undefined_and_short_chain_ess():
    assert chain_ess(np.ones((100, 2)))['ess_min'] is None
    assert chain_ess(np.full((100, 2), np.nan))['ess_min'] is None
    result = chain_ess(np.random.default_rng(1).normal(size=(10, 4, 2)))
    assert result['ess_reliable'] is False
    assert efficiency(None, 1) is None
    assert efficiency(10, None) is None
    assert efficiency(10, 2) == 5


@pytest.mark.parametrize('sampler', ['emcee', 'zeus'])
def test_ensemble_production_timing_and_unthinned_ess(monkeypatch, sampler):
    pytest.importorskip(sampler)
    monkeypatch.setattr('pybird.inference.is_jax', False)
    inference = Inference.__new__(Inference)
    inference.need_cosmo_update, inference.is_fisher, inference.flat_prior = True, True, {}
    inference.C_fisher = np.eye(2)
    np.random.seed(17)
    inference.init = lambda **kwargs: (lambda x: -0.5 * np.dot(x, x), np.zeros(2), ['a', 'b'])
    inference.set_sampler(sampler=sampler, return_extras=True, verbose=False)
    samples, names, extras = inference.get_p(
        num_samples=80, discard=20, thin=3, n_walkers=8, verbose=False)
    assert samples.shape == (160, 2)
    raw = extras[f'{sampler}_sampler'].get_chain(discard=20, thin=1)
    np.testing.assert_allclose(extras['ess'], chain_ess(raw)['ess'])
    assert extras['total_seconds'] >= extras['setup_seconds'] + extras['sampling_seconds']
    assert extras['sampling_seconds'] > 0
    assert extras['ess_per_sec'] == extras['ess_min'] / extras['total_seconds']


def test_run_walltime_includes_configuration(monkeypatch):
    from pybird.run import Run
    clock = [0.0]
    monkeypatch.setattr('pybird.run.tic', lambda: clock[0])

    class Engine:
        def set_sampler(self, **kwargs):
            clock[0] += 2

        def get_p(self, **kwargs):
            clock[0] += 3
            return np.zeros((10, 1)), ['a'], {'ess_min': 8.0}

    run = Run.__new__(Run)
    run.I = Engine()
    run.c = dict.fromkeys(['cosmo_prior', 'ext_probe', 'ext_loglkl', 'measure',
                          'taylor_measure', 'debiasing', 'hessian_type', 'jax_jit',
                          'vectorize', 'emulate', 'taylor', 'taylor_order',
                          'taylor_ad_mode', 'chebyshev', 'chebyshev_nodes', 'chebyshev_nsigma', 'chebyshev_bounds', 'chebyshev_coarse_nodes'], False)
    result = run.run(samplers='emcee', return_extras=True, verbose=False)['emcee']
    assert result['elapse time (sec.)'] == 5
    assert result['ess_min'] == 8
    assert result['ess_per_sec'] == 8 / 5


@pytest.mark.slow
@pytest.mark.jax
@pytest.mark.parametrize('use_fisher,precondition', [(True, True), (False, True), (False, False)])
def test_mclmc_adaptation_and_metric(monkeypatch, use_fisher, precondition):
    pytest.importorskip('jax')
    blackjax = pytest.importorskip('blackjax', minversion='1.3')
    import jax.numpy as jnp

    inference = Inference.__new__(Inference)
    inference.need_cosmo_update, inference.is_fisher = True, True
    scale = jnp.array([0.02, 0.2, 1.0])
    inference.C_fisher = np.diag(np.asarray(scale)**2)
    inference.init = lambda **kwargs: (
        lambda x: -0.5 * jnp.sum((x / scale)**2), jnp.zeros(3), ['a', 'b', 'c'])
    original_adapt = blackjax.mclmc_find_L_and_step_size
    original_sampler = blackjax.mclmc
    captured = {}

    # Preserve the signature used by the wrapper's BlackJAX compatibility branch.
    from functools import wraps

    @wraps(original_adapt)
    def adapt(**kwargs):
        captured['initial_params'] = kwargs['params']
        result = original_adapt(**kwargs)
        captured['adapted_params'] = result[1]
        return result

    def sampler(*args, **kwargs):
        np.testing.assert_array_equal(kwargs['inverse_mass_matrix'],
                                      captured['adapted_params'].inverse_mass_matrix)
        return original_sampler(*args, **kwargs)

    monkeypatch.setattr(blackjax, 'mclmc_find_L_and_step_size', adapt)
    monkeypatch.setattr(blackjax, 'mclmc', sampler)
    inference.set_sampler(sampler='mclmc', return_extras=True, verbose=False)
    samples, names, extras = inference.get_p(
        num_samples=15000, num_adaptation=3001, seed=731,
        use_fisher=use_fisher, diagonal_preconditioning=precondition, verbose=False)
    assert samples.shape == (15000, 3)
    assert names == ['a', 'b', 'c']
    assert extras['adaptation_steps'] == 3001
    assert extras['L'] > 0 and extras['step_size'] > 0
    assert extras['sampling_seconds'] > 0
    assert np.all(np.isfinite(samples))
    if use_fisher:
        np.testing.assert_allclose(captured['initial_params'].inverse_mass_matrix,
                                   np.diag(inference.C_fisher))
    else:
        assert captured['initial_params'] is None
    if precondition:
        np.testing.assert_allclose(np.std(samples, axis=0), scale, rtol=0.15)
        np.testing.assert_allclose(np.mean(samples, axis=0) / scale, 0, atol=0.15)


@pytest.mark.jax
def test_mclmc_invalid_options(monkeypatch):
    pytest.importorskip('blackjax')
    import jax.numpy as jnp

    inference = Inference.__new__(Inference)
    inference.need_cosmo_update, inference.is_fisher = True, True
    inference.C_fisher = np.diag([-1., 1.])
    inference.init = lambda **kwargs: (lambda x: -0.5 * jnp.sum(x*x), jnp.zeros(2), ['a', 'b'])
    inference.set_sampler(sampler='mclmc', return_extras=True, verbose=False)
    for options, message in [({'num_adaptation': 9}, 'num_adaptation'),
                             ({'num_chains': 2}, 'num_chains'),
                             ({'desired_energy_var': 0}, 'desired_energy_var'),
                             ({}, 'C_fisher')]:
        with pytest.raises(ValueError, match=message):
            inference.get_p(**options)
    with pytest.warns(FutureWarning, match='target_acceptance_rate'):
        with pytest.raises(ValueError, match='C_fisher'):
            inference.get_p(target_acceptance_rate=0.65)


@pytest.mark.jax
def test_nuts_vectorised_fisher_whitened():
    """Correlated Gaussian with scales 1e-3 to 1: means, standard deviations and correlation recovered in the parameter space, short trees thanks to the Fisher whitening"""
    pytest.importorskip('blackjax')
    import jax.numpy as jnp
    scale, rho = np.array([1e-3, 0.1, 1.]), 0.9
    corr = np.array([[1, rho, 0], [rho, 1, 0], [0, 0, 1]]); C = corr * np.outer(scale, scale); mu = np.array([0.02, 1., -3.])
    P = jnp.asarray(np.linalg.inv(C)); muj = jnp.asarray(mu)
    inference = Inference.__new__(Inference)
    inference.need_cosmo_update, inference.is_fisher, inference.flat_prior = True, False, {}
    inference.init = lambda **kwargs: (lambda x: -0.5 * (x - muj) @ P @ (x - muj), mu + 0.5 * scale, ['a', 'b', 'c'])
    inference._fisher_with_prior = lambda x, taylor=False: np.linalg.inv(C)
    inference.set_sampler(sampler='nuts', return_extras=True, verbose=False)
    samples, names, extras = inference.get_p(num_samples=600, num_warmup=300, num_chains=4, seed=3, verbose=False)
    assert samples.shape == (2400, 3) and extras['chain'].shape == (600, 4, 3) and names == ['a', 'b', 'c']
    np.testing.assert_allclose((samples.mean(0) - mu) / scale, 0, atol=0.15)
    np.testing.assert_allclose(samples.std(0) / scale, 1, rtol=0.1)
    assert abs(np.corrcoef(samples[:, 0], samples[:, 1])[0, 1] - rho) < 0.03
    assert extras['leapfrog_mean'] < 8 and extras['divergences'] == 0 and extras['ess_min'] > 500
    np.testing.assert_allclose(inference.C_fisher, C)
