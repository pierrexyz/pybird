"""Inference and Run: the Taylor surrogate set-up, priors and bounds (flat, sums of parameters, fixed nuisances), the samplers (Minuit, emcee, Fisher, Nautilus),
the goodness of fit, the Percival factor and the run headers."""
import sys

import numpy as np
import pytest
import yaml

from pybird.inference import Inference
from pybird.run import Run
from pybird.symbolic import Symbolic


@pytest.mark.parametrize("with_bao", [False, True])
def test_taylor_restores_cosmology_dependent_bao_for_mixed_skies(with_bao):
    """A fresh Taylor likelihood must recover both isotropic and anisotropic BAO."""
    from types import SimpleNamespace

    class BirdStub:
        def concatenate(self):
            return self.values

        def unravel(self, values):
            self.values = values

    class CorrelatorStub:
        def __init__(self, index):
            self.index = index
            self.bird = BirdStub()

        def compute(self, cosmo_engine, cosmo_module):
            x = cosmo_engine.cosmo["x"]
            self.bird.values = np.array([x + self.index, 2 * x])

    inference = Inference.__new__(Inference)
    inference.l = dict(cosmo={"x": 1.}, free_cosmo_name=["x"],
                       maxp_pos={"x": 1.}, boltzmann="class")
    inference.M = SimpleNamespace(cosmo=inference.l["cosmo"])
    inference.update_boltzmann = lambda cosmo: None

    def alphas(cosmo_engine, cosmo_module, i_sky):
        x = cosmo_engine.cosmo["x"]
        return np.array([1 + 2 * x]) if i_sky == 0 else np.array([2 + x, 3 - 2 * x])

    inference.L = SimpleNamespace(
        nsky=2, c={"with_bao_rec": with_bao},
        d_sky=[{"bao_rec_fid": {"iso": True}}, {"bao_rec_fid": {"iso": False}}],
        correlator_sky=[CorrelatorStub(0), CorrelatorStub(1)],
        alpha_sky=[None, None], get_alpha_bao_rec=alphas,
    )
    inference._set_taylor(inference._get_bird_correlator, taylor_order=1, verbose=False)
    for x in (1., 1.02, .98):
        inference.T.compute(np.array([x]))
        # Deliberately discard previous BAO predictions, like a fresh sampler.
        inference.L.alpha_sky = [None, None]
        inference.T.set(inference.L)
        for i, correlator in enumerate(inference.L.correlator_sky):
            np.testing.assert_allclose(correlator.bird.values, [x + i, 2 * x], atol=1e-10)
        if with_bao:
            np.testing.assert_allclose(inference.L.alpha_sky[0], [1 + 2 * x], atol=1e-10)
            np.testing.assert_allclose(inference.L.alpha_sky[1], [2 + x, 3 - 2 * x], atol=1e-10)
        else:
            assert inference.L.alpha_sky == [None, None]


def test_taylor_starting_point_follows_the_log_posterior_order():
    """Without a prior minimisation, the Taylor centre (maxp_pos, the samplers' starting point) is in the order the log-posterior reads,
    [free cosmo | free_nuisance_name | ext], not that of the fiducial dicts (values were permuted: chi2 1534 against 67 at the fiducial)."""
    from types import SimpleNamespace
    class BirdStub:
        def concatenate(self): return self.values
        def unravel(self, values): self.values = values
    class CorrelatorStub:
        def __init__(self): self.bird = BirdStub()
        def compute(self, cosmo_engine, cosmo_module): self.bird.values = np.array([cosmo_engine.cosmo["x"], cosmo_engine.cosmo["y"]])
    inference = Inference.__new__(Inference)
    inference.l = dict(cosmo={"y": 0.5, "x": 1.}, free_cosmo_name=["x", "y"], nuisance={"b1": 2., "c2": 0.3, "b3": -1.}, free_nuisance_name=["c2", "b1"], boltzmann="class")
    inference.M = SimpleNamespace(cosmo=inference.l["cosmo"]); inference.update_boltzmann = lambda cosmo: None
    inference.L = SimpleNamespace(nsky=1, c={"with_bao_rec": False}, correlator_sky=[CorrelatorStub()], alpha_sky=[None])
    inference._set_taylor(inference._get_bird_correlator, taylor_order=1, verbose=False)
    name, pos = inference.get_param_name_and_pos(verbose=False)
    assert name == ["x", "y", "c2", "b1"]
    np.testing.assert_array_equal(np.asarray(pos), [1., 0.5, 0.3, 2.])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_inference_rejects_nonfinite_log_likelihood(value):
    inference = Inference.__new__(Inference)

    assert inference._safe(value) == -1e30


def test_inference_configures_symbolic_engine():
    inference = Inference.__new__(Inference)
    inference.L = type("LikelihoodStub", (), {"c": {"output": "bPk"}})()

    inference.set_config_and_boltzmann(
        ["h"], [], {"h": 0.675}, {}, boltzmann="Symbolic"
    )

    assert isinstance(inference.M, Symbolic)


def test_safe_preserves_finite_values():
    inference = Inference.__new__(Inference)

    assert inference._safe(-12.5) == -12.5


def test_covariance_parameter_count_is_per_sky(monkeypatch):
    def reject_python_list(_values):
        raise TypeError("array reduction received a Python list")

    monkeypatch.setattr("pybird.inference.sum", reject_python_list, raising=False)
    inference = Inference.__new__(Inference)
    inference.L = type("LikelihoodStub", (), {"nsky": 4, "Ng": 5})()
    inference.l = {
        "free_cosmo_name": ["omega_cdm", "h", "ln10A_s", "n_s"],
        "free_nuisance_name": [
            f"{name}_{sky}"
            for sky in range(1, 5)
            for name in ("b1", "b2", "b5")
        ],
    }

    assert inference.get_covariance_parameter_counts() == [12, 12, 12, 12]


def test_minuit_uses_configured_parameter_bounds(monkeypatch):
    captured = {}

    def minimize(_chi2, initial_pos, bounds, jac):
        assert jac is None
        captured["bounds"] = bounds
        return {"fun": 0.0, "x": initial_pos}

    monkeypatch.setattr("iminuit.minimize", minimize)
    monkeypatch.setattr("pybird.inference.is_jax", False)

    inference = Inference.__new__(Inference)
    inference.l = {}
    inference.need_cosmo_update = True
    inference.flat_prior = {}
    inference.init = lambda **_kwargs: (
        lambda _params: 0.0,
        np.array([0.12, 0.675, 3.044]),
        ["omega_cdm", "h", "ln10^{10}A_s"],
    )
    inference.set_minimizer(
        minimizer="minuit",
        parameter_bounds={
            "omega_cdm": (0.08, 0.20),
            "h": (0.50, 0.90),
            "ln10^{10}A_s": (2.0, 4.0),
        },
        verbose=False,
    )

    inference.get_maxp()

    assert captured["bounds"] == [(0.08, 0.20), (0.50, 0.90), (2.0, 4.0)]


def test_fisher_sampling_symmetrizes_numerical_hessian(monkeypatch):
    captured = {}

    def multivariate_normal(_mean, covariance, size):
        captured["covariance"] = covariance
        return np.zeros((size, 2))

    monkeypatch.setattr(np.random, "multivariate_normal", multivariate_normal)
    monkeypatch.setattr("pybird.inference.is_jax", False)

    inference = Inference.__new__(Inference)
    inference.l = {"boltzmann": "Symbolic"}
    inference.need_cosmo_update = True
    inference.init = lambda **_kwargs: (
        lambda _params: 0.0,
        np.array([0.0, 0.0]),
        ["x", "y"],
    )
    inference.get_fisher = lambda _position, taylor=False: np.array(
        [[2.0, 1.0 + 1e-8], [1.0 - 1e-8, 3.0]]
    )

    inference.set_sampler(
        sampler="fisher", options={}, return_extras=True, verbose=False
    )
    _, _, extras = inference.get_p(initial_pos=np.zeros(2), size=4)

    np.testing.assert_array_equal(extras["Fisher"], extras["Fisher"].T)
    np.testing.assert_array_equal(captured["covariance"], captured["covariance"].T)
    assert extras['setup_seconds'] is None
    assert extras['sampling_seconds'] is None
    assert extras['total_seconds'] is None


def test_emcee_accepts_per_parameter_initial_scales(monkeypatch):
    captured = {}

    class SamplerStub:
        def __init__(self, nwalkers, ndim, _logp, vectorize=False):
            self.nwalkers = nwalkers
            self.ndim = ndim

        def run_mcmc(self, pos, _num_samples, progress=False):
            captured["pos"] = pos

        def get_autocorr_time(self, **_kwargs):
            return np.ones(self.ndim)

        def get_chain(self, **_kwargs):
            return captured["pos"]

    monkeypatch.setitem(
        sys.modules,
        "emcee",
        type("EmceeStub", (), {"EnsembleSampler": SamplerStub}),
    )
    monkeypatch.setattr("pybird.inference.is_jax", False)
    monkeypatch.setattr(np.random, "randn", lambda *shape: np.ones(shape))

    inference = Inference.__new__(Inference)
    inference.need_cosmo_update = True
    inference.is_fisher = False
    inference.flat_prior = {}
    inference.init = lambda **_kwargs: (
        lambda _params: 0.0,
        np.array([10.0, 2.0]),
        ["fnl_lo", "Bb1"],
    )
    inference.set_sampler(sampler="emcee", options={}, verbose=False)
    inference.get_p(
        initial_pos=np.array([10.0, 2.0]),
        n_walkers=4,
        num_samples=1,
        discard=0,
        thin=1,
        initial_scale=np.array([20.0, 0.1]),
    )

    np.testing.assert_allclose(captured["pos"], [[30.0, 2.1]] * 4)


def test_emcee_rejects_mismatched_initial_scales(monkeypatch):
    monkeypatch.setattr("pybird.inference.is_jax", False)
    inference = Inference.__new__(Inference)
    inference.need_cosmo_update = True
    inference.is_fisher = False
    inference.init = lambda **_kwargs: (
        lambda _params: 0.0,
        np.array([10.0, 2.0]),
        ["fnl_lo", "Bb1"],
    )
    inference.set_sampler(sampler="emcee", options={}, verbose=False)

    with pytest.raises(ValueError, match="one entry per parameter"):
        inference.get_p(
            initial_scale=np.array([1.0, 2.0, 3.0]),
            n_walkers=4,
            num_samples=1,
        )


def test_initial_walkers_are_drawn_inside_the_flat_prior():
    # outside the flat prior the logp is a flat -1e30 plateau, on which emcee stretch moves always accept z > 1 and drift away
    inference = Inference.__new__(Inference)
    inference.flat_prior = {"vsmear2": [0.0, 2500.0]}
    rng = np.random.default_rng(0)
    pos = inference._draw_in_flat_prior(lambda m: rng.normal([3.0, 16.0], [0.1, 40.0], size=(m, 2)), 64, ["ln10^{10}A_s", "vsmear2"])

    assert pos.shape == (64, 2) and (pos[:, 1] >= 0).all() and np.unique(pos[:, 1]).size == 64
    with pytest.raises(ValueError, match="inside the flat prior"):
        inference._draw_in_flat_prior(lambda m: -np.ones((m, 2)), 4, ["ln10^{10}A_s", "vsmear2"])


def test_flat_prior_on_a_sum_of_parameters():
    """A flat_prior key 'p1+p2' bounds the sum (w0 + wa < 0): -inf in the log-posterior outside, initial walkers redrawn inside; keys on fixed parameters are ignored"""
    inference = Inference.__new__(Inference)
    inference.flat_prior = {"w0_fld": [-3.0, 0.5], "w0_fld+wa_fld": [-np.inf, 0.0], "m_ncdm": [0.0, 0.5], "m_ncdm+w0_fld": [0.0, 1.0]}
    inference.l = {"free_cosmo_name": ["w0_fld", "wa_fld"], "free_nuisance_name": []}
    inference._loglkl = lambda params, taylor=False, hessian_type=None: 0.0
    logp = lambda w0, wa: float(inference._logp(np.array([w0, wa])))
    assert logp(-0.5, -1.0) == 0.0 and logp(-0.5, 0.6) < -1e29 and logp(-3.5, -1.0) < -1e29
    rng = np.random.default_rng(1)
    pos = inference._draw_in_flat_prior(lambda m: rng.normal([-0.5, -0.2], [0.3, 0.8], size=(m, 2)), 64, ["w0_fld", "wa_fld"])
    assert pos.shape == (64, 2) and (pos.sum(1) < 0).all() and (pos[:, 0] >= -3.0).all()


def test_sampled_sum_of_parameters():
    """A free parameter 'w0_fld+wa_fld' samples the sum: the engine gets wa_fld = sum - w0_fld, and a flat prior on the derived wa_fld bounds sum - w0_fld"""
    inference = Inference.__new__(Inference)
    inference.L = type("LikelihoodStub", (), {"c": {"output": "bPk"}})()
    cosmo = {"Omega_m": 0.31, "h": 0.68, "w0_fld": -1., "w0_fld+wa_fld": -1.}
    inference.set_config_and_boltzmann(["w0_fld", "w0_fld+wa_fld"], [], cosmo, {}, boltzmann="Symbolic")
    inference.M = type("EngineStub", (), {"set": lambda self, c: setattr(self, "c", c)})() # records what the engine receives
    inference.update_boltzmann({**inference.l["cosmo"], "w0_fld": -0.6, "w0_fld+wa_fld": -1.5})
    assert inference.M.c["w0_fld"] == -0.6 and np.isclose(inference.M.c["wa_fld"], -0.9) and "w0_fld+wa_fld" not in inference.M.c
    with pytest.raises(ValueError, match="needs"):
        inference.set_config_and_boltzmann(["w0_fld+wa_fld"], [], {"h": 0.68, "w0_fld+wa_fld": -1.5}, {}, boltzmann="Symbolic")
    inference.flat_prior = {"wa_fld": [-3.0, 2.0], "w0_fld+wa_fld": [-np.inf, 0.0]}
    inference.l = {"free_cosmo_name": ["w0_fld", "w0_fld+wa_fld"], "free_nuisance_name": []}
    inference._loglkl = lambda params, taylor=False, hessian_type=None: 0.0
    logp = lambda w0, s: float(inference._logp(np.array([w0, s])))
    assert logp(-0.5, -1.0) == 0.0 and logp(-0.5, 0.2) < -1e29 and logp(0.4, -2.9) < -1e29 and logp(-1.5, 0.) == 0.0 and logp(-2.5, -0.2) < -1e29
    rng = np.random.default_rng(1)
    pos = inference._draw_in_flat_prior(lambda m: rng.normal([-0.5, -1.5], [0.5, 1.0], size=(m, 2)), 64, ["w0_fld", "w0_fld+wa_fld"])
    wa = pos[:, 1] - pos[:, 0]
    assert (pos[:, 1] <= 0).all() and (wa >= -3.0).all() and (wa <= 2.0).all()


def test_run_accepts_path_configs(tmp_path, monkeypatch):
    run_config = {
        "free_cosmo_name": [],
        "fiducial_cosmo": {"h": 0.675},
        "boltzmann": "Symbolic",
    }
    likelihood_config = {"data_file": "data.h5", "write": {"save": False}}
    run_path = tmp_path / "run.yaml"
    likelihood_path = tmp_path / "likelihood.yaml"
    run_path.write_text(yaml.safe_dump(run_config))
    likelihood_path.write_text(yaml.safe_dump(likelihood_config))

    captured = {}

    class InferenceStub:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr("pybird.inference.Inference", InferenceStub)
    runner = Run(run_path, likelihood_path, tmp_path, verbose=False)

    assert runner.path_to_output == str(tmp_path)
    assert runner.likelihood_config == likelihood_config
    assert captured["args"][:2] == ([], {"h": 0.675})


def test_run_config_surrogate_is_an_alias_of_taylor(tmp_path, monkeypatch):
    monkeypatch.setattr("pybird.inference.Inference", lambda *args, **kwargs: type("InferenceStub", (), {})())
    monkeypatch.setattr("pybird.config.set_jax_enabled", lambda enabled: None)  # surrogate implies jax_jit: keep this test session on numpy
    base = {"free_cosmo_name": [], "fiducial_cosmo": {"h": 0.675}, "boltzmann": "Symbolic"}
    likelihood_config = {"data_file": "data.h5", "write": {"save": False}}

    assert Run({**base, "surrogate": True}, likelihood_config, tmp_path, verbose=False).c["taylor"] is True
    assert Run({**base, "surrogate": False, "taylor": False}, likelihood_config, tmp_path, verbose=False).c["taylor"] is False
    with pytest.raises(ValueError, match="alias"):
        Run({**base, "surrogate": True, "taylor": False}, likelihood_config, tmp_path, verbose=False)


def test_run_header_keeps_provenance_and_parameter_sections():
    runner = Run.__new__(Run)
    runner.likelihood_config = {"data_file": "data.h5"}
    runner.c = {
        "jax_jit": True,
        "vectorize": True,
        "fiducial_cosmo": {"omega_b": 0.02235, "h": 0.675},
        "free_cosmo_name": ["h"],
    }
    runner.kwargs = {"boltzmann": "Symbolic"}

    header = runner.set_header(["h", "b1"], 1.25)

    assert "Samples from data.h5" in header
    assert "fixed cosmology: omega_b" in header
    assert "varying parameters: h, b1" in header


def _nuisance_stub(nsky=1):
    inference = Inference.__new__(Inference)
    sky = {f"S{i+1}": {} for i in range(nsky)}
    inference.L = type("LikelihoodStub", (), {"nsky": nsky, "b_name": ["Bb1", "Bb2", "Bc1"], "bg_name": ["Bc1"],
                                              "c": {"sky": sky, "with_fnl": False}})()
    return inference


def test_fixed_nuisance_values_reach_the_likelihood():
    from pybird.likelihood import Likelihood
    inference = _nuisance_stub()
    inference.set_fixed_nuisance(["Bb2"], {"Bb1": 2.0, "Bb2": 0.5}, user_fiducial=True)
    assert inference.L.fixed_nuisance == {"Bb1": 2.0}
    b_sky = Likelihood.get_nuisance(inference.L, np.array([0.7]), ["Bb2"])
    assert b_sky == [{"Bb1": 2.0, "Bb2": 0.7, "Bc1": 0.0}]
    inference.set_fixed_nuisance(["Bb2"], {"Bb1": 2.0, "Bb2": 0.5}, user_fiducial=False)  # default fiducials fix nothing
    assert inference.L.fixed_nuisance == {}


def test_nuisance_names_are_validated():
    inference = _nuisance_stub(nsky=2)
    with pytest.raises(ValueError, match="Unknown"):
        inference.set_fixed_nuisance(["Bb1"], {}, user_fiducial=True)  # bare name with two skies
    with pytest.raises(ValueError, match="marg_gauss"):
        inference.set_fixed_nuisance(["Bb1_1", "Bc1_2"], {}, user_fiducial=True)
    with pytest.warns(UserWarning, match="marg_gauss"):
        inference.set_fixed_nuisance(["Bb1_S1"], {"Bb1_S1": 1.0, "Bc1_2": 3.0, "Bb2_2": 0.4}, user_fiducial=True)
    assert inference.L.fixed_nuisance == {"Bb2_2": 0.4}


@pytest.mark.slow
@pytest.mark.jax
def test_jitted_h_measure_uses_the_cached_mode(run_check):
    run_check("measure_order", timeout=600)


def test_pte_effective_parameters_on_a_linear_gaussian_model():
    """Linear model, truth drawn from the priors: at the MAP, E[chi2_d] = N - N_eff with N_eff = Tr[(F_d + F_p)^-1 F_d], and the PTE is uniform"""
    from scipy.stats import kstest
    from pybird.likelihood import Likelihood, get_whitening
    rng = np.random.default_rng(1)
    N, sig_b2, sig_g = 120, 0.5, np.array([0.3, 1.0])  # data; priors: h, Bb1 flat, Bb2 gauss, Bc1, Bc2 marg_gauss
    X = rng.normal(size=(N, N)); C = X @ X.T / N + np.eye(N); p = get_whitening(np.linalg.inv(C))
    A, G = rng.normal(size=(N, 3)) * np.array([1., 1., 0.2]), rng.normal(size=(2, N)) * np.array([[0.3], [0.05]])  # Bb2, Bc1, Bc2 prior-dominated in part
    L = Likelihood.__new__(Likelihood)
    eft_prior = {"Bb1": {"type": "flat"}, "Bb2": {"type": "gauss", "mean": [0.], "range": [sig_b2]}, "Bc1": {"type": "marg_gauss", "mean": [0.], "range": [sig_g[0]]}, "Bc2": {"type": "marg_gauss", "mean": [0.], "range": [sig_g[1]]}}
    L.__dict__.update(nsky=1, marg_lkl=True, p_all=p, p_sky=[p], b_name=list(eft_prior), bg_name=["Bc1", "Bc2"], Ng=2, bg_prior_mean=np.zeros((2, 1)), bg_prior_sigma=sig_g[:, None],
                      P_bg_prior=np.diag(1. / sig_g), z_bg_prior=np.zeros(2), c={"sky": {"S1": {}}, "eft_prior": eft_prior, "drop_logdet": False, "get_maxlkl": True, "with_pt": False})
    I = Inference.__new__(Inference); I.L = L
    I.l = {"free_cosmo_name": ["h"], "free_nuisance_name": ["Bb1", "Bb2"], "|": 1, "boltzmann": "Symbolic", "cosmo": {}}
    I._get_model = lambda x, marg_lkl=True, taylor=False: (A @ x, ([N], [G]))
    ### Analytic N_eff, and the MAP of every parameter
    J = p @ np.column_stack([A, G.T]); Fd, Fp = J.T @ J, np.diag([0., 0., sig_b2**-2, *sig_g**-2]); F = Fd + Fp
    n_eff = np.trace(np.linalg.solve(F, Fd)); assert 2. < n_eff < 4.5  # the priors matter
    chi2, pte = [], []
    for _ in range(400):
        theta = np.concatenate([rng.normal(size=2), rng.normal(size=3) * np.array([sig_b2, *sig_g])])
        L.y_all = A @ theta[:3] + G.T @ theta[3:] + np.linalg.cholesky(C) @ rng.normal(size=N)
        x = np.linalg.solve(F, J.T @ (p @ L.y_all))[:3]
        res = I.get_pte(x, verbose=False); chi2.append(res["chi2_d"]); pte.append(res["pte_neff"])
    assert res["n_data"] == N and res["n_params"] == 5 and res["n_flat"] == 2
    assert abs(res["n_eff"] - n_eff) < 1e-6 and abs(res["n_eff_per_parameter"]["h"] - 1.) < 1e-6
    assert abs(np.mean(chi2) - (N - n_eff)) < 4. * np.sqrt(2. * (N - n_eff) / len(chi2))
    assert kstest(pte, "uniform").pvalue > 1e-3


def test_minuit_jax_requires_jax(monkeypatch):
    monkeypatch.setattr("pybird.inference.is_jax", False)
    with pytest.raises(ValueError, match="requires JAX mode"):
        Inference.__new__(Inference).set_minimizer("minuit_jax", verbose=False)


def test_minuit_jax_gradient_and_bounds(monkeypatch):
    jax = pytest.importorskip("jax")
    import iminuit
    import pybird.inference as module

    monkeypatch.setattr(module, "is_jax", True)
    monkeypatch.setattr(module, "jax", jax, raising=False)
    monkeypatch.setattr(module, "grad", jax.grad, raising=False)
    monkeypatch.setattr(module, "clear_caches", lambda: None, raising=False)
    inference = Inference.__new__(Inference)
    inference.l = {}
    inference.need_cosmo_update = False
    inference.flat_prior = {}
    inference.init = lambda **kwargs: (
        lambda x: -0.5 * ((x[0] - 3)**2 + 2 * (x[1] + 1)**2),
        np.array([1., 0.]), ["a", "b"],
    )
    minimize = iminuit.minimize

    def checked_minimize(fun, x0, bounds, jac):
        np.testing.assert_allclose(jac(x0), [-4., 4.])
        result = minimize(fun, x0, bounds=bounds, jac=jac)
        assert result.success and result.njev > 0
        return result

    monkeypatch.setattr(iminuit, "minimize", checked_minimize)
    inference.set_minimizer("minuit_jax", parameter_bounds={"a": (0., 2.)}, verbose=False)
    chi2, x, names = inference.get_maxp()
    assert names == ["a", "b"]
    np.testing.assert_allclose(x, [2., -1.], atol=0.01)
    assert chi2 == pytest.approx(1., abs=1e-4)


@pytest.mark.slow
def test_nautilus_fisher_proposal_is_not_counted_as_a_prior():
    """With a Fisher matrix, Nautilus samples from N(x0, (3 sigma)^2): it must be divided out of the likelihood, since get_logp already holds the priors
    (else the posterior N(0, 1) is pulled to x0 = 3: mean 0.3, std 0.95)."""
    pytest.importorskip("nautilus")
    import random
    random.seed(1); np.random.seed(1)
    I = Inference.__new__(Inference); I.flat_prior, I.need_cosmo_update, I.l = {}, True, {}
    I.is_fisher, I.C_fisher = True, np.eye(2)
    x0 = np.full(2, 3.)
    I.init = lambda **kw: (lambda x: -0.5 * float(np.sum(np.asarray(x)**2)), x0, ['a', 'b'])
    I.set_sampler('nautilus', verbose=False)
    s, _ = I.get_p(initial_pos=x0, verbose=False)
    np.testing.assert_allclose(np.mean(s, axis=0), 0., atol=0.12)
    np.testing.assert_allclose(np.std(s, axis=0), 1., atol=0.08)


@pytest.mark.slow
@pytest.mark.jax
def test_sample_fake_reuses_the_surrogate(run_check):
    """set_fake(sample_fake=True) after a Taylor build (jax_checks/fake_surrogate.py)"""
    run_check("fake_surrogate", timeout=300)


def test_percival_counts_sky_named_parameters():
    """Percival counts per sky: nuisances named bn_<sky> belong to their sky (b1_N, b2_N, b1_S: [2, 1] + shared), as bn_<i+1>; unsuffixed ones are shared"""
    from types import SimpleNamespace
    I = Inference.__new__(Inference)
    I.L = SimpleNamespace(nsky=2, c={'sky': {'N': {}, 'S': {}}}, Ng=3)
    I.l = dict(free_cosmo_name=['h'], free_nuisance_name=['b1_N', 'b2_N', 'b1_S'])
    assert I.get_covariance_parameter_counts() == [1 + 2 + 3, 1 + 1 + 3]
    I.l['free_nuisance_name'] = ['b1_1', 'b2_1', 'b1_2', 'fnl']
    assert I.get_covariance_parameter_counts() == [2 + 2 + 3, 2 + 1 + 3]


def test_svd_mode_cosmology_box():
    """get_svd_mode draws the cosmology within +/-30% of the fiducial (the box spanned [0.7, 2.0] x fiducial, and was empty for negative fiducials such as w0)"""
    from pybird.inference import svd_cosmo_box
    fid = np.array([0.12, -1.]); x = svd_cosmo_box(fid, 0.3, np.array([[0., 0.], [1., 1.], [.5, .5]]))
    np.testing.assert_allclose(x, [[0.084, -1.3], [0.156, -0.7], [0.12, -1.]])


def test_one_samplers_options_dict_applies_to_every_sampler():
    """Run.run with samplers_options as one dict: every sampler runs with it (it was wrapped in a one-element list and zip dropped the others)"""
    from pybird.run import sampler_list
    assert sampler_list(['emcee', 'nuts'], {'num_samples': 10}) == (['emcee', 'nuts'], [{'num_samples': 10}] * 2)
    assert sampler_list('nuts') == (['nuts'], [{}])
    with pytest.raises(ValueError, match='2 samplers'): sampler_list(['emcee', 'nuts'], [{}])
