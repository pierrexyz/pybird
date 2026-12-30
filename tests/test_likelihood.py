"""Likelihood: data loading, the chi2 with and without analytic marginalisation against direct linear algebra, nuisance names per sky, lognormal priors, BAO fiducials."""
import numpy as np
import pytest

from pybird.likelihood import Likelihood, get_whitening
from pybird.module import c_light


def test_likelihood_loads_helper_written_dataset(likelihood_dataset):
    config, x, multipoles, _ = likelihood_dataset
    likelihood = Likelihood(config, verbose=False)

    assert likelihood.nsky == 1
    assert likelihood.y_sky[0].shape == (multipoles.size,)
    assert likelihood.p_sky[0].shape == (multipoles.size, multipoles.size)
    np.testing.assert_allclose(likelihood.d_sky[0]["x"], x)
    assert likelihood.d_sky[0]["nsims"] == 2048


def test_non_marginalized_chi2_matches_quadratic_form(likelihood_dataset):
    config, _, _, _ = likelihood_dataset
    likelihood = Likelihood(config, verbose=False)
    residual = np.linspace(-1.0, 1.0, likelihood.y_all.size)

    actual = likelihood.get_chi2_non_marg(residual, likelihood.p_all)
    expected = residual @ likelihood.d_sky[0]['p'] @ residual

    assert actual == pytest.approx(expected)


def test_marginalized_chi2_matches_direct_linear_algebra():
    likelihood = Likelihood.__new__(Likelihood)
    prior_precision, prior_mean = np.diag([4.0, 9.0]), np.array([0.3, -0.2])
    likelihood.P_bg_prior, likelihood.z_bg_prior = np.sqrt(prior_precision), -np.sqrt(prior_precision) @ prior_mean
    likelihood.c = {"drop_logdet": False, "get_maxlkl": False}
    theory = np.array([1.0, -2.0, 0.5])
    templates = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, -1.0]])
    precision = np.array([[2.0, 0.5, 0.0], [0.5, 3.0, 0.2], [0.0, 0.2, 4.0]])

    chi2, best_fit = likelihood.get_chi2_marg(
        [theory], [templates], [get_whitening(precision)]
    )
    fisher = templates @ precision @ templates.T + prior_precision
    linear = templates @ precision @ theory - prior_precision @ prior_mean
    expected_best_fit = -np.linalg.solve(fisher, linear)
    expected_chi2 = theory @ precision @ theory + prior_mean @ prior_precision @ prior_mean - linear @ np.linalg.solve(
        fisher, linear
    ) + np.linalg.slogdet(fisher)[1]

    np.testing.assert_allclose(best_fit, expected_best_fit)
    assert chi2 == pytest.approx(expected_chi2)


def test_nuisance_parameters_are_assigned_by_sky_name():
    likelihood = Likelihood.__new__(Likelihood)
    likelihood.c = {
        "sky": {"BGS": {}, "LRG1": {}},
        "with_fnl": False,
    }
    likelihood.nsky = 2
    likelihood.b_name = ["b1", "c2"]

    result = likelihood.get_nuisance(
        np.array([1.5, 0.2, 2.0, -0.1]),
        ["b1_BGS", "c2_BGS", "b1_LRG1", "c2_LRG1"],
    )

    assert result == [{"b1": 1.5, "c2": 0.2}, {"b1": 2.0, "c2": -0.1}]


@pytest.mark.parametrize("collapse", [True, False])
def test_fnl_nuisance_parameters_are_assigned_by_name(collapse):
    """fNL parameters may come anywhere in the free list: the EFT parameters were dropped by position (b1 = 0 with ['b1', 'c2', 'fnl_eq'])."""
    likelihood = Likelihood.__new__(Likelihood)
    likelihood.c = {"sky": {"S": {}}, "with_fnl": True, "fnl_shape": ["eq"], "with_bfnl_from_collapse": collapse}
    likelihood.nsky, likelihood.b_name = 1, ["b1", "c2"]
    names, values = ["b1", "c2", "fnl_eq"], [2.0, 0.4, 25.]
    if not collapse: names, values = names + ["db2fnl_eq", "db1fnl_eq"], values + [1.2, 0.9]
    result = likelihood.get_nuisance(np.array(values), names)
    expected = {"b1": 2.0, "c2": 0.4, "fnl_eq": 25.}
    if not collapse: expected.update(db1fnl_eq=0.9, db2fnl_eq=1.2)
    assert result == [expected]


def test_lognormal_prior_includes_full_jacobian():
    likelihood = Likelihood.__new__(Likelihood)
    likelihood.bng_name = []
    likelihood.bnlog_name = ["b"]
    likelihood.bnlog_prior_mean = np.array([[0.0]])
    likelihood.bnlog_prior_sigma = np.array([[1.0]])
    likelihood.prior_inv_corr_matrix = np.eye(1)
    likelihood.nsky = 1
    likelihood.marg_lkl = False
    likelihood.c = {"get_maxlkl": False}

    assert likelihood.get_prior([{"b": np.e}]) == pytest.approx(-1.5)


def test_legacy_bao_fiducials_preserve_distance_convention():
    z, hubble, distance, rd = 0.57, 93.0, 1350.0, 147.0

    class FiducialEngine:
        def Hubble(self, _z):
            return hubble / (c_light * 1e-3)

        def angular_distance(self, _z):
            return distance

        def rs_drag(self):
            return rd

    likelihood = Likelihood.__new__(Likelihood)
    likelihood.d_sky = [
        {"z": z, "bao_rec_fid": {"H": hubble, "D": distance, "rd": rd}}
    ]

    np.testing.assert_allclose(
        likelihood.get_alpha_bao_rec(FiducialEngine()), [1.0, 1.0]
    )


def test_isotropic_bao_returns_one_dilation_parameter():
    likelihood = Likelihood.__new__(Likelihood)
    likelihood.d_sky = [
        {
            "z": 0.8,
            "bao_rec_fid": {
                "iso": True,
                "DH_over_rd_fid": 20.0,
                "DM_over_rd_fid": 15.0,
            },
        }
    ]

    alpha = likelihood.get_alpha_bao_rec(
        {"DH": 2000.0, "DM": 1500.0, "rd": 100.0}, cosmo_module=None
    )

    np.testing.assert_allclose(alpha, [1.0])
