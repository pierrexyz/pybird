"""Exact time dependence (exact_time.py): the forward ODE against tight Green's-function references, EdS and matter-domination limits, massive neutrinos,
modified gravity, clustering quintessence, and the pipeline that prepares and consumes the coefficients."""
import numpy as np
import pytest

from pybird.bird import Bird
from pybird.common import Common
from pybird.correlator import Correlator
from pybird.cosmo import Cosmo
from pybird.exact_time import EXACT_TIME_KEYS, ExactTime, compute_exact_time, exact_time, mg_couplings
from pybird.greenfunction import GreenFunction

# Green's-function integrals at epsrel 1e-10, linear modes from a = 1e-10
REFERENCES = [
    ({"Omega0_m": 0.31, "z": 0.5}, False, {"Y1": 0.000772457522, "G1t": 0.432547585132, "V12t": 0.142363413732}),
    ({"Omega0_m": 0.31, "z": 0.5, "w0_fld": -0.75, "wa_fld": -0.8}, False, {"Y1": 0.000638854142, "G1t": 0.43233824191, "V12t": 0.14230413609}),
    ({"Omega0_m": 0.31, "z": 0.5, "Omega0_k": 0.05}, False, {"Y1": 0.001323587573, "G1t": 0.434060469041, "V12t": 0.142398215843}),
    ({"Omega0_m": 0.31, "z": 0.5, "w0_fld": -0.8, "wa_fld": -0.3}, True, {"G1": 0.990253094355, "Y1": 0.000928592945, "G1t": 0.429180092884, "V12t": 0.139495510886}),
]


@pytest.mark.parametrize("cosmology, quintessence, expected", REFERENCES)
def test_forward_ode_matches_tight_green_function_reference(cosmology, quintessence, expected):
    out = compute_exact_time(cosmology, quintessence=quintessence)
    for key, value in expected.items(): assert out[key] == pytest.approx(value, abs=3e-7)


# Modified gravity (arXiv:1712.02782, 2211.12523): Green's-function integrals with the MG sources, epsrel 1e-9, from a = e^-16
MG_REFERENCES = [
    ((0.31, 0.5, -1., 0.), {"model": "eftofde", "alpha_B0": -0.3}, {"Y1": 7.1154278e-05, "G1t": 0.428544083492, "V12t": 0.143558204907, "f": 0.777098765608}),
    ((0.31, 1.0, -0.85, -0.45), {"model": "eftofde", "alpha_B0": -0.1}, {"Y1": -0.000914436566, "G1t": 0.426281171593, "V12t": 0.141354610269, "f": 0.874949623474}),
    ((0.31, 0.5, -1., 0.), {"model": "eftofde", "alpha_B0": -0.2, "alpha_T0": 0.05, "alpha_V10": 0.3, "alpha_V20": -0.2},
     {"Y1": 0.005448034562, "G1t": 0.45624907784, "V12t": 0.130192250745, "f": 0.772325861225}),
    ((0.31, 0.5, -1., 0.), {"model": "ndgp", "sqrt_Omega_rc": 0.5}, {"Y1": -0.001682641692, "G1t": 0.427726314338, "V12t": 0.14271057046, "f": 0.799715571575}),
]


@pytest.mark.parametrize("background, mg, expected", MG_REFERENCES)
def test_modified_gravity_ode_matches_green_function_reference(background, mg, expected):
    out = exact_time(*background, mg=mg)
    for key, value in expected.items(): assert float(out[key]) == pytest.approx(value, abs=3e-7), key
    assert float(out["G1"]) == pytest.approx(1., abs=1e-13) # mass-momentum conservation: B (1, 1) = f (1, 1) for any mu


@pytest.mark.parametrize("background, mg", [((0.31, 0.5, -0.9, 0.2), {"model": "eftofde"}), ((0.31, 0.5, -0.9, 0.2), {"model": "eftofde", "alpha_V10": 0.4}),
                                            ((0.31, 0.5, -1., 0.), {"model": "ndgp", "sqrt_Omega_rc": 0.})])
def test_modified_gravity_reduces_to_gr(background, mg):
    # alpha_B = alpha_T = 0 gives xi = 0, so mu = 1 and mu_2 = mu_22 = 0 whatever alpha_V1 (which needs mu_chi); nDGP at Omega_rc = 0
    a, b = exact_time(*background, mg=mg), exact_time(*background)
    for key in EXACT_TIME_KEYS + ("f",): assert float(a[key]) == pytest.approx(float(b[key]), abs=1e-15), key


@pytest.mark.parametrize("mg", [{"model": "eftofde", "alpha_B0": -0.3}, {"model": "ndgp", "sqrt_Omega_rc": 0.7}])
def test_modified_gravity_couplings_satisfy_braiding_identity(mg):
    # alpha_B only (and nDGP): mu - 1 = alpha_B^2/nu, mu_2 = -alpha_B^4/nu^3, mu_22 = 2 alpha_B^6/nu^5, so mu_22 = 2 mu_2^2/(mu - 1)
    for a in (0.3, 0.6, 1.):
        dmu, mu2, mu22 = mg_couplings(a, 0.31, -0.9, 0.1, mg)
        assert dmu > 0. and mu2 < 0. and float(mu22) == pytest.approx(2. * mu2**2 / dmu, rel=1e-12)


@pytest.mark.parametrize("kwargs, message", [(dict(mg={"model": "f(R)"}), "MG model"), (dict(mg={"model": "eftofde", "alpha_M0": 0.1}), "alpha_M"),
                                             (dict(mg={"model": "ndgp", "alpha_B0": -0.1}), "Unknown"), (dict(mg={"model": "ndgp"}, quintessence=True), "quintessence"),
                                             (dict(mg={"model": "ndgp"}, Omega0_k=0.01), "flat")])
def test_modified_gravity_guards(kwargs, message):
    with pytest.raises(ValueError, match=message): exact_time(0.31, 0.5, **kwargs)


def _mg_correlator(mg, **cosmo):
    c = Correlator({"output": "bPk", "multipole": 2, "z": 0.5, "kmax": 0.2, "xdata": np.linspace(0.02, 0.2, 8), "with_resum": False, "eft_basis": "eth", **({"mg": mg} if mg else {"with_exact_time": True})})
    c.compute({"omega_b": 0.02235, "omega_cdm": 0.12, "h": 0.675, "ln10^{10}A_s": 3.044, "n_s": 0.965, **cosmo}, cosmo_module="Symbolic")
    return c


def test_modified_gravity_correlator_rescales_linear_growth():
    # GR at alpha = 0 (bitwise up to round-off); P_lin x (D_MG / D_GR)^2 and f shifted by the ODE; unstable braiding (alpha_B0 > 0) gives NaN
    gr, zero, mg = _mg_correlator(None), _mg_correlator("eftofde", alpha_B0=0.), _mg_correlator("eftofde", alpha_B0=-0.3)
    np.testing.assert_allclose(zero.cosmo["pk_lin"], gr.cosmo["pk_lin"], rtol=1e-14)
    Om = gr.cosmo["Omega0_m"]; a, b = exact_time(Om, 0.5, mg={"model": "eftofde", "alpha_B0": -0.3}), exact_time(Om, 0.5)
    np.testing.assert_allclose(mg.cosmo["pk_lin"] / gr.cosmo["pk_lin"], (a["D"] / b["D"])**2, rtol=1e-12)
    assert mg.cosmo["f"] - gr.cosmo["f"] == pytest.approx(a["f"] - b["f"], abs=1e-14) and mg.cosmo["G1t"] == pytest.approx(a["G1t"], abs=1e-14)
    assert np.isnan(_mg_correlator("eftofde", alpha_B0=0.3).cosmo["pk_lin"]).all()
    nd = _mg_correlator("ndgp", sqrt_Omega_rc=0.5); assert nd.cosmo["f"] > gr.cosmo["f"] and (nd.cosmo["pk_lin"] > gr.cosmo["pk_lin"]).all() # nDGP normal branch: more growth


@pytest.mark.parametrize("option", ["with_quintessence", "with_nonequal_time"])
def test_modified_gravity_option_conflicts(option):
    with pytest.raises(ValueError, match="Modified gravity"): Correlator({"output": "bPk", "z": 0.5, "kmax": 0.2, "xdata": np.linspace(0.02, 0.2, 8), "mg": "ndgp", option: True, "z1": 0.5, "z2": 0.5})


@pytest.mark.parametrize("z", [0., 0.57, 3.])
def test_forward_ode_eds_limit_is_exact(z):
    out = exact_time(1., z)
    assert (out["G1"], out["Y1"], out["G1t"], out["V12t"], out["f"]) == (1., 0., 3/7, 1/7, 1.)
    assert out["D"] == pytest.approx(1. / (1. + z), rel=1e-14) # D = a in EdS


def test_forward_ode_massive_neutrinos_in_matter_domination():
    # Omega_m = 1 with a non-clustering fraction f_nu: constant coefficients, f solves f^2 + f/2 = 3/2 (1 - f_nu), and the second- and third-order vectors are the
    # fixed points of (B - n f) v = -f e_sigma (sourced by mG1t at third order), B = [[0, f], [S0/f, f - S0/f]], S0 = 3/2 (1 - f_nu)
    f_nu = 0.05; S0 = 1.5 * (1. - f_nu); f = (-0.5 + np.sqrt(0.25 + 4. * S0)) / 2.
    B = np.array([[0., f], [S0 / f, f - S0 / f]]); solve = lambda n, s: np.linalg.solve(B - n * f * np.eye(2), -f * s)
    g1, g2 = solve(2, np.array([1., 0.])), solve(2, np.array([0., 1.])); h11, h12 = solve(3, np.array([g1[1], 0.])), solve(3, np.array([0., g1[1]]))
    out = exact_time(1., 0.5, f_nu=f_nu)
    assert out["f"] == pytest.approx(f, abs=1e-12) and out["G1t"] == pytest.approx(g1[1], abs=1e-12)
    assert out["V12t"] == pytest.approx(h12[1], abs=1e-12) and out["Y1"] == pytest.approx(h11[0] + h12[0] - 3/14, abs=1e-12)
    assert g1[0] + g2[0] == pytest.approx(1., abs=1e-14) # mass-momentum conservation: (G1 = mG1d + mG2d = 1), also with f_nu


def test_forward_ode_growth_rate_matches_linear_growth_equation_with_neutrinos():
    # f of the ODE against D'' + F D' = 3/2 (1 - f_nu) Omega_m(a) D in ln a (solve_ivp; F from H with the total matter), started on the matter-domination growing mode
    from scipy.integrate import solve_ivp
    from pybird.exact_time import cpl_background
    Om, w0, wa, Ok, f_nu, z = 0.31, -0.9, -0.2, 0.01, 0.02, 0.6
    def rhs(x, y):
        k, d, w = cpl_background(np.exp(x), Om, w0, wa, Ok); m = 1. - k - d
        return y[1], -(2. - 0.5 * (3. * m + 2. * k + 3. * (1. + w) * d)) * y[1] + 1.5 * (1. - f_nu) * m * y[0]
    p = (-0.5 + np.sqrt(0.25 + 6. * (1. - f_nu))) / 2.; x0 = np.log(1e-4)
    y = solve_ivp(rhs, (x0, -np.log1p(z)), (1., p), method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1]
    assert exact_time(Om, z, w0, wa, Ok, f_nu)["f"] == pytest.approx(y[1] / y[0], abs=1e-7)


def test_forward_ode_is_independent_of_its_numerical_parameters():
    a, b = exact_time(0.3, 0.8, -0.85, -0.4, 0.02, 0.01), exact_time(0.3, 0.8, -0.85, -0.4, 0.02, 0.01, N=256, a0=1e-4)
    for key in EXACT_TIME_KEYS + ("f",): assert a[key] == pytest.approx(b[key], abs=1e-7)


@pytest.mark.slow
@pytest.mark.jax
@pytest.mark.parametrize("precision", ["64", "32"])
def test_forward_ode_on_jax_jits_and_differentiates(precision, run_check):
    run_check("exact_time", precision)


def test_eds_coefficients_are_exact():
    coefficients = ExactTime(GreenFunction(1.0)).coefficients(0.5)

    assert coefficients == {
        "G1": 1.0,
        "Y1": 0.0,
        "G1t": 3.0 / 7.0,
        "V12t": 1.0 / 7.0,
    }


def test_lcdm_coefficients_match_reference_implementation():
    coefficients = compute_exact_time({"Omega0_m": 0.3, "z": 0.57})

    assert coefficients["G1"] == 1.0
    assert coefficients["G1t"] == pytest.approx(0.4322644248674676, rel=2e-7)
    assert coefficients["V12t"] == pytest.approx(0.14240037760938842, rel=2e-7)
    assert coefficients["Y1"] == pytest.approx(0.0007189579966779894, rel=2e-5)


def test_cpl_solver_reduces_to_constant_w_solution():
    a = 1.0 / 1.57
    analytic = ExactTime(GreenFunction(0.3, w0=-0.9)).coefficients(a)
    numerical = ExactTime(GreenFunction(0.3, w0=-0.9, wa=1e-12)).coefficients(a)

    for key in EXACT_TIME_KEYS:
        assert numerical[key] == pytest.approx(analytic[key], rel=2e-5, abs=7e-6)


def test_cpl_clustering_quintessence_uses_consistent_c_derivative():
    growth = GreenFunction(0.3, w0=-0.9, wa=0.2, quintessence=True)
    a = 0.6
    step = 1e-5
    finite_difference = (
        np.log(growth.C(a * np.exp(step)))
        - np.log(growth.C(a * np.exp(-step)))
    ) / (2.0 * step)

    assert growth._dlnC_dlna(a) == pytest.approx(finite_difference, rel=2e-8)
    coefficients = ExactTime(growth).coefficients(a)
    assert coefficients["G1"] != 1.0
    assert all(np.isfinite(value) for value in coefficients.values())


def test_cosmo_prepares_and_bird_consumes_exact_time(linear_cosmology):
    config = {"with_exact_time": True, "with_quintessence": False}
    cosmology = Cosmo(config).add_exact_time(linear_cosmology)
    common = Common(Nl=2, kmax=0.2, eft_basis="eth", exact_time=True)
    bird = Bird(cosmology=cosmology, with_bias=False, co=common)

    for key in EXACT_TIME_KEYS:
        assert getattr(bird, key) == cosmology[key]


def test_partial_exact_time_input_is_rejected(linear_cosmology):
    config = {"with_exact_time": True, "with_quintessence": False}
    cosmology = {**linear_cosmology, "G1": 1.0}

    with pytest.raises(ValueError, match="all exact-time coefficients"):
        Cosmo(config).add_exact_time(cosmology)


def test_emulator_uses_eds_without_time_integration(monkeypatch):
    def unexpected_integration(*args, **kwargs):
        raise AssertionError('Emulator must not compute exact-time integrals')

    monkeypatch.setattr('pybird.cosmo.compute_exact_time', unexpected_integration)
    engine = Cosmo({'with_exact_time': True, 'with_emu': True})
    original = {'Omega0_m': 0.3, 'G1': 2.0}
    result = engine.add_exact_time(original)
    for key, expected in zip(EXACT_TIME_KEYS, [1., 0., 3./7., 1./7.]):
        assert result[key] == expected
    assert original == {'Omega0_m': 0.3, 'G1': 2.0}

    jax = pytest.importorskip('jax')
    traced = jax.jit(lambda omega: engine.add_exact_time({'Omega0_m': omega}))(0.3)
    for key in EXACT_TIME_KEYS:
        np.testing.assert_allclose(traced[key], result[key])


def test_cosmo_uses_config_redshift_and_common_background_aliases():
    config = {"with_exact_time": True, "with_quintessence": False, "z": 0.57}
    cosmology = Cosmo(config).add_exact_time({"Omega_m": 0.3, "w0": -0.9})

    assert cosmology["z"] == 0.57
    assert cosmology["Omega0_m"] == 0.3
    assert cosmology["w0_fld"] == -0.9
    assert all(key in cosmology for key in EXACT_TIME_KEYS)


def test_cosmo_reads_class_inputs_not_its_speed_of_light():
    # classy's Class.c is the speed of light (a float); its input parameters are in .pars
    engine = type("ClassLike", (), {"c": 299792458.0, "pars": {"w0_fld": -0.9}})()
    cosmo = Cosmo({"with_exact_time": True, "z": 0.5})._add_time_background({}, {}, engine=engine)

    assert cosmo["w0_fld"] == -0.9 and cosmo["wa_fld"] == 0.0 and cosmo["Omega0_k"] == 0.0


def test_exact_time_supports_batched_backgrounds():
    coefficients = compute_exact_time(
        {"Omega0_m": np.array([1.0, 0.3]), "z": np.array([0.0, 0.57])}
    )

    assert coefficients["G1t"].shape == (2,)
    assert coefficients["G1t"][0] == 3.0 / 7.0
    assert coefficients["G1t"][1] > 3.0 / 7.0


def test_legacy_vectorized_greenfunction_interface_is_preserved():
    a = 1.0 / 1.57
    vectorized = GreenFunction([0.3, 0.31], vectorize=True).mG1t(a)
    scalar = np.array([GreenFunction(value).mG1t(a) for value in (0.3, 0.31)])

    np.testing.assert_allclose(vectorized, scalar, rtol=2e-7)


def test_exact_tree_triposh_rejects_exact_time_and_ap():
    base = {
        "output": "bBk",
        "z": 0.57,
        "with_bk_tree_level": True,
        "with_bk_resum": False,
        "with_bk_tripoSH": True,
        "with_exact_tree_tripoSH": True,
        "with_exact_time": False,
        "k12": np.array([[0.04], [0.05]]),
    }

    with pytest.raises(ValueError, match="EdS/no-AP debug path"):
        Correlator({**base, "with_exact_time": True}, load_engines=False)

    with pytest.raises(ValueError, match="EdS/no-AP debug path"):
        Correlator({**base, "with_bk_ap": True}, load_engines=False)


def test_exact_time_tree_bispectrum_uses_prepared_coefficients(linear_cosmology):
    correlator = Correlator(
        {
            "output": "bBk",
            "z": 0.57,
            "with_exact_time": True,
            "with_bk_tree_level": True,
            "with_bk_resum": False,
            "k123": np.array([[0.04], [0.05], [0.06]]),
            "k123_eff": np.array([[0.04], [0.05], [0.06]]),
        }
    )

    correlator.compute(linear_cosmology)

    assert correlator.bird.G1t > 3.0 / 7.0
    assert np.all(np.isfinite(correlator.bird.B211))


@pytest.mark.parametrize("output", ["bPk", "bCf"])
def test_clustering_quintessence_loop_layouts_agree(linear_cosmology, output):
    """Nloop = 35 (with_time=False: f, G1t, Y1, V12t and G1 outside the templates) = Nloop = 12 (inside) with G1 != 1 (was 0.4-1% of max|P_l| at w0 = -0.8)."""
    from pybird.correlator import Correlator
    xdata = np.arange(0.01, 0.25, 0.02) if output == "bPk" else np.array([30., 60., 100., 120.])
    base = dict(output=output, multipole=3, xdata=xdata, km=0.7, kr=0.35, nd=3e-4, with_resum=False, with_quintessence=True, z=0.57, fftaccboost=1)
    bias = dict(Bb1=1.9, Bb2=0.6, Bb5=0.3, Bb3=-0.2, Bb8=0.05, Bc1=0.3, Bc2=0.4, Bc3=-0.2, Bc4=0.1, Be1=0.5, Be2=0.3, ce2=0.2)
    out = {}
    for with_time in (True, False):
        c = Correlator({**base, "with_time": with_time}); c.compute(dict(linear_cosmology, w0_fld=-0.8))
        assert c.co.Nloop == (12 if with_time else 35) and abs(c.bird.G1 - 1.) > 0.03
        out[with_time] = np.asarray(c.get(dict(bias)))
    np.testing.assert_allclose(out[False], out[True], rtol=0, atol=1e-12 * np.abs(out[True]).max())
