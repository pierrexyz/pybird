"""UV matching: the Pk P13/P22 local pieces and their cutoff dependence absorbed by counterterms, the Bk k^2 matching per multipole, the stage where it applies,
and the renorm_cutoff options."""
import numpy as np
import pytest

import pybird.bk_nonlinear as bk_nonlinear
from pybird.correlator import Correlator
from pybird.uvsub import UVSub


class _ConstantFFT:
    def __init__(self):
        self.x = np.geomspace(1.e-4, 100., 32)
        self.Pow = np.array([0.])

    def Coef(self, kin, pin):
        return np.array([2.])


class _PowerCommon:
    exact_time = False
    N13 = 13
    k = np.array([0.1, 0.2])


def _empty_power_bird():
    return type(
        "Bird",
        (),
        {
            "kin": np.array([0.1, 1.0]),
            "Pin": np.ones(2),
            "P11": np.array([3.0, 4.0]),
            "P13": np.zeros((10, 2)),
            "P22": np.zeros((28, 2)),
            "C13l": np.zeros((2, 10, 2)),
            "Cct": np.array([[1.0, 2.0], [3.0, 4.0]]),
        },
    )()


def test_power_spectrum_uv_matching_subtracts_p13_and_p22_local_pieces():
    nonlinear = type("NonLinear", (), {"fft": _ConstantFFT()})()
    matching = UVSub(nonlinear, renorm_cutoff=0.7, co=_PowerCommon())
    bird = _empty_power_bird()

    matching.UVPsCf(bird)

    interval = matching.qUV[-1] - matching.qUV[0]
    expected_sigmavv = 2.0 * interval / (2.0 * np.pi**2)
    expected_sigmavvdd = 4.0 * interval / (2.0 * np.pi**2)
    expected_p13 = -expected_sigmavv * np.einsum(
        "n,k->nk", matching.uv13, _PowerCommon.k**2 * bird.P11
    )
    expected_p22 = -expected_sigmavvdd * np.einsum(
        "n,k->nk", matching.uv22, _PowerCommon.k**2
    )
    expected_c13 = -expected_sigmavv * np.einsum(
        "n,lk->lnk", matching.uv13, bird.Cct
    )

    np.testing.assert_allclose(bird.P13, expected_p13)
    np.testing.assert_allclose(bird.P22, expected_p22)
    np.testing.assert_allclose(bird.C13l, expected_c13)


def test_power_spectrum_uv_tail_decreases_with_cutoff():
    fft = _ConstantFFT()
    fft.Pow = np.array([-2.])
    fft.Coef = lambda kin, pin: np.array([1.])
    nonlinear = type("NonLinear", (), {"fft": fft})()

    low = UVSub(nonlinear, renorm_cutoff=0.7, co=_PowerCommon())
    low.UVPsCf(_empty_power_bird())
    high = UVSub(nonlinear, renorm_cutoff=1.4, co=_PowerCommon())
    high.UVPsCf(_empty_power_bird())

    assert high.sigmavv < low.sigmavv
    assert high.sigmavvdd < low.sigmavvdd


@pytest.mark.parametrize('jax_backend', [False, True])
def test_bispectrum_k2_matching_adds_counterpieces_per_multipole(monkeypatch, jax_backend):
    nonlinear = bk_nonlinear.bk_NonLinear.__new__(bk_nonlinear.bk_NonLinear)
    nonlinear.co = type(
        "Common",
        (),
        {"bk_multipole": [{"l": 0, "mu_i": 1}, {"l": 2, "mu_i": 1}]},
    )()
    nonlinear.k123 = np.ones((3, 2))
    nonlinear.co.k123_eff = 2 * nonlinear.k123
    nonlinear.qUV = np.geomspace(0.7, 100., 8)
    nonlinear.Coef = lambda bird: np.zeros(1)

    k0_integrals = []

    def uv222(*args):
        np.testing.assert_array_equal(args[0], nonlinear.k123[0])
        k0_integrals.append(args[4])
        return (1. + args[-1]['l']) * np.ones((2, 2))

    def uv321(*args):
        np.testing.assert_array_equal(args[-2], np.ones(2))
        k0_integrals.append(args[4])
        return (1. + args[-1]['l']) * np.ones((3, 2))

    monkeypatch.setattr(bk_nonlinear, "basis_fun1", lambda q: np.zeros((1, q.size)))
    monkeypatch.setattr(bk_nonlinear, "basis_fun1_prime", lambda q: np.zeros((1, q.size)))
    monkeypatch.setattr(bk_nonlinear, "basis_fun1_prime_prime", lambda q: np.zeros((1, q.size)))
    monkeypatch.setattr(bk_nonlinear, "UV222", uv222)
    monkeypatch.setattr(bk_nonlinear, "UV321_I", uv321)
    monkeypatch.setattr(bk_nonlinear, "UV_pairs", lambda name, *args: (1. + args[-1]['l']) * np.ones((4, 2)))

    bird = type(
        "Bird",
        (),
        {
            "B222": np.zeros((2, 2, 2)),
            "B321_I": np.zeros((2, 3, 2)),
            "B321_II": np.zeros((2, 4, 2)),
            "B411": np.zeros((2, 4, 2)),
            "P1": np.ones(2),
            "P2": np.ones(2),
            "P3": np.ones(2),
        },
    )()

    bird.iPBloop = lambda k: k**2
    monkeypatch.setattr(bk_nonlinear, 'is_jax', jax_backend)
    if jax_backend:
        jnp = pytest.importorskip('jax.numpy')
        bird.B222, bird.B321_I, bird.B321_II, bird.B411 = (jnp.asarray(getattr(bird, n)) for n in ('B222', 'B321_I', 'B321_II', 'B411'))
    nonlinear._apply_uvmatch_k2(bird)

    np.testing.assert_array_equal(bird.B222[0], np.ones((2, 2)))
    np.testing.assert_array_equal(bird.B222[1], 3.0 * np.ones((2, 2)))
    np.testing.assert_array_equal(bird.B321_I[0], np.ones((3, 2)))
    np.testing.assert_array_equal(bird.B321_I[1], 3.0 * np.ones((3, 2)))
    for name in ('B321_II', 'B411'): np.testing.assert_array_equal(getattr(bird, name), np.array([np.ones((4, 2)), 3.0 * np.ones((4, 2))]))
    assert all(value == 0 for value in k0_integrals)


def test_bispectrum_uv_ir_pieces_follow_leg_relabelling():
    from pybird.bk_uv import IR, UV222, UV321_I, UV_pairs
    k, P = [np.array([0.05, 0.07, 0.02]), np.array([0.08, 0.09, 0.1]), np.array([0.11, 0.06, 0.11])], [np.array([1.3, 0.9, 2.]), np.array([0.7, 0.5, 0.6]), np.array([0.45, 0.8, 0.3])]
    I222, I321 = (1.2, 0.8, 0.6, 0.5, 0.7), (1.1, 0.9, 1.3, 0.4)
    lm = lambda i: {'l': 0, 'mu_i': 1} if i == 0 else {'l': 2, 'mu_i': i}
    pieces = {**{name: lambda k, P, i, name=name: IR(name, *k, *P, lm(i)) for name in ('B222', 'B321_I', 'B321_II', 'B411')},
              'UV222': lambda k, P, i: UV222(*k, *I222, lm(i)), 'UV321_I': lambda k, P, i: UV321_I(*k, *I321, *P, lm(i)),
              **{'UV' + name: lambda k, P, i, name=name: UV_pairs(name, *k, 1.3, *P, lm(i)) for name in ('B321_II', 'B411')}}
    for name, f in pieces.items():
        for a, b in ((0, 1), (1, 2), (0, 2)): # B0 is symmetric, Q_a and Q_b swap
            s = [b if i == a else a if i == b else i for i in range(3)]
            ks, Ps = [k[i] for i in s], [P[i] for i in s]
            np.testing.assert_allclose(f(ks, Ps, 0), f(k, P, 0), rtol=1e-10, atol=1e-14, err_msg=name)
            np.testing.assert_allclose(f(ks, Ps, a + 1), f(k, P, b + 1), rtol=1e-10, atol=1e-14, err_msg=name)
    zero = 0. # the k^0 tadpole: B222 is isotropic, B321_I ∝ Z1(k_i) P_i is not
    assert all(np.abs(UV222(*k, zero, 0.8, zero, zero, zero, lm(i))).max() < 1e-12 for i in (1, 2, 3))
    assert all(np.abs(UV321_I(*k, zero, 0.9, zero, zero, *P, lm(i))).max() > 1e-3 for i in (1, 2, 3))


@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('cutoff', [-1., 0.7])
def test_uv_matching_is_applied_at_the_correct_stage(direct, cutoff):
    from types import SimpleNamespace
    from pybird.bk_projection import bk_Projection
    nonlinear = bk_nonlinear.bk_NonLinear.__new__(bk_nonlinear.bk_NonLinear)
    nonlinear.with_loop_spline = direct
    nonlinear.renorm_cutoff = cutoff
    nonlinear.co = SimpleNamespace(k123_eff=np.ones((3, 2)),
        with_bk_ap=False, with_bk_mixing=False, with_bk_binning=not direct, with_bk_tripoSH=False,
        with_bk_survey_mask=False, bk_multipole=[{'l': 0, 'mu_i': 1}],
        bk_multipole_output=[{'l': 0, 'mu_i': 1}],
        get_spline_3d=lambda values: lambda k: values + 10.)
    fields = ['B222', 'B321_I', 'B321_II', 'B411', 'Bctr1', 'Bctr2']
    nonlinear.co.bk_diagrams = fields
    bird = SimpleNamespace(with_bk_nnlo=False, **dict.fromkeys(fields, 0.))
    calls = []
    nonlinear._apply_uvmatch_k2 = lambda bird: calls.append(bird.B222)
    nonlinear.UVmatch_k2(bird)
    assert calls == ([0.] if cutoff >= 0 else [])
    projection = bk_Projection.__new__(bk_Projection)
    projection.co = nonlinear.co
    projection.set_output()
    projection.output(bird)
    assert calls == ([] if cutoff < 0 else [0.])


@pytest.mark.parametrize(
    ("cutoff", "enabled"),
    [(-1, False), (0, True), (0.7, True)],
)
def test_renormalization_cutoff_controls_internal_matching_flags(cutoff, enabled):
    correlator = Correlator(
        {"output": "bPk", "renorm_cutoff": cutoff}, load_engines=False
    )

    assert correlator.c["with_uvmatch_k2"] is enabled
    assert correlator.c["with_bk_uvmatch_k2"] is False


@pytest.mark.parametrize("cutoff", [-0.5, np.nan, np.inf, -np.inf, True])
def test_invalid_renormalization_cutoff_is_rejected(cutoff):
    with pytest.raises(ValueError, match="renorm_cutoff"):
        Correlator(
            {"output": "bPk", "renorm_cutoff": cutoff}, load_engines=False
        )


def test_finite_cutoff_is_rejected_for_power_spectrum_emulator():
    with pytest.raises(ValueError, match="emulator"):
        Correlator(
            {"output": "bPk", "with_emu": True, "renorm_cutoff": 0.7},
            load_engines=False,
        )


@pytest.mark.parametrize(
    "config",
    [
        {"output": "bmPk"},
        {"output": "bPk", "with_tidal_alignments": True},
    ],
)
def test_finite_cutoff_rejects_pk_loop_bases_without_uv_coefficients(config):
    with pytest.raises(ValueError, match="finite 'renorm_cutoff'"):
        Correlator(
            {**config, "renorm_cutoff": 0.7},
            load_engines=False,
        )


def test_finite_cutoff_runs_with_bias_dependent_pk_evaluation(
    linear_cosmology, make_bias
):
    correlator = Correlator(
        {
            "output": "bPk",
            "multipole": 2,
            "xdata": np.array([0.05, 0.1]),
            "with_bias": True,
            "with_resum": False,
            "with_stoch": False,
            "fftaccboost": 1,
            "renorm_cutoff": 0.7,
        }
    )
    cosmology = dict(linear_cosmology)
    cosmology["bias"] = make_bias(correlator)

    correlator.compute(cosmology)
    prediction = np.asarray(correlator.get())

    assert prediction.shape == (2, 2)
    assert np.all(np.isfinite(prediction))


def test_pk_uv_cutoff_dependence_is_absorbed_by_counterterms(
    linear_cosmology, make_bias
):
    xdata = np.linspace(0.02, 0.20, 19)
    config = {
        "output": "bPk",
        "multipole": 3,
        "xdata": xdata,
        "eft_basis": "eftoflss",
        "with_bias": False,
        "with_resum": False,
        "with_stoch": True,
        "fftaccboost": 1,
    }
    correlator_infinity = Correlator({**config, "renorm_cutoff": -1})
    correlator_finite = Correlator({**config, "renorm_cutoff": 0.7})
    cosmology = {key: value for key, value in linear_cosmology.items() if value is not None}
    correlator_infinity.compute(cosmology)
    correlator_finite.compute(cosmology)

    bias = make_bias(correlator_finite)
    prediction_infinity = np.asarray(correlator_infinity.get(bias))
    prediction_finite = np.asarray(correlator_finite.get(bias))
    parameters = ["cct", "cr1", "cr2", "ce1", "ce2"]
    templates = np.asarray(correlator_finite.getmarg(bias, parameters)).reshape(
        len(parameters), 3, xdata.size
    )

    # Determine the five shifts below k=0.1, then test the independent high-k bins.
    fit = xdata <= 0.1
    design = templates[:, :, fit].reshape(len(parameters), -1).T
    target = (prediction_infinity - prediction_finite)[:, fit].reshape(-1)
    shifts = np.linalg.lstsq(design, target, rcond=None)[0]
    shifted_bias = {
        **bias,
        **{parameter: bias[parameter] + shift for parameter, shift in zip(parameters, shifts)},
    }
    prediction_shifted = np.asarray(correlator_finite.get(shifted_bias))
    residual = prediction_shifted[:, ~fit] - prediction_infinity[:, ~fit]
    cutoff_shift = prediction_finite[:, ~fit] - prediction_infinity[:, ~fit]
    residual_fraction = np.linalg.norm(residual) / np.linalg.norm(cutoff_shift)

    assert np.linalg.norm(cutoff_shift) > 1.0
    assert residual_fraction < 5.e-4


def test_bispectrum_tree_level_disables_all_loop_uv_operations():
    correlator = Correlator(
        {
            "output": "bBk",
            "k123": np.array([[0.05], [0.06], [0.08]]),
            "with_bk_tree_level": True,
            "renorm_cutoff": 0.7,
        },
        load_engines=False,
    )

    assert correlator.c["with_bk_uvsub_tadpole"] is False
    assert correlator.c["with_bk_uvmatch_k2"] is False


def test_bispectrum_quadrupole_k2_matching_is_enabled():
    correlator = Correlator({"output": "bBk", "k123": np.array([[0.05], [0.06], [0.08]]), "bk_multipole": [{"l": 0, "mu_i": 1}, {"l": 2, "mu_i": 1}], "renorm_cutoff": 0.7}, load_engines=False)
    assert correlator.c["with_bk_uvmatch_k2"] is True


def test_removed_uv_booleans_are_not_public_configuration_options():
    with pytest.raises(Exception, match="not an available configuration option"):
        Correlator({"with_uvsub": True}, load_engines=False)
    with pytest.raises(Exception, match="not an available configuration option"):
        Correlator({"with_bk_uvmatch": True}, load_engines=False)


def test_massive_basis_derivatives_used_by_bk_matching_are_consistent():
    q = np.array([0.2, 0.7, 2.0])
    step = 1.e-5 * q
    first_difference = (
        bk_nonlinear.basis_fun1(q + step)
        - bk_nonlinear.basis_fun1(q - step)
    ) / (2.0 * step)
    second_difference = (
        bk_nonlinear.basis_fun1(q + step)
        - 2.0 * bk_nonlinear.basis_fun1(q)
        + bk_nonlinear.basis_fun1(q - step)
    ) / step**2

    np.testing.assert_allclose(
        bk_nonlinear.basis_fun1_prime(q), first_difference, rtol=2.e-5, atol=2.e-7
    )
    np.testing.assert_allclose(
        bk_nonlinear.basis_fun1_prime_prime(q),
        second_difference,
        rtol=2.e-4,
        atol=2.e-5,
    )
