"""Correlator: configuration defaults and flags, the active EFT parameters, two-point predictions against the reference, getmarg against finite differences,
real space, NNLO counterterms, the correlation function, and the multipoles the model computes."""
import numpy as np
import pytest

from pybird.common import Common
from pybird.correlator import Correlator
from pybird.cosmo import Cosmo
from pybird.resum import Resum


def _config(output="bPk", eft_basis="eth", xdata=None):
    if xdata is None:
        xdata = np.array([0.02, 0.05, 0.08, 0.12, 0.18])
    return {
        "output": output,
        "multipole": 3,
        "xdata": xdata,
        "eft_basis": eft_basis,
        "with_resum": True,
        "with_stoch": output == "bPk",
        "with_exact_time": False,
        "fftaccboost": 1,
    }


def test_correlator_defaults_and_output_flags():
    correlator = Correlator({}, load_engines=False)

    assert correlator.c["output"] == "bPk"
    assert correlator.c["eft_basis"] == "eth"
    assert correlator.c["ap_n_GL"] == 4
    assert correlator.c["with_exact_time"] is False
    assert correlator.c["with_pk"] is True
    assert correlator.c["with_cf"] is False
    assert correlator.c["real_space"] is False


def test_cf_defaults_fftlog_1024_and_bao_resummation():
    pk = Correlator({"output": "bPk"}, load_engines=False)
    assert (pk.c["fftaccboost"], pk.c["optiresum"]) == (1, False)
    pk.set({"output": "bCf"}, load_engines=False)  # option values persist across set(): Cf defaults still apply
    assert (pk.c["fftaccboost"], pk.c["optiresum"]) == (4, True)
    user = Correlator({"output": "bCf", "fftaccboost": 2, "optiresum": False}, load_engines=False)
    assert (user.c["fftaccboost"], user.c["optiresum"]) == (2, False)


def test_m22_kernel_finite_at_large_nfft():
    """M22a in log space: equal to the Gamma-function ratio where that is finite, finite where it underflows (NFFT >= 1024)."""
    from scipy.special import gamma
    from fftlog.fftlog import FFTLog
    from pybird.nonlinear import M22a
    ratio = lambda n1, n2: gamma(1.5 - n1) * gamma(1.5 - n2) * gamma(-1.5 + n1 + n2) / (8. * np.pi**1.5 * gamma(n1) * gamma(3 - n1 - n2) * gamma(n2))
    for N in (256, 2048):
        n = -0.5 * np.asarray(FFTLog(Nmax=N, xmin=1e-4, xmax=100., bias=-1.6, window=0.2).Pow)
        n1, n2 = np.meshgrid(n, n, indexing="ij")
        M, R = M22a(n1, n2), ratio(n1, n2)
        assert np.all(np.isfinite(M))
        ok = np.isfinite(R) & (np.abs(R) > 1e-250)
        np.testing.assert_allclose(M[ok], R[ok], rtol=1e-8)
    assert not np.all(np.isfinite(R))  # the direct ratio fails on the NFFT 2048 frequencies


@pytest.mark.parametrize('tripoSH', [False, True])
def test_real_space_selects_pk_and_bk_monopoles(tripoSH):
    correlator = Correlator({
        'output': 'bPk,bBk', 'real_space': True, 'multipole': 3,
        'with_bk_tree_level': True, 'with_bk_tripoSH': tripoSH,
        'k123': np.array([[0.04], [0.05], [0.06]]),
        'k12': np.array([[0.04], [0.05]]),
        'bk_multipole': [{'l': 2, 'mu_i': 1}],
        'bk_tripoSH_multipole': [{'l1': 2, 'l2': 0, 'L': 2}],
    }, load_engines=False)
    assert correlator.c['multipole'] == correlator.co.Nl == 1
    assert correlator.c['bk_multipole'] == [{'l': 0, 'mu_i': 1}]
    assert correlator.c['bk_tripoSH_multipole'] == [{'l1': 0, 'l2': 0, 'L': 0}]


def test_legacy_real_space_alias():
    with pytest.warns(FutureWarning, match='real_space=True'):
        correlator = Correlator({'multipole': 0}, load_engines=False)
    assert correlator.c['real_space'] is True
    assert correlator.c['multipole'] == 1


@pytest.mark.parametrize('basis', ['eth', 'eftoflss', 'westcoast', 'eastcoast', 'pbj'])
@pytest.mark.parametrize('real_space', [False, True])
def test_pk_active_eft_parameters(basis, real_space, linear_cosmology, make_bias):
    correlator = Correlator({**_config(eft_basis=basis), 'real_space': real_space,
                            'with_resum': False, 'with_nnlo_counterterm': True})
    inactive = {'eth': ['Bc2', 'Bc3', 'Bc4', 'ce2'],
                'eftoflss': ['cr1', 'cr2', 'ce2'],
                'westcoast': ['cr1', 'cr2', 'ce2'],
                'eastcoast': ['c2', 'c4', 'ct'],
                'pbj': ['c2', 'c4', 'ct']}[basis]
    for parameter in inactive:
        assert (parameter in correlator.eft_parameters_list) == (not real_space)
        assert (parameter in correlator.gauss_eft_parameters_list) == (not real_space)
    if basis in ['eastcoast', 'pbj']:
        assert 'ce2' in correlator.eft_parameters_list
    correlator.compute(linear_cosmology)
    minimal = make_bias(correlator)
    baseline = np.asarray(correlator.get(minimal))
    assert np.all(np.isfinite(baseline))
    if real_space:
        # Omitted coefficients do not change the real-space prediction.
        varied = {**minimal, **dict.fromkeys(inactive, 1.)}
        np.testing.assert_allclose(correlator.get(varied), baseline)


def test_real_space_rejects_redshift_bin():
    with pytest.raises(ValueError, match='with_redshift_bin'):
        Correlator({'real_space': True, 'with_redshift_bin': True}, load_engines=False)


@pytest.mark.parametrize('jax_branch', [False, True])
@pytest.mark.parametrize('real_space', [False, True])
def test_monopole_growth_rate(monkeypatch, linear_cosmology, jax_branch, real_space):
    correlator = Correlator({'multipole': 1, 'real_space': real_space}, load_engines=False)
    correlator._Correlator__read_cosmo(linear_cosmology)
    monkeypatch.setattr('pybird.correlator.is_jax', jax_branch)
    correlator._Correlator__is_cosmo_conflict()
    assert correlator.cosmo['f'] == (0. if real_space else linear_cosmology['f'])


@pytest.mark.parametrize('basis', ['eftoflss', 'westcoast', 'eth'])
def test_real_space_prediction_matches_zero_growth(linear_cosmology, make_bias, basis):
    config = {**_config(eft_basis=basis), 'with_resum': False}
    real = Correlator({**config, 'real_space': True})
    zero_growth = Correlator({**config, 'multipole': 1})
    real.compute(linear_cosmology)
    zero_growth.compute({**linear_cosmology, 'f': 0.})
    bias = make_bias(real)
    prediction = np.asarray(real.get(bias))
    reference_bias = {**dict.fromkeys(zero_growth.eft_parameters_list, 0.), **bias}
    reference = np.asarray(zero_growth.get(reference_bias))
    assert prediction.shape == (1, len(config['xdata']))
    np.testing.assert_allclose(prediction, reference)
    if basis != 'eth':
        assert 'cr1' not in real.eft_parameters_list
        assert 'cr1' in zero_growth.eft_parameters_list


@pytest.mark.parametrize(
    ("output", "xdata"),
    [
        ("bPk", np.array([0.02, 0.05, 0.10])),
        ("bCf", np.array([40.0, 80.0, 120.0])),
    ],
)
def test_correlator_computes_public_two_point_outputs(
    output, xdata, linear_cosmology, make_bias
):
    correlator = Correlator(_config(output=output, xdata=xdata))
    correlator.compute(linear_cosmology)
    prediction = np.asarray(correlator.get(make_bias(correlator)))

    assert prediction.shape == (3, xdata.size)
    assert np.all(np.isfinite(prediction))


@pytest.mark.parametrize(
    ("output", "block", "rtol"),
    [("bPk", "bPk", 2e-10), ("bCf", "bCf", 3e-5)],
)
def test_two_point_predictions_match_the_reference(
    output, block, rtol, linear_cosmology, reference_data, make_bias
):
    reference = reference_data["reference"][block]
    xdata = np.asarray(reference["x"])
    correlator = Correlator({**_config(output=output, eft_basis="eftoflss", xdata=xdata), "optiresum": False})  # reference settings
    correlator.compute(linear_cosmology)
    prediction = np.asarray(correlator.get(make_bias(
        correlator,
        b1=1.95,
        b2=0.41,
        b3=-0.36,
        b4=0.41,
        cct=0.18,
        cr1=-0.84,
        cr2=-0.81,
        ce0=1.50,
        ce1=0.0,
        ce2=-1.63 * (correlator.c["kr"] / correlator.c["km"])**2,
    )))
    expected = np.vstack([reference[f"l{ell}"] for ell in (0, 2, 4)])

    np.testing.assert_allclose(prediction, expected, rtol=rtol, atol=1e-10)


@pytest.mark.parametrize(
    ("basis", "multipole_weights"),
    [("eth", [0.5, 1, 0]), ("westcoast", [0, 1, 0]),
     ("eastcoast", [1/3, 2/3, 0]), ("pbj", [1/3, 2/3, 0]), ("eftoflss", [1/3, 2/3, 0])],
)
def test_line_of_sight_pk_stochastic_uses_kr(basis, multipole_weights, linear_cosmology, make_bias):
    k = np.array([0.03, 0.08, 0.15])
    correlator = Correlator({**_config(eft_basis=basis, xdata=k), "kr": 0.25, "km": 0.7})
    correlator.compute(linear_cosmology)
    bias = make_bias(correlator)
    expected = np.outer(multipole_weights, (k / correlator.c["kr"])**2 / correlator.c["nd"])
    if basis == "eftoflss":
        expected *= linear_cosmology["f"]
    response = correlator.get({**bias, "ce2": 1.0}) - correlator.get(bias)
    np.testing.assert_allclose(response, expected, atol=1e-9)
    np.testing.assert_allclose(correlator.getmarg(bias, ["ce2"])[0], expected.ravel(), atol=1e-9)


@pytest.mark.parametrize(
    ("basis", "parameter"),
    [
        ("eth", "Bc1"),
        ("eftoflss", "cct"),
        ("westcoast", "cct"),
        ("eastcoast", "c0"),
        ("eastcoast", "c4"),
        ("pbj", "c0"),
        ("pbj", "c2"),
        ("pbj", "c4"),
    ],
)
def test_getmarg_matches_finite_difference_for_each_pk_basis(
    basis, parameter, linear_cosmology, make_bias
):
    correlator = Correlator(
        _config(
            output="bPk",
            eft_basis=basis,
            xdata=np.array([0.03, 0.08, 0.15]),
        )
    )
    correlator.compute(linear_cosmology)
    bias = make_bias(correlator)
    baseline = np.asarray(correlator.get(bias)).reshape(-1)
    shifted = dict(bias)
    shifted[parameter] += 1.0

    finite_difference = np.asarray(correlator.get(shifted)).reshape(-1) - baseline
    marginalized = np.asarray(correlator.getmarg(bias, [parameter]))[0]

    np.testing.assert_allclose(marginalized, finite_difference, rtol=2e-10, atol=1e-8)


def test_pbj_basis_matches_eastcoast(linear_cosmology, make_bias):
    """pbj counterterms (2207.14784, eq. 2.9) are the eastcoast ones before the multipole projection (2004.10607, eq. 2.23)."""
    k, f = np.array([0.03, 0.08, 0.15]), linear_cosmology["f"]
    preds = {}
    for basis in ["eastcoast", "pbj"]:
        correlator = Correlator({**_config(eft_basis=basis, xdata=k), "with_nnlo_counterterm": True})
        correlator.compute(linear_cosmology)
        c0, c2, c4 = 3.1, -2.4, 1.7
        if basis == "pbj": c0, c2, c4 = c0 - f/3. * c2 + 3/35. * f**2 * c4, c2 - 6/7. * f * c4, c4
        preds[basis] = np.asarray(correlator.get(make_bias(correlator, c0=c0, c2=c2, c4=c4, ct=0.8, ce0=0.5, ce1=-0.3, ce2=0.7)))
    np.testing.assert_allclose(preds["pbj"], preds["eastcoast"], rtol=1e-12, atol=1e-10)


def test_parameter_variation_changes_prediction(linear_cosmology, make_bias):
    correlator = Correlator(_config())
    correlator.compute(linear_cosmology)
    bias = make_bias(correlator)
    baseline = correlator.get(bias)
    varied = correlator.get({**bias, "Bb1": bias["Bb1"] + 0.1})

    assert not np.allclose(baseline, varied)


def test_nnlo_counterterm_template_is_k4_linear_power(linear_cosmology):
    xdata = np.array([0.03, 0.08, 0.15])
    correlator = Correlator({**_config(xdata=xdata), "with_resum": False, "with_nnlo_counterterm": True})
    correlator.compute(linear_cosmology)
    bird, co = correlator.bird, correlator.co
    p11 = np.asarray(bird.P11l)[0, 0] / co.l11[0, 0]
    expected = np.einsum("ln,x->lnx", co.lnnlo, xdata**4 * p11)
    np.testing.assert_allclose(np.asarray(bird.Pnnlol), expected, rtol=1e-6, atol=1e-12)


def test_nnlo_counterterm_rejects_correlation_function():
    with pytest.raises(ValueError, match="with_nnlo_counterterm"):
        Correlator({"output": "bCf", "with_nnlo_counterterm": True}, load_engines=False)


def test_getmarg_does_not_depend_on_a_previous_get(linear_cosmology, make_bias):
    correlator = Correlator(_config(xdata=np.array([0.03, 0.08, 0.15])))
    correlator.compute(linear_cosmology)
    bias, names = make_bias(correlator), ["Bb3", "Bc1", "Bc2"]
    before = np.asarray(correlator.getmarg(bias, names))
    correlator.get({**bias, "Bb1": 2.5})
    np.testing.assert_allclose(np.asarray(correlator.getmarg(bias, names)), before)
    assert not any(correlator.default_eft_parameters.values())  # defaults are copied, never updated


@pytest.mark.slow
def test_class_massive_neutrinos_use_cb_power_spectrum():
    classy = pytest.importorskip("classy")
    cosmo = {'omega_b': 0.02237, 'omega_cdm': 0.12, 'h': 0.6736, 'ln10^{10}A_s': 3.036, 'n_s': 0.9649,
             'N_ur': 2.0328, 'N_ncdm': 1, 'm_ncdm': 0.06}
    correlator = Correlator({'output': 'bPk', 'multipole': 2, 'xdata': np.array([.05, .1]), 'z': .5})
    correlator.compute(cosmo, cosmo_module='class')
    M = classy.Class()
    M.set({**cosmo, 'output': 'mPk', 'P_k_max_h/Mpc': 2., 'z_max_pk': .5})
    M.compute()
    h = M.h()
    expected = [M.pk_cb_lin(k * h, .5) * h**3 for k in correlator.cosmo['kk']]
    np.testing.assert_allclose(correlator.cosmo['pk_lin'], expected, rtol=1e-12)


@pytest.mark.parametrize("with_mask", [False, True])
def test_measured_multipoles_use_hexadecapole_with_ap_and_window(linear_cosmology, make_bias, with_mask):
    # Two measured multipoles: AP and the window still need the model hexadecapole, so the model computes l = 0, 2, 4.
    xdata = np.array([0.03, 0.08, 0.15])
    common = {**_config(xdata=xdata), "with_ap": True, "H_fid": float(linear_cosmology["H"]) * 1.01, "D_fid": float(linear_cosmology["DA"]) / 1.01}
    if with_mask:
        arr_p = np.linspace(0.005, 0.3, 40)
        mat_kp = np.random.default_rng(3).uniform(size=(3, 3, xdata.size, arr_p.size)) / arr_p.size
        common.update(with_survey_mask=True, survey_mask_arr_p=arr_p)
    full = Correlator({**common, "multipole": 3, **({"survey_mask_mat_kp": mat_kp} if with_mask else {})})
    measured = Correlator({**common, "multipole": 2, **({"survey_mask_mat_kp": mat_kp[:2]} if with_mask else {})})
    assert measured.c["multipole_model"] == 3 and measured.co.Nl == 3
    for c in (full, measured): c.compute(linear_cosmology)
    bias = make_bias(full)
    np.testing.assert_allclose(np.asarray(measured.get(bias)), np.asarray(full.get(bias))[:2], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(measured.getmarg(bias, ["Bc1"])), np.asarray(full.getmarg(bias, ["Bc1"])).reshape(3, -1)[:2].reshape(1, -1), rtol=1e-12)
    assert Correlator({**_config(xdata=xdata), "multipole": 2, "with_resum": False}, load_engines=False).c["multipole_model"] == 2  # no mixing: no hexadecapole


@pytest.mark.parametrize("output", ["bPk", "bCf"])
def test_resummed_multipoles_do_not_depend_on_the_number_measured(output, linear_cosmology, make_bias):
    # The IR resummation mixes l' = 0, 2, 4 into every l (Q^{ll'}): the resummed P0, P2 must not change with 'multipole' (was -4.4e-3 on P0 at k = 0.2 with multipole = 1).
    xdata = np.array([0.05, 0.12, 0.2, 0.28]) if output == "bPk" else np.array([30., 60., 100., 120.])
    full = Correlator({**_config(output=output, xdata=xdata), "multipole": 3})
    full.compute(linear_cosmology); bias = make_bias(full); ref = np.asarray(full.get(bias))
    for n in (1, 2):
        c = Correlator({**_config(output=output, xdata=xdata), "multipole": n})
        assert c.c["multipole_model"] == 3
        c.compute(linear_cosmology)
        np.testing.assert_allclose(np.asarray(c.get(bias)), ref[:n], rtol=1e-12, atol=1e-12 * np.abs(ref).max())


@pytest.mark.parametrize("basis", ["eth", "eastcoast"])
def test_nnlo_counterterm_with_bias_matches_templates_under_resummation(monkeypatch, basis, linear_cosmology, make_bias):
    # with_bias=True builds the IR correction from Cf[1], which included cnnlo * Cnnlo with Cnnlo never set (garbage from empty); poison empty to make it deterministic.
    import pybird.bird as bird_module
    monkeypatch.setattr(bird_module, "empty", lambda shape, **kw: np.full(shape, np.nan))
    xdata = np.array([0.03, 0.08, 0.15, 0.2])
    config = {**_config(xdata=xdata, eft_basis=basis), "with_nnlo_counterterm": True}
    templates = Correlator(config); templates.compute(linear_cosmology)
    bias = make_bias(templates, **({"cr4": 3., "cr6": -2.} if basis != "eastcoast" else {"ct": 1.5}))
    ref = np.asarray(templates.get(dict(bias)))
    full = Correlator({**config, "with_bias": True}); full.compute({**linear_cosmology, "bias": dict(bias)})
    np.testing.assert_allclose(np.asarray(full.get()), ref, rtol=1e-10, atol=1e-10 * np.abs(ref).max())


@pytest.mark.parametrize("real_space", [False, True])
def test_eth_correlation_function_marginalises_its_linear_parameters(real_space, linear_cosmology, make_bias):
    # eth with bCf output: Bb3, Bb8 and the counterterms are linear and required (they were neither, so silently zero), getmarg = finite differences of get().
    xdata = np.array([30., 60., 100., 120.])
    c = Correlator({**_config(output="bCf", xdata=xdata), "multipole": 1 if real_space else 3, "real_space": real_space})
    expected = ["Bb3", "Bc1", "Bb8"] if real_space else ["Bb3", "Bc1", "Bc2", "Bc3", "Bb8", "Bc4"]
    assert c.gauss_eft_parameters_list == expected
    c.compute(linear_cosmology); bias = make_bias(c, Bb3=0.3, Bc1=0.2); base = np.asarray(c.get(dict(bias))).reshape(-1)
    marg = np.asarray(c.getmarg(dict(bias), expected))
    for i, p in enumerate(expected):
        fd = np.asarray(c.get({**bias, p: bias[p] + 1.})).reshape(-1) - base
        assert np.abs(fd).max() > 0
        np.testing.assert_allclose(marg[i], fd, rtol=1e-9, atol=1e-10 * np.abs(base).max())


def test_fnl_with_bias_matches_templates(linear_cosmology, make_bias):
    """Local fNL: the with_bias evaluation (bias in the cosmology dict) equals the template contraction of get(bias)"""
    cosmo = {**linear_cosmology, "alphain": {"k (h/Mpc)": linear_cosmology["kk"], "alpha": 3e-4 / linear_cosmology["kk"]**2}} # placeholder transfer: fNL term of order the tree level
    config = {**_config(), "with_resum": False, "with_fnl": True, "fnl_shape": ["lo"], "with_bfnl_from_collapse": False}
    out = {}
    for with_bias in (False, True):
        correlator = Correlator(); correlator.set({**config, "with_bias": with_bias})
        bias = make_bias(correlator, Bb3=0.2, Bc1=1., Be1=0.4, fnl_lo=10., db1fnl_lo=0.3, db2fnl_lo=0.)
        if with_bias: correlator.compute({**cosmo, "bias": bias}); out[with_bias] = correlator.get()
        else: correlator.compute(cosmo); out[with_bias] = correlator.get(bias)
    np.testing.assert_allclose(out[True], out[False], rtol=1e-7, atol=1e-7 * np.abs(out[False]).max())


@pytest.mark.parametrize(
    ("with_cf", "multipole", "kmax"),
    [
        (True, 2, 0.25),
        (False, 2, 0.25),
        (False, 3, 0.25),
        (False, 2, 0.50),
    ],
)
def test_ir_resummation_order_is_fixed(with_cf, multipole, kmax):
    common = Common(Nl=multipole, kmax=kmax, with_cf=with_cf)

    assert common.NIR == 16


@pytest.mark.parametrize(
    ("with_bk", "expected_min", "expected_max"),
    [(False, 1e-5, 1.0), (True, 1e-4, 2.0)],
)
def test_symbolic_grid_preserves_two_point_range_and_bk_uv_support(
    with_bk, expected_min, expected_max
):
    config = {
        "z": 0.5,
        "with_bk": with_bk,
        "with_bk_resum": False,
        "with_ap": False,
        "with_bk_ap": False,
        "with_fnl": False,
        "with_quintessence": False,
    }
    cosmology = Cosmo(config).set_cosmo(
        {
            "omega_b": 0.02235,
            "omega_cdm": 0.12,
            "h": 0.675,
            "ln10^{10}A_s": 3.044,
            "n_s": 0.965,
        },
        module="Symbolic",
    )

    assert cosmology["kk"][0] == pytest.approx(expected_min)
    assert cosmology["kk"][-1] == pytest.approx(expected_max)


def test_ap_quadrature_is_configurable_and_defaults_to_four_nodes():
    default = Correlator({"output": "bPk"}, load_engines=False)
    configured = Correlator(
        {
            "output": "bPk",
            "with_ap": True,
            "H_fid": 1.0,
            "D_fid": 1.0,
            "ap_n_GL": 12,
        },
        load_engines=False,
    )

    assert default.c["ap_n_GL"] == 4
    assert configured.c["ap_n_GL"] == 12


def test_survey_window_sets_internal_kmax_from_window_support():
    arr_p = np.array([0.01, 0.25, 0.5])
    correlator = Correlator(
        {
            "output": "bPk",
            "with_survey_mask": True,
            "survey_mask_arr_p": arr_p,
            "survey_mask_mat_kp": np.zeros((1, 1, 1, arr_p.size)),
        },
        load_engines=False,
    )

    assert correlator.c["kmax"] == pytest.approx(0.51)


def test_cf_output_loads_pk_engines():
    correlator = Correlator(
        {"output": "bCf", "eft_basis": "eftoflss", "with_resum": False}
    )

    assert correlator.c["with_pk"] is True
    assert correlator.c["with_cf"] is True
    assert hasattr(correlator, "nonlinear")
    assert hasattr(correlator, "projection")


def test_cf_resummation_uses_only_requested_multipoles():
    class PassthroughFFT:
        def Coef(self, _x, values, extrap=None):
            return values

    resum = Resum.__new__(Resum)
    resum.co = type("Common", (), {"Nl": 2, "k": np.arange(4)})()
    resum.Cfft = PassthroughFFT()
    resum.dampPs = np.ones((3, 4))
    resum.sPow = np.ones((4, 5))
    resum.Ml = np.ones((2, 4))
    resum.dampCf = np.ones(5)

    result = resum.Ps2Cf(np.ones((2, 1, 4)))

    assert result.shape == (2, 1, 5)
