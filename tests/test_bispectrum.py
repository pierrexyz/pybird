"""Bispectrum model: tree and PNG templates, matter against galaxy EFT parameters and getmarg, stochastic terms, active diagrams, the IR resummation set-up,
the binned tree and PNG bispectra against the reference, the side ordering of the triangles and tied legs."""

import numpy as np
import pytest

from pybird.bk_common import bk_Common
from pybird.bk_treelevel import bk_TreeLevel
from pybird.correlator import Correlator
from pybird.cosmo import get_smooth_wiggle_gauss


K123 = np.array([[0.05, 0.06, 0.08], [0.05, 0.08, 0.10], [0.06, 0.10, 0.12]]) # conftest.BK_TRIANGLES, the default of tree_config


@pytest.mark.slow
@pytest.mark.parametrize('basis', ['legendre', 'sh', 'tripoSH'])
@pytest.mark.parametrize('binning', [False, True])
def test_multiple_png_shapes_match_separate_runs(basis, binning, linear_cosmology, make_bias, tree_config):
    """PNG shape and multipole axes must stay distinct throughout projection."""
    config = tree_config(
        bk_basis=basis, with_bk_binning=binning, with_fnl=True,
        bk_multipole=[{'l': 0, 'mu_i': 1}, {'l': 2, 'mu_i': 1}],
        bk_sh_multipole=[{'l': 0, 'm': 0}, {'l': 2, 'm': 0},
                         {'l': 2, 'm': 1}, {'l': 2, 'm': 2}],
        bk_tripoSH_multipole=[{'l1': 0, 'l2': 0, 'L': 0}, {'l1': 2, 'l2': 0, 'L': 2}],
        k12=np.array([[.04, .06], [.05, .07]]), bk_kmin=.02, bk_kmax=.14,
        with_bk_ap=True, with_bk_ap_method='tree:integral loop:linear' if binning else 'linear',
        H_fid=float(linear_cosmology['H'])*1.01, D_fid=float(linear_cosmology['DA'])/.99,
    )
    cosmo = dict(linear_cosmology)
    cosmo['alphain'] = {'k (h/Mpc)': cosmo['kk'], 'alpha': 1000*cosmo['kk']**2}
    shapes = ['eq', 'lo']
    combined = Correlator(dict(config, fnl_shape=shapes))
    combined.compute(cosmo)
    bias = make_bias(combined)
    base = combined.get(bias).copy()
    contributions = []
    for j, shape in enumerate(shapes):
        single = Correlator(dict(config, fnl_shape=[shape]))
        single.compute(cosmo)
        assert combined.bird.B211fnl.shape == (base.shape[0], 2, 20, base.shape[-1])
        np.testing.assert_allclose(combined.bird.B211fnl[:, j], single.bird.B211fnl[:, 0], rtol=1.e-12)
        zero = single.get(make_bias(single)).copy()
        contributions.append(single.get(make_bias(single, **{'fnl_'+shape: j+1.})) - zero)
    actual = combined.get(dict(bias, fnl_eq=1., fnl_lo=2.))
    np.testing.assert_allclose(actual-base, sum(contributions), rtol=1.e-8, atol=1.e-5)


def test_real_space_tree_matches_zero_growth(linear_cosmology, make_bias, tree_config):
    real = Correlator(tree_config(real_space=True, bk_multipole=[{'l': 2, 'mu_i': 1}]))
    reference = Correlator(tree_config())
    real.compute(linear_cosmology)
    reference.compute({**linear_cosmology, 'f': 0.})
    bias = make_bias(real)
    actual = np.asarray(real.get(bias))
    assert actual.shape[0] == 1
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, reference.get(bias))


@pytest.mark.parametrize('output', ['mBk', 'mPk,mBk'])
@pytest.mark.parametrize('real_space', [False, True])
@pytest.mark.parametrize('tree_level', [False, True])
@pytest.mark.parametrize('nnlo', [False, True])
def test_matter_bispectrum_relevant_eft_parameters(output, real_space, tree_level, nnlo, tree_config):
    if tree_level and nnlo:
        with pytest.raises(ValueError, match='with_bk_nnlo'):
            Correlator(tree_config(output=output, real_space=real_space, with_bk_tree_level=True, with_bk_nnlo=True), load_engines=False)
        return
    correlator = Correlator(tree_config(
        output=output, real_space=real_space, with_bk_tree_level=tree_level,
        with_bk_nnlo=nnlo), load_engines=False)
    expected = [] if tree_level else [
        f'Bc{i}' for i in ([1, 5, 6, 7, 8] if real_space else range(1, 15))]
    if nnlo and not real_space:
        expected += ['Bnnlo1', 'Bnnlo2']
    if 'mPk' in output:
        for i in ([1] if real_space else range(1, 5)):
            if f'Bc{i}' not in expected:
                expected.append(f'Bc{i}')
    assert correlator.eft_parameters_list == expected
    assert correlator.gauss_eft_parameters_list == expected
    # The advertised minimal dictionary is sufficient for bias validation.
    correlator.cosmo = {'bias': None}
    correlator._Correlator__is_bias_conflict(dict.fromkeys(expected, 0.))


@pytest.mark.parametrize('merged', [True, False])
@pytest.mark.parametrize('output', ['mBk', 'mPk,mBk'])
def test_matter_bispectrum_getmarg_matches_finite_differences(merged, output, linear_cosmology, tree_config):
    """getmarg for matter applies the matter bias values (Bb1 = Bb2 = Bb3 = Bb4 = 1, others 0) as get() does (merged rows were 55-147% off, unmerged raised KeyError)."""
    c = Correlator(tree_config(output=output, with_bk_tree_level=False, bk_merge_templates=merged, multipole=2, with_resum=False))
    c.compute(linear_cosmology)
    names = list(c.gauss_eft_parameters_list); b = {p: 0.1 * (i + 1) for i, p in enumerate(names)}
    g0 = np.asarray(c.get({p: 0. for p in names}, concatenated=True))
    fd = np.stack([np.asarray(c.get({q: float(q == p) for q in names}, concatenated=True)) - g0 for p in names])
    G = np.asarray(c.getmarg(dict(b), names))
    np.testing.assert_allclose(G, fd, rtol=0, atol=1e-10 * np.abs(fd).max())


def test_matter_real_space_excluded_counterterms_vanish(linear_cosmology, tree_config):
    correlator = Correlator(tree_config(output='mBk', real_space=True))
    correlator.compute(linear_cosmology)
    for parameter in [f'Bc{i}' for i in [2, 3, 4, 9, 10, 11, 12, 13, 14]]:
        correlator._Correlator__is_bias_conflict({parameter: 1.})
        correlator.bird.setBias(correlator.bias)
        for block in ['bctr1', 'bctr2']:
            np.testing.assert_array_equal(getattr(correlator.bird, block), 0.)


def test_bispectrum_resummation_uses_gaussian_smoothing_by_default(tree_config):
    default = Correlator(
        tree_config(with_bk_resum=True), load_engines=False
    )
    dst = Correlator(
        tree_config(with_bk_resum=True, bk_resum_smoothing="dst"),
        load_engines=False,
    )

    assert default.c["bk_resum_smoothing"] == "gaussian"
    assert dst.c["bk_resum_smoothing"] == "dst"


def test_gaussian_smoothing_loads_packaged_reference_from_any_directory(
    tmp_path, monkeypatch, linear_cosmology
):
    monkeypatch.chdir(tmp_path)

    k, pk, pnw, pw = get_smooth_wiggle_gauss(
        linear_cosmology["kk"], linear_cosmology["pk_lin"]
    )

    np.testing.assert_array_equal(k, linear_cosmology["kk"])
    np.testing.assert_array_equal(pk, linear_cosmology["pk_lin"])
    np.testing.assert_allclose(pnw + pw, pk, rtol=2e-14, atol=0.)
    assert np.all(np.isfinite(pnw))
    assert np.all(pnw > 0.)


def test_bispectrum_diagrams_follow_the_options():
    k123 = np.array([[.05], [.06], [.07]])
    co = bk_Common(with_bk=True, k123_cen=k123, with_fnl=True, with_bk_nnlo=True)
    assert {"B211", "B211fnl", "Bstoch1", "B222", "Bnnlo1", "Bnnlo2"} <= set(co.bk_diagrams)
    assert "B211" not in co.bk_diagrams_linear  # exact on its angular grid
    linear = bk_Common(with_bk=True, k123_cen=k123, with_fnl=True, with_bk_ap=True, with_bk_ap_method='linear')
    assert "B211fnl" in linear.bk_diagrams_linear  # unless the tree level takes the linear AP
    assert bk_Common(with_bk=True, k123_cen=k123, with_bk_tree_level=True).bk_diagrams == ["B211", "Bstoch1", "Bstoch2"]


def test_tree_bispectrum_without_binning_uses_requested_triangles(
    linear_cosmology, make_bias, tree_config
):
    correlator = Correlator(tree_config())
    correlator.compute(linear_cosmology)
    prediction = np.asarray(correlator.get(make_bias(correlator)))

    assert prediction.shape == (1, K123.shape[1])
    assert np.all(np.isfinite(prediction))


def test_standalone_bispectrum_can_enable_resummation(linear_cosmology, make_bias, tree_config):
    correlator = Correlator(tree_config(with_bk_resum=True))
    correlator.compute(linear_cosmology)
    prediction = np.asarray(correlator.get(make_bias(correlator)))

    assert prediction.shape == (1, K123.shape[1])
    assert np.all(np.isfinite(prediction))
    np.testing.assert_allclose(
        correlator.cosmo["Pnw"] + correlator.cosmo["Pw"],
        correlator.cosmo["pk_lin"],
    )


def test_matter_bispectrum_disables_all_stochastic_terms(linear_cosmology, tree_config):
    correlator = Correlator(
        tree_config(output="mBk", multipole=0, with_stoch=True)
    )
    correlator.compute(linear_cosmology)
    bias = {name: 0.0 for name in correlator.eft_parameters_list}
    bias.update({"Bd1": 1.0, "Bd2": 2.0, "Bd3": 3.0})
    bias.update({"Be%s" % (i + 1): i + 1.0 for i in range(12)})
    prediction = np.asarray(correlator.get(bias))

    assert correlator.c["with_stoch"] is False
    assert prediction.shape == (1, K123.shape[1])
    assert np.all(np.isfinite(prediction))
    assert all(correlator.bias[p] == 0.0 for p in bias if p.startswith(("Bd", "Be")))


def test_stochastic_terms_use_requested_triangles_without_binning():
    common = bk_Common(with_bk=True, k123_cen=K123, k123_eff=K123)
    tree = bk_TreeLevel(with_ap=False, co=common)
    low_grid_size = common._k123_low.shape[-1]
    bird = type(
        "Bird",
        (),
        {
            "P1": np.ones(low_grid_size),
            "P2": np.ones(low_grid_size),
            "P3": np.ones(low_grid_size),
            "iPBloop": staticmethod(lambda k: 2.0 * np.ones_like(k)),
        },
    )()

    tree.makeBstoch2(*K123, bird)

    assert bird.Bstoch2.shape == (1, 32, K123.shape[1])


def test_line_of_sight_bk_stochastic_uses_kr():
    config = dict(with_bk=True, k123_cen=K123, k123_eff=K123, km=0.7,
                  bk_multipole=[{"l": 0, "mu_i": 1}, {"l": 2, "mu_i": 3}])
    reference = bk_TreeLevel(with_ap=False, co=bk_Common(**config, kr=0.7))
    theory = bk_TreeLevel(with_ap=False, co=bk_Common(**config, kr=0.25))
    factor = (0.7 / 0.25)**2

    np.testing.assert_allclose(theory.Mstoch1[:, :2], reference.Mstoch1[:, :2])
    np.testing.assert_allclose(theory.Mstoch1[:, 2], factor * reference.Mstoch1[:, 2])
    for rows in (slice(8, 16), slice(24, 32)):
        np.testing.assert_allclose(theory.Mstoch2[:, :, rows], factor * reference.Mstoch2[:, :, rows])
    for rows in (slice(0, 8), slice(16, 24)):
        np.testing.assert_allclose(theory.Mstoch2[:, :, rows], reference.Mstoch2[:, :, rows])


def test_combined_power_spectrum_and_tree_bispectrum_output(
    linear_cosmology, make_bias, tree_config
):
    xdata = np.array([0.05, 0.10])
    correlator = Correlator(
        tree_config(output="bPk,bBk", xdata=xdata, with_resum=False)
    )
    correlator.compute(linear_cosmology)
    power_spectrum, bispectrum = correlator.get(make_bias(correlator))

    assert np.asarray(power_spectrum).shape == (2, xdata.size)
    assert np.asarray(bispectrum).shape == (1, K123.shape[1])
    assert np.all(np.isfinite(power_spectrum))
    assert np.all(np.isfinite(bispectrum))


@pytest.mark.slow
def test_binned_tree_bispectrum_matches_the_reference(
    cosmological_parameters, reference_data, make_bias, tree_config
):
    reference = reference_data["reference"]["bBk"]
    correlator = Correlator(tree_config(with_bk_binning=True))
    correlator.compute(cosmological_parameters, cosmo_module="Symbolic")
    prediction = np.asarray(correlator.get(make_bias(correlator)))

    np.testing.assert_allclose(
        prediction[0], reference["l0"], rtol=2e-10, atol=1e-7
    )


@pytest.mark.slow
@pytest.mark.parametrize("shape", ["lo", "eq", "or"])
def test_binned_primordial_bispectrum_is_projected_to_observed_triangles(
    shape, cosmological_parameters, make_bias, tree_config
):
    correlator = Correlator(
        tree_config(
            with_bk_binning=True,
            with_fnl=True,
            fnl_shape=[shape],
            bk_kmin=0.02,
            bk_kmax=0.12,
            bk_binsize=0.02,
        )
    )
    correlator.compute(cosmological_parameters, cosmo_module="Symbolic")
    prediction = np.asarray(
        correlator.get(make_bias(correlator, **{f"fnl_{shape}": 1.0}))
    )

    assert correlator.bird.B211fnl.shape == (1, 1, 20, K123.shape[1])
    assert prediction.shape == (1, K123.shape[1])
    assert np.all(np.isfinite(prediction))


@pytest.mark.parametrize("basis", ["eftoflss", "westcoast", "eastcoast"])
def test_bispectrum_rejects_legacy_eft_bases(basis, tree_config):
    with pytest.raises(ValueError, match="Bispectrum outputs require.*eth"):
        Correlator(tree_config(eft_basis=basis), load_engines=False)


def test_tree_level_ignores_k2_stochastic_terms(linear_cosmology, make_bias):
    # Only the k^0 stochastic terms (Bd1; Be1, Be5) enter at tree level, in get() and getmarg() alike.
    k = np.array([[.04, .05], [.05, .06], [.07, .08]])
    c = Correlator({'output': 'bPk,bBk', 'xdata': np.array([.03, .08]), 'with_bk_tree_level': True, 'with_bk_resum': False,
                    'with_bk_binning': False, 'bk_dk_intern': .03, 'k123': k,
                    'bk_multipole': [{'l': 0, 'mu_i': 1}, {'l': 2, 'mu_i': 3}]})
    c.compute(linear_cosmology)
    bias = make_bias(c)
    bk = lambda b: np.asarray(c.get(b, concatenated=False)[1])
    base = bk(bias)
    for name in ['Bd2', 'Bd3', 'Be2', 'Be3', 'Be4', 'Be7', 'Be12']:
        np.testing.assert_array_equal(bk({**bias, name: 1.}), base)
    for name in ['Bd1', 'Be1', 'Be5']:
        assert not np.allclose(bk({**bias, name: 1.}), base)
    np.testing.assert_array_equal(np.asarray(c.getmarg(bias, ['Be2']))[0, -base.size:], 0.)  # Be2 only through the power spectrum


def test_bispectrum_resummation_with_clustering_quintessence(linear_cosmology):
    # The BAO filters of the bispectrum resummation take no Bird: G1 must be passed explicitly.
    c = Correlator({'output': 'bBk', 'with_bk_tree_level': True, 'with_bk_resum': True, 'with_quintessence': True,
                    'with_bk_binning': False, 'bk_dk_intern': .03, 'k123': np.array([[.05, .06], [.06, .07], [.07, .08]])})
    c.compute({**linear_cosmology, 'w0_fld': -0.9})
    G1 = c.cosmo['G1']
    assert G1 != 1.
    expected = c.resum.BAOFilters(c.cosmo['kk'], c.cosmo['pk_lin'] * G1**2, G1=1.)
    np.testing.assert_allclose([c.cosmo['Sigma2'], c.cosmo['deltaSigma2']], expected, rtol=1e-12)


@pytest.mark.parametrize('kw', [dict(with_bk_tree_level=True), dict(with_bk_tree_level=False), dict(with_bk_tree_level=True, with_bk_ap=True, with_ap=True, ap_fid=True)])
def test_isosceles_quadrupoles_are_symmetric_in_the_tied_legs(kw, linear_cosmology, make_bias, tree_config):
    """At k1 = k2 (k2 = k3) the bispectrum is symmetric in the two legs, so Q1 = Q2 (Q2 = Q3): the effective sides are snapped and the quadrupoles averaged
    (without it: 1e-3 of the local |Q| from the angular quadrature and the k1 = k2 face of the grid, and Q1 <-> Q2 swapped between backends by +-1 ulp in k_eff)."""
    ks = np.arange(0.03, 0.17, 0.02); K = np.array([(a, b, c) for a in ks for b in ks for c in ks if a <= b <= c and c <= a + b + 1e-9]).T
    if kw.pop('ap_fid', False): kw.update(H_fid=float(linear_cosmology['H']) * 1.01, D_fid=float(linear_cosmology['DA']) / 1.01)
    c = Correlator(tree_config(k123=K, bk_binsize=0.02, with_bk_resum=True, bk_multipole=[{'l': 0, 'mu_i': 1}] + [{'l': 2, 'mu_i': i} for i in (1, 2, 3)], **kw))
    c.compute(linear_cosmology); B = np.asarray(c.get(make_bias(c, Bb3=0.3, Be1=0.4, Be5=0.2)))
    e = np.asarray(c.co.k123_eff); t12, t23 = K[0] == K[1], K[1] == K[2]
    np.testing.assert_array_equal(e[0, t12], e[1, t12]); np.testing.assert_array_equal(e[1, t23], e[2, t23])
    np.testing.assert_allclose(B[1, t12], B[2, t12], rtol=1e-13, atol=0); np.testing.assert_allclose(B[2, t23], B[3, t23], rtol=1e-13, atol=0)
    assert np.abs(B[1, ~t12] - B[2, ~t12]).max() > 1e-3 * np.abs(B[1:]).max() # elsewhere the legs differ


@pytest.mark.parametrize('key', ['k123', 'k123_eff'])
def test_unsorted_triangles_are_refused_without_the_labelled_spline(key, tree_config):
    """without AP, smearing, aniso damping, binning or window, the loops come out in the sorted labels while the tree takes the given legs
    (descending 'Q1' against ascending Q3: 46% at one loop): unsorted triangles with quadrupoles are refused there"""
    K, Q1 = K123.copy(), [{'l': 0, 'mu_i': 1}, {'l': 2, 'mu_i': 1}]
    loop = dict(with_bk_tree_level=False, bk_multipole=Q1)
    Correlator(tree_config(**{key: K}, **loop), load_engines=False)
    K[:, 1] = K[::-1, 1]
    Correlator(tree_config(**{key: K}, **dict(loop, bk_multipole=Q1[:1])), load_engines=False) # monopole only: no labels
    Correlator(tree_config(**{key: K}, bk_multipole=Q1), load_engines=False) # tree level: every template at the given legs
    with pytest.raises(ValueError, match='ascending'): Correlator(tree_config(**{key: K}, **loop), load_engines=False)


def test_descending_triangles_take_their_labels_on_the_labelled_path(linear_cosmology, make_bias, tree_config):
    """with the labelled spline (here the aniso damping), descending input is consistent at one loop: Q1 (desc) = Q3 (asc), Q3 (desc) = Q1 (asc), up to the
    orientation quadrature of the tree, which is not symmetric under leg permutations (<= 6e-4 per multipole, also at tree level)"""
    ALLM = [{'l': 0, 'mu_i': 1}] + [{'l': 2, 'mu_i': i} for i in (1, 2, 3)]
    out = []
    for K in (K123, K123[::-1]):
        c = Correlator(tree_config(k123=K, with_bk_tree_level=False, with_bk_resum=True, bk_multipole=ALLM)); c.compute(linear_cosmology)
        out.append(np.asarray(c.get(make_bias(c, Bb3=0.3, Bc1=0.2, Be1=0.4))))
    np.testing.assert_array_less(np.abs(out[1][[0, 3, 2, 1]] - out[0]).max(axis=1), 2e-3 * np.abs(out[0]).max(axis=1))
