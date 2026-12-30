"""Labelled legs in the bispectrum binning: the quadrupole of each physical leg against direct labelled quadrature, requested subsets and orders, cached operators."""
from types import SimpleNamespace
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pybird.bk_common import bk_Common, restore_legendre_symmetries
from pybird.bk_projection import bk_Projection
from pybird.bk_treelevel import bk_TreeLevel
from pybird.correlator import Correlator


MULTIPOLES = [{'l': 0, 'mu_i': 1}] + [{'l': 2, 'mu_i': i} for i in (1, 2, 3)]
CENTRES = np.array([[.05, .05, .08], [.05, .05, .06], [.05, .06, .05]])


@pytest.mark.parametrize('projection', [None, 'with_bk_binning', 'with_bk_survey_mask',
                                      'with_bk_tripoSH', 'with_bk_ap', 'with_bk_sh'])
def test_stochastic_grid_selection(projection):
    flags = dict.fromkeys(['with_bk_binning', 'with_bk_survey_mask', 'with_bk_tripoSH',
                          'with_bk_ap', 'with_bk_sh', 'linear_ap_tree'], False)
    if projection is not None: flags[projection] = True
    common = SimpleNamespace(**flags, k123_eff=CENTRES, _k123=CENTRES[:, :2],
                             _k123_low=CENTRES[:, :1], km=.7, kr=.25, nd=2.e-4, bk_multipole=MULTIPOLES)
    tree = bk_TreeLevel(with_ap=False, co=common)
    expected = common.k123_eff if projection is None else common._k123
    assert tree.k123_stoch is expected


def make_projection(multipoles=MULTIPOLES, **kwargs):
    common = bk_Common(
        with_bk=True, with_bk_binning=True, bk_multipole=multipoles,
        k123_cen=CENTRES, k123_eff=CENTRES,
        bk_kmin=.02, bk_kmax=.12, bk_dk=.02,
        bk_loop_spline_method='linear',
    )
    return bk_Projection(k123_cen=CENTRES, dk=.01, co=common, **kwargs)


def labelled_template(k, multipoles):
    # Arbitrary extra template dimensions exercise the PNG layout as well.
    values = np.array([
        np.sum(k, axis=0) if m['l'] == 0 else k[m['mu_i'] - 1]
        for m in multipoles
    ])
    return values[:, None, None, :] * np.arange(1., 7.).reshape(1, 2, 3, 1)


@pytest.mark.parametrize('multipoles', [MULTIPOLES, [MULTIPOLES[3]], [MULTIPOLES[2], MULTIPOLES[0]]])
def test_labelled_quadrature_keeps_requested_order_and_subset(multipoles):
    p = make_projection(multipoles)
    expected = p._binning_k123(
        lambda k: labelled_template(k, multipoles), k123_input=p.k123_3d_unsorted,
    )
    ordered = lambda k: labelled_template(k, p.co.bk_multipole)
    labelled = restore_legendre_symmetries(ordered, p.co.bk_multipole, multipoles)
    actual = p._binning_k123(
        labelled, k123_input=p.k123_3d_unsorted,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize('cached', [False, True])
def test_binning_pipeline_restores_labels_for_gaussian_and_png(cached, tmp_path, monkeypatch):
    monkeypatch.setattr('pybird.bk_projection._get_path_cache', lambda: str(tmp_path))
    requested = [MULTIPOLES[2], MULTIPOLES[0]]
    p = make_projection(requested, precompute_low_grid_binning=cached)
    p.co.set_bk_diagrams(with_bk_tree_level=True, with_fnl=True)  # as the stub bird below
    values = labelled_template(p.co._k123_low, p.co.bk_multipole)
    spline = p.co.get_spline_3d(values)
    # Independent reference: for each original leg, sum its sorted-rank
    # contributions over the original labelled nodes.
    raw = spline(p.k123_3d)
    ranks = np.argsort(np.argsort(p.k123_3d_unsorted, axis=0), axis=0) + 1
    ref = []
    for m in requested:
        if m['l'] == 0:
            ref.append(raw[1])  # internal order starts with the requested list
        else:
            v = np.zeros_like(raw[0])
            for idx, internal in enumerate(p.co.bk_multipole):
                if internal['l'] == 2:
                    v += raw[idx] * (ranks[m['mu_i']-1] == internal['mu_i'])
            ref.append(v)
    expected = p._binning_k123(lambda k: np.array(ref))
    bird = SimpleNamespace(
        tree_level=True, with_fnl=True, with_bk_nnlo=False,
        B211=values.copy(), Bstoch1=values.copy(), Bstoch2=values.copy(),
        B211fnl=values.copy(),
    )
    p.binning(bird)
    for name in ('B211', 'Bstoch1', 'Bstoch2'):
        np.testing.assert_allclose(getattr(bird, name), expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(bird.B211fnl, expected, rtol=1e-12, atol=1e-14)


def test_cache_distinguishes_leg_selection_and_reloads_partitions(tmp_path, monkeypatch):
    monkeypatch.setattr('pybird.bk_projection._get_path_cache', lambda: str(tmp_path))
    first = make_projection([MULTIPOLES[1]], precompute_low_grid_binning=True)
    make_projection([MULTIPOLES[2]], precompute_low_grid_binning=True)
    assert len(list(tmp_path.glob('Mbisp_grid_to_bin_*.h5'))) == 2
    monkeypatch.setattr(bk_Common, 'get_spline_basis', lambda *a, **k: pytest.fail('must reuse cache'))
    repeated = make_projection([MULTIPOLES[1]], precompute_low_grid_binning=True)
    np.testing.assert_array_equal(first.mat_binning_k123_low, repeated.mat_binning_k123_low)
    for (s1, b1, m1), (s2, b2, m2) in zip(*(p.mat_binning_k123[p.co._k123_low.shape[-1]] for p in (first, repeated))):
        np.testing.assert_array_equal(s1, s2); np.testing.assert_array_equal(b1, b2); np.testing.assert_array_equal(m1, m2)


def test_physical_tree_isosceles_bin_has_equal_leg_quadrupoles():
    p = make_projection()
    tree = bk_TreeLevel(with_ap=False, co=p.co)
    spectrum = lambda k: 1.e4 / (1. + 20.*k)
    analytic = lambda k: tree.getB211_analytic(k, spectrum)
    expected = p._binning_k123(analytic, k123_input=p.k123_3d_unsorted)
    labelled = restore_legendre_symmetries(analytic, p.co.bk_multipole)
    actual = p._binning_k123(labelled, k123_input=p.k123_3d_unsorted)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(actual[1, :, 1], actual[2, :, 1], rtol=1e-12, atol=1e-6)


def test_triposh_labelled_interpolator_matches_the_sorted_spline_with_relabelled_legs():
    k12 = np.array([[.04, .06], [.05, .07]])
    common = bk_Common(
        with_bk=True, with_bk_tripoSH=True,
        bk_multipole=MULTIPOLES, k12_cen=k12,
        tripoSH_multipole=[{'l1': 1, 'l2': 1, 'L': 2}],
        bk_kmin=.02, bk_kmax=.10, bk_dk=.02,
    )
    projection = bk_Projection(k12_cen=k12, keff_def='k1-k2', co=common)
    common.set_bk_diagrams(with_bk_tree_level=True, with_fnl=True)  # as the stub bird below
    values = labelled_template(common._k123, common.bk_multipole)[:, :1, 0, :]

    ordered = common.get_spline_3d(values)
    k_unsorted = np.asarray(projection.k123_for_tSH_unsorted)
    k_sorted = np.sort(k_unsorted, axis=0)
    raw = ordered(k_sorted)
    ranks = np.argsort(np.argsort(k_unsorted, axis=0), axis=0) + 1
    relabelled = np.empty_like(raw) # the quadrupole along each physical leg: the sorted spline taken at that leg's rank
    relabelled[0] = raw[0]
    template = np.arange(raw.shape[1])[None, :, None]
    point = np.arange(raw.shape[-1])[None, None, :]
    relabelled[1:] = raw[ranks[:, None, :], template, point]
    expected = projection._tripoSH(lambda _: relabelled)

    labelled = common.get_spline_3d_legendre(
        values, output_multipoles=common.bk_multipole,
    )
    actual = projection._tripoSH(labelled)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)

    png_values = values[:, :1, None, :] * np.arange(1., 41.).reshape(1, 2, 20, 1)
    png_labelled = common.get_spline_3d_legendre(
        png_values, output_multipoles=common.bk_multipole,
    )
    expected_png = projection._tripoSH(png_labelled)
    assert expected_png.shape == (1, 2, 20, k12.shape[1])
    bird = SimpleNamespace(
        tree_level=True, with_fnl=True, with_bk_nnlo=False,
        fnl_shape=['local', 'equilateral'],
        B211=values.copy(), Bstoch1=values.copy(), Bstoch2=values.copy(),
        B211fnl=png_values,
    )
    projection.tripoSH(bird)
    np.testing.assert_allclose(bird.B211fnl, expected_png, rtol=1e-14, atol=1e-14)


@pytest.mark.slow
def test_requested_quadrupole_output_and_marginalisation(linear_cosmology, make_bias):
    config = dict(output='bBk', z=.57, k123=CENTRES, bk_binsize=.01,
                  with_bk_tree_level=True, with_bk_resum=False, with_bk_binning=True,
                  bk_kmin=.02, bk_kmax=.12)
    full = Correlator(dict(config, bk_multipole=MULTIPOLES))
    full.compute(linear_cosmology)
    expected = full.get(make_bias(full))[[3, 0]]
    subset = Correlator(dict(config, bk_multipole=[MULTIPOLES[3], MULTIPOLES[0]]))
    subset.compute(linear_cosmology)
    bias = make_bias(subset)
    actual = subset.get(bias)
    assert actual.shape == (2, CENTRES.shape[1])
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-5)
    step = 1.e-4
    finite_diff = (subset.get(dict(bias, Be1=step)) - subset.get(dict(bias, Be1=-step))) / (2*step)
    np.testing.assert_allclose(subset.getmarg(bias, ['Be1'])[0], finite_diff.ravel(), rtol=1e-7, atol=1e-3)


def test_loop_paths_include_internal_legs_and_validate_explicit_paths():
    config = dict(output='bBk', k123=CENTRES, with_bk_binning=True,
                  bk_multipole=[MULTIPOLES[3]], bk_resum_method='iso') # 'aniso' adds the monopole
    c = Correlator(config, load_engines=False)
    assert [m['mu_i'] for m in c.co.bk_multipole] == [3, 1, 2]
    assert len(c.c['bk_loop_matrix_path']) == 3
    assert [m['mu_i'] for m in c.c['bk_multipole']] == [3]
    for leg, path in zip((3, 1, 2), c.c['bk_loop_matrix_path']):
        assert f'l2mu{leg}_' in path
    with pytest.raises(ValueError, match='all internal Legendre components'):
        Correlator(dict(config, bk_loop_matrix_path=['only_mu3.h5']), load_engines=False)


def test_unbinned_subset_can_infer_effective_triangles():
    c = Correlator(dict(output='bBk', z=.57, k123=CENTRES, bk_binsize=.01,
                        bk_multipole=[MULTIPOLES[3]], with_bk_tree_level=True,
                        with_bk_resum=False))
    assert c.co.Nl_bk == 1


@pytest.mark.slow
@pytest.mark.jax
def test_binning_leg_gather_and_cached_operator_are_jax_differentiable(tmp_path, child_env):
    for dependency in ('jax', 'equinox', 'interpax'):
        pytest.importorskip(dependency)
    # Backend selection reloads PyBird globals, so isolate it from NumPy tests.
    code = r'''
import sys
import numpy as np
from types import SimpleNamespace
from pybird.config import set_jax_enabled
set_jax_enabled(True)
import jax
import jax.numpy as jnp
from pybird.bk_common import bk_Common, get_xyz_k123
import pybird.bk_projection as projection
projection._get_path_cache = lambda: sys.argv[1]
k = np.array([[.05], [.05], [.06]])
co = bk_Common(with_bk=True, with_bk_binning=True, k123_cen=k,
               bk_multipole=[{'l': 2, 'mu_i': 1}], bk_loop_spline_method='linear', with_bk_tree_level=True)  # as the stub bird below
co.xyz_low, co._k123_low, co.p123_low = get_xyz_k123(*co.grid_params_low[:3], (np.linspace(0., 1., 4),)*3, co.grid_params_low[-1], nudge=True)
p = projection.bk_Projection(k123_cen=k, dk=.01, co=co, precompute_low_grid_binning=True)
values = co._k123_low[:, None, :]
def predict(amplitude, cached):
    if cached:
        b = SimpleNamespace(tree_level=True, with_fnl=False, with_bk_nnlo=False,
                            B211=amplitude*values, Bstoch1=amplitude*values, Bstoch2=amplitude*values)
        p.binning(b)
        return b.B211
    return p._binning_k123(co.get_spline_3d_legendre(amplitude*values),
                           k123_input=p.k123_3d_unsorted)
direct = jax.jit(lambda a: predict(a, False))
cached = jax.jit(lambda a: predict(a, True))
np.testing.assert_allclose(direct(1.), cached(1.), rtol=1e-12, atol=1e-14)
np.testing.assert_allclose(jax.jacfwd(direct)(1.), direct(1.), rtol=1e-12, atol=1e-14)
np.testing.assert_allclose(jax.jacfwd(cached)(1.), direct(1.), rtol=1e-12, atol=1e-14)
'''
    result = subprocess.run([sys.executable, '-c', code, str(tmp_path)], cwd=Path(__file__).resolve().parents[1],
                            env=child_env(JAX_PLATFORMS='cpu'), capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_clear_cache_removes_operators_by_last_use(tmp_path):
    import os, time
    from pybird.utils import clear_cache
    old, new, other = (tmp_path / n for n in ('Mbisp_grid_to_bin_a.h5', 'Mbisp_grid_to_tSH_b.h5', 'Mbisp_kspline_compressed.h5'))
    for f in (old, new, other): f.write_bytes(b'x' * 10)
    os.utime(old, (time.time() - 40 * 86400,) * 2)
    assert clear_cache(days=30, dry_run=True, path=tmp_path)[0] == [old] and old.exists()
    assert clear_cache(days=30, path=tmp_path) == ([old], 10) and not old.exists()
    assert clear_cache(path=tmp_path)[0] == [new] and other.exists() # loop matrices are kept
