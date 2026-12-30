"""Internal bispectrum grids (bk_common.py): node laws and kink-free coordinates, the cubic splines and interpolation matrices, selection before interpolation, the cached binning operators."""
import warnings
from itertools import permutations

import numpy as np
import pytest

from pybird.bk_common import bk_Common, k123_to_xyz, xyz_to_k123
from pybird.bk_projection import bk_Projection
from pybird.correlator import Correlator
from pybird.bk_common import AP_MULTIPOLES, restore_legendre_symmetries
from pybird.bk_harmonics import SH_MULTIPOLES, sh_permutation_matrix


K123 = np.array([[0.05, 0.06, 0.08], [0.05, 0.08, 0.10], [0.06, 0.10, 0.12]]) # conftest.BK_TRIANGLES, the default of tree_config


def test_pair_spline_mirrors_partner_multipoles():
    """B_l1l2L(k2, k1) = B_l2l1L(k1, k2): the k1 > k2 half comes from the partner, the diagonal keeps each multipole's own value"""
    common = bk_Common(with_bk=True, with_bk_tripoSH=True, k12_cen=np.array([[0.05], [0.06]]), bk_kmin=0.01, bk_kmax=0.11)
    k1, k2 = common._k12
    values = np.stack([np.sin(40. * k1) + k2, np.cos(30. * k2) * k1, k1 * k2]) # 202, its partner 022, symmetric 000
    spline = common.get_spline_2d(values, partner=[1, 0, 2])
    np.testing.assert_allclose(spline(common._k12), values, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(spline(common._k12[::-1]), np.where(k1 == k2, values, values[[1, 0, 2]]), rtol=1e-12, atol=1e-14) # same point on the diagonal


@pytest.mark.parametrize("method", ["linear", "cubic"])
def test_bispectrum_spline_reproduces_grid_nodes(method):
    common = bk_Common(
        with_bk=True,
        bk_kmin=0.01,
        bk_kmax=0.11,
        bk_dk=0.02,
        k123_cen=K123,
        bk_loop_spline_method=method,
    )
    values = np.sum(common._k123**2, axis=0)
    interpolated = common.get_spline_3d(values, method=method)(common._k123)

    if method == "cubic":
        # SciPy's iterative solver bounds the L2 residual over the full tensor
        # grid (rtol=1e-5, atol=1e-6), not relative error at each small-value node.
        residual = (interpolated - values)[common.p123]
        bound = max(1e-6, 1e-5 * np.linalg.norm(values[common.p123]))
        assert np.linalg.norm(residual) <= bound
    else:
        np.testing.assert_allclose(interpolated, values, rtol=2e-10, atol=1e-9)


def test_interpolation_matrix_matches_spline():
    common = bk_Common(with_bk=True, k123_cen=K123, k123_eff=K123)
    values = np.sin(9. * common._k123_low[0]) + np.cos(7. * common._k123_low[1]) * common._k123_low[2]
    U = common.get_interpolation_matrix(K123, grid="low")
    np.testing.assert_allclose(values @ U, common.get_spline_3d(values[None])(K123)[0], rtol=1e-12, atol=1e-14)


def test_high_and_low_internal_grids_never_share_a_length(monkeypatch):
    import pybird.bk_common as bk_common
    loop = bk_common.LOOP_GRID[False][1]
    monkeypatch.setitem(bk_common.TREE_GRID, False, dict(map=loop['map'], ratio={1: tuple(m/21 for m in loop['nodes'])}, laws=tuple(tuple(l) for l in loop['laws']))) # the tree grid of the loop layout: same triangle count
    co = bk_common.bk_Common(with_bk=True, bk_kmin=1e-3, bk_kmax=.21, bk_dk=.01)
    assert [len(a) for a in co.xyz] == loop['nodes'][:2] + [loop['nodes'][2] + 1] # one more z node
    assert co._k123.shape[-1] != co._k123_low.shape[-1]


@pytest.mark.parametrize("law", [(), (1.5, 0.6), (1., 0., 0.3), ('sin', 0., 0.51), ('sin', -0.14, 0.275), ('cut', 0.11, 0.30), ('cut', 0.085, 0.31)])
def test_grid_node_laws(law):
    # strictly increasing nodes from 0 to 1; 'cut': a first cell [0, a] without interior node, then the 'sin' law on [a, 1]
    from pybird.bk_common import grid_nodes
    x = grid_nodes(9, *law)
    assert x[0] == 0. and np.isclose(x[-1], 1.) and np.all(np.diff(x) > 0.)
    if law[:1] == ('cut',): np.testing.assert_allclose(x[1:], law[1] + (1. - law[1]) * grid_nodes(8, 'sin', *law[2:]), rtol=1e-14)
    if law == (1.5, 0.6): np.testing.assert_allclose(x, 0.6 * np.linspace(0, 1, 9) + 0.4 * np.linspace(0, 1, 9)**1.5, rtol=1e-14)


def test_default_loop_grids():
    # bk_common.LOOP_GRID: the grids of the default loop matrices per basis and bk_accboost, their triangle counts, k ranges and file names
    from pybird.bk_common import LOOP_GRID, loop_matrix_name
    counts = {(False, 1): 748, (False, 2): 831, (True, 1): 870, (True, 2): 942}
    for (tsh, accboost), nt in counts.items():
        co = bk_Common(with_bk=True, bk_loop_grid=LOOP_GRID[tsh][accboost]); k = np.asarray(co._k123_low)
        assert k.shape[1] == nt and [len(a) for a in co.xyz_low] == LOOP_GRID[tsh][accboost]['nodes'] and np.all(np.sort(k, axis=0)[2 if not tsh else 1] <= 0.21 + 1e-5) # nudged zero-area triangles: k1 = k2 + 1e-6
    assert len({loop_matrix_name('l0mu0', *key) for key in counts}) == 4 and loop_matrix_name('l2mu3', False, 1) == 'Mbisp_l2mu3_k3slope_12_7_9.h5'


@pytest.mark.parametrize("grid_map, kmax_leg", [("k2_axis", 1), ("k3_slope", 2)])
def test_kink_free_grid_coordinates_round_trip(grid_map, kmax_leg):
    # sorted, closed triangles with k2 <= kmax (TripoSH) resp. k3 <= kmax (Legendre), and the inverse map
    xyz = np.random.default_rng(0).uniform(0.05, 0.95, (3, 50))
    k123 = xyz_to_k123(*xyz, kmin=0.01, k12_max=0.2, k3_max=0.4 if grid_map == 'k2_axis' else 0.2, grid_map=grid_map)
    assert np.all(k123[kmax_leg] <= 0.2) and np.all(k123[2] <= k123[0] + k123[1]) and np.all(k123[0] <= k123[1]) and np.all(k123[1] <= k123[2])
    np.testing.assert_allclose(k123_to_xyz(*k123, kmin=0.01, k12_max=0.2, k3_max=0.4 if grid_map == 'k2_axis' else 0.2, grid_map=grid_map), xyz, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("grid_map", ["k2_axis", "k3_slope"])
def test_cube_coordinate_jacobian_matches_finite_differences(grid_map):
    from pybird.bk_ap import _coordinate_jacobian
    params = (0.01, 0.2, 0.4 if grid_map == 'k2_axis' else 0.2, grid_map)
    k = np.sort(np.asarray(xyz_to_k123(*np.random.default_rng(1).uniform(0.1, 0.9, (3, 40)), *params)), axis=0) # interior: no clipping, no degenerate point
    jac, bad = _coordinate_jacobian(k, *params)
    h = 1e-7*k; fd = np.stack([(np.asarray(k123_to_xyz(*(k + h*e), *params)) - np.asarray(k123_to_xyz(*(k - h*e), *params)))/(2*h[i]) for i, e in enumerate(np.eye(3)[:, :, None])], axis=1)
    assert not np.any(bad)
    np.testing.assert_allclose(jac, fd, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('kw', [dict(with_bk_tree_level=True, with_bk_binning=True),
                                pytest.param(dict(with_bk_tree_level=False, with_bk_binning=False), marks=pytest.mark.slow)], ids=['tree_binned', 'loop_unbinned'])
def test_data_legs_beyond_the_default_grid_are_not_clipped(kw, linear_cosmology, tree_config):
    """Triangles up to k3 = 0.25 (bins to 0.255) without a window: the internal grid extends to the data legs (bk_kmax a floor), so the result equals that of an
    explicit bk_kmax = 0.30 (different grids: ~2e-4); clamped at the default 0.21, the binned tree was 16-81% off and the one-loop B (matter) 2.5-13% off beyond 0.21"""
    k1 = np.array([0.10, 0.15, 0.20, 0.22, 0.24, 0.25]); k123 = np.array([0.8 * k1, 0.9 * k1, k1])
    def run(**updates):
        c = Correlator(tree_config(output='mBk', k123=k123, real_space=True, with_resum=False, **kw, **updates)); c.compute(linear_cosmology)
        return c.c['bk_kmax'], np.asarray(c.get({p: 0. for p in c.eft_parameters_list}, concatenated=True)).ravel()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); (kmax, B), (_, ref) = run(), run(bk_kmax=0.30)
    assert kmax >= np.max(k123) + (0.005 if kw['with_bk_binning'] else 0.)
    np.testing.assert_allclose(B, ref, rtol=1e-3)


def test_low_grid_binning_matrix_matches_spline_and_quadrature(tmp_path, monkeypatch):
    monkeypatch.setattr("pybird.bk_projection._get_path_cache", lambda: str(tmp_path))
    common = bk_Common(
        with_bk=True,
        bk_kmin=0.01,
        bk_kmax=0.13,
        bk_dk=0.02,
        k123_cen=K123,
        with_bk_binning=True,
    )
    projection = bk_Projection(
        k123_cen=K123,
        dk=0.01,
        precompute_low_grid_binning=True,
        co=common,
    )
    values = np.array([
        np.sin(7. * common._k123_low[0])
        + np.cos(5. * common._k123_low[1])
        + common._k123_low[2]**2
    ])

    expected = projection._binning_k123(common.get_spline_3d(values))
    actual = np.einsum(
        '...g,gt->...t', values, projection.mat_binning_k123_low,
        optimize=True,
    )

    # SciPy's iterative cubic-spline solve is linear only up to its solver tolerance.
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_low_grid_binning_matrix_is_reused_from_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("pybird.bk_projection._get_path_cache", lambda: str(tmp_path))
    common = bk_Common(
        with_bk=True,
        bk_kmin=0.01,
        bk_kmax=0.13,
        bk_dk=0.02,
        k123_cen=K123,
        with_bk_binning=True,
    )
    first = bk_Projection(
        k123_cen=K123,
        dk=0.01,
        precompute_low_grid_binning=True,
        co=common,
    )
    cache_files = list(tmp_path.glob("Mbisp_grid_to_bin_*.h5"))

    assert len(cache_files) == 1
    expected = first.mat_binning_k123_low.copy()
    monkeypatch.setattr(
        common,
        "get_spline_basis",
        lambda *args, **kwargs: pytest.fail("cached operator should be loaded"),
    )
    second = bk_Projection(
        k123_cen=K123,
        dk=0.01,
        precompute_low_grid_binning=True,
        co=common,
    )

    np.testing.assert_array_equal(second.mat_binning_k123_low, expected)


@pytest.mark.parametrize('basis', ['legendre', 'sh'])
@pytest.mark.parametrize('requested', [[0], [3], [3, 0], [0, 1, 2, 3]])
@pytest.mark.parametrize('grid', ['high', 'low'])
def test_select_before_interpolation(basis, requested, grid, monkeypatch):
    co = bk_Common(with_bk=True, with_bk_ap=True, bk_basis=basis,
                   bk_multipole=AP_MULTIPOLES, sh_multipole=SH_MULTIPOLES,
                   bk_kmin=.01, bk_kmax=.13, bk_dk=.03)
    modes = AP_MULTIPOLES if basis == 'legendre' else SH_MULTIPOLES
    k = co._k123 if grid == 'high' else co._k123_low
    rng = np.random.default_rng(13)
    values = rng.normal(size=(4, 2, 3, k.shape[-1]))
    raw = co.get_spline_3d(values)
    seen = []
    original = co.get_spline_3d

    def record(values, **kwargs):
        seen.append(values.shape[0])
        return original(values, **kwargs)

    monkeypatch.setattr(co, 'get_spline_3d', record)
    outputs = [modes[i] for i in requested]
    fn = getattr(co, 'get_spline_3d_' + basis)(values, output_multipoles=outputs)
    assert seen == [int(0 in requested) + (3 if any(i > 0 for i in requested) else 0)]
    # Include flat and equilateral triangles, with every permutation of labels.
    query = np.array([[.04, .03, .06], [.06, .05, .06], [.08, .08, .06]])
    for perm in permutations(range(3)):
        q = query[list(perm)]
        if basis == 'legendre':
            expected = restore_legendre_symmetries(raw, modes, outputs)(q)
        else:
            geometry = (np.sort(q, axis=0), sh_permutation_matrix(q))
            expected = np.einsum('abk,b...k->a...k', geometry[1], raw(geometry[0]))[requested]
            np.testing.assert_allclose(fn(q, geometry=geometry), expected, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(fn(q), expected, rtol=2e-12, atol=2e-12)


@pytest.mark.slow
@pytest.mark.jax
def test_jax_interpolation_derivatives(run_check):
    pytest.importorskip('interpax')
    run_check('bk_interpolation', timeout=600)
