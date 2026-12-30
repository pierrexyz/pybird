"""One-loop bispectrum on the loop-matrix grid (bk_nonlinear.py): grid read from the matrices and checked, extensions stitched, reduced contractions, the coefficient fit, the factored loops on the tree grid."""
import json
import os
from itertools import combinations_with_replacement, permutations

import h5py
import numpy as np
import pytest

from pybird.bk_common import bk_Common
from pybird.bk_nonlinear import _LoopMatMultiplier, bk_NonLinear, get_linearfit
from pybird.bk_projection import bk_Projection
from pybird.correlator import Correlator
from pybird.utils import _get_path_cache


K123 = np.array([[0.05, 0.06, 0.08], [0.05, 0.08, 0.10], [0.06, 0.10, 0.12]]) # conftest.BK_TRIANGLES, the default of tree_config


class _LoopMatrix:
    pass


def _patch_loop_matrix(monkeypatch):
    monkeypatch.setattr(
        "pybird.bk_nonlinear._LoopMatMultiplier",
        lambda **kwargs: _LoopMatrix(),
    )


def test_loop_templates_are_interpolated_to_keff(monkeypatch):
    common = bk_Common(with_bk=True, k123_cen=K123, k123_eff=K123)
    _patch_loop_matrix(monkeypatch)
    bk_NonLinear(matrix_path=["unused"], co=common) # sets the loop grid on common

    class LoopBird:
        with_bk_nnlo = False

    bird = LoopBird()
    for diagram in ["B222", "B321_I", "B321_II", "B411", "Bctr1", "Bctr2"]:
        setattr(bird, diagram, np.sum(common.k123_loop**2, axis=0)[None, None])

    projection = bk_Projection.__new__(bk_Projection)
    projection.co = common
    projection.set_output()
    projection.output(bird)

    for diagram in ["B222", "B321_I", "B321_II", "B411", "Bctr1", "Bctr2"]:
        values = np.asarray(getattr(bird, diagram))
        assert values.shape == (1, 1, K123.shape[1])
        np.testing.assert_allclose(values[0, 0], np.sum(K123**2, axis=0), rtol=2e-3)


def test_factored_loops_live_on_the_tree_grid(monkeypatch):
    common = bk_Common(with_bk=True, k123_cen=K123, k123_eff=K123)
    _patch_loop_matrix(monkeypatch)
    nonlinear = bk_NonLinear(matrix_path=["unused"], co=common)

    np.testing.assert_array_equal(nonlinear.k123, common._k123)
    np.testing.assert_array_equal(nonlinear.k123_ctr, common._k123)
    assert nonlinear.Mctr1.shape[-1] == common._k123.shape[1] and nonlinear.U.shape == nonlinear.Us.shape == (common._k123_low.shape[1], common._k123.shape[1])
    smooth = np.sum(common._k123_low**2, axis=0)
    np.testing.assert_allclose(smooth @ nonlinear.U, np.sum(common._k123**2, axis=0), rtol=2e-3, atol=1e-5) # tree-grid nodes below the loop kmin are clipped


def _write_loop_matrix(path, keff, grid=None):
    nk = keff.shape[0]
    with h5py.File(path, "w") as matrix_file:
        matrix_file.create_dataset("M222_sym", data=np.zeros((1, nk, 816)))
        for name in ["M321_I_p1_sym", "M321_I_p2_sym", "M321_I_p3_sym"]: matrix_file.create_dataset(name, data=np.zeros((1, nk, 136)))
        for name in ["M321_II_p12", "M321_II_p23", "M321_II_p31", "M411_p123", "M411_p231", "M411_p312"]: matrix_file.create_dataset(name, data=np.zeros((1, nk, 16)))
        matrix_file.create_dataset("keff", data=keff)
        if grid is not None: matrix_file.attrs["pb_loop_grid"] = json.dumps(grid)


def test_loop_grid_is_read_from_the_matrices_and_checked(tmp_path):
    from pybird.loop_matrices import loop_grid_spec
    grid = dict(map='k3_slope', kmin=0.001, kmax=0.21, nodes=[8, 5, 6], laws=[[], ['sin', 0.2], [2., 0.]])
    common = bk_Common(with_bk=True, k123_cen=K123, k123_eff=K123, bk_loop_grid=grid)
    assert common._k123_low.shape[1] == len({tuple(t) for t in common._k123_low.T}) and [len(a) for a in common.xyz_low] == [8, 5, 6]
    np.testing.assert_allclose(common.xyz_low[2], np.linspace(0., 1., 6)**2)
    good, bad = tmp_path / "good.h5", tmp_path / "bad.h5"
    _write_loop_matrix(good, np.asarray(common._k123_low).T, grid)
    _write_loop_matrix(bad, np.asarray(bk_Common(with_bk=True, k123_cen=K123, k123_eff=K123)._k123_low).T)
    assert loop_grid_spec([good, good]) == grid
    with pytest.raises(ValueError, match="different grids"): loop_grid_spec([good, bad])
    bk_NonLinear(matrix_path=[str(good)], co=common) # matching triangles
    with pytest.raises(ValueError, match="other triangles"): bk_NonLinear(matrix_path=[str(bad)], co=common)


def test_loop_matrix_extension_is_stitched(tmp_path):
    # a grid extended in k3 (bk_common.extend_loop_grid) holds the base triangles unchanged; the extension file, on the other ones, is stitched to the base file in the grid order
    from pybird.bk_common import extend_loop_grid
    from pybird.bk_nonlinear import _LoopMatMultiplier
    from pybird.loop_matrices import loop_grid_spec
    base = dict(map='k3_slope', kmin=0.001, kmax=0.21, nodes=[8, 5, 6], laws=[['cut', 0.11, 0.3], ['sin', 0.2], []]); grid = extend_loop_grid(base, [0.25, 0.30])
    K0, co = np.asarray(bk_Common(with_bk=True, bk_loop_grid=base)._k123_low).T, bk_Common(with_bk=True, k123_cen=K123, k123_eff=K123, bk_loop_grid=grid); K = np.asarray(co._k123_low).T
    rows = np.flatnonzero(np.abs(K[:, None] - K0[None]).max(-1).min(1) > 2e-6); assert len(K) - len(rows) == len(K0) and np.all(K[rows, 2] > 0.21) and np.all(np.delete(K, rows, axis=0) == K0)
    b, e, other = tmp_path / "base.h5", tmp_path / "ext.h5", tmp_path / "other.h5"
    _write_loop_matrix(b, K0, base); _write_loop_matrix(e, K[rows], grid); _write_loop_matrix(other, K[rows], grid)
    with h5py.File(b, "a") as h: h["M411_p123"][0, :, 0] = np.arange(len(K0))
    with h5py.File(e, "a") as h: h.attrs.update(pb_loop_grid_base=json.dumps(base), pb_rows=rows); h["M411_p123"][0, :, 0] = -1. - np.arange(len(rows))
    with h5py.File(other, "a") as h: h.attrs.update(pb_loop_grid_base=json.dumps(grid), pb_rows=rows)
    assert loop_grid_spec([[b, e], [str(b), str(e)]]) == json.loads(json.dumps(grid))
    with pytest.raises(ValueError, match="does not extend"): loop_grid_spec([[b, other]])
    m = _LoopMatMultiplier(matrix_path=[b, e]); tag = np.asarray(m.M411_p123)[0, :, 0]
    np.testing.assert_allclose(np.asarray(m.keff), K, atol=1e-7); assert np.all(tag[rows] == -1. - np.arange(len(rows))) and np.all(np.delete(tag, rows) == np.arange(len(K0)))
    bk_NonLinear(matrix_path=[[str(b), str(e)]], co=co) # the stitched triangles are the grid's


def test_bispectrum_loop_matrix_extension_beyond_default_kmax(tree_config):
    # Legendre beyond the default kmax: the default matrices stitched to their extension (bk_common.LOOP_GRID_EXT); none for TripoSH or bk_accboost = 2
    from pybird.bk_common import LOOP_GRID, LOOP_GRID_EXT, loop_matrix_ext_name
    K0, K = (np.asarray(bk_Common(with_bk=True, bk_loop_grid=g)._k123_low).T for g in (LOOP_GRID[False][1], LOOP_GRID_EXT[False][1]))
    assert len(K) == 1000 and LOOP_GRID_EXT[False][1]['kmax'] == 0.31 and (np.abs(K[:, None] - K0[None]).max(-1).min(1) < 2e-6).sum() == len(K0)
    path = lambda name: os.path.join(_get_path_cache(), name)
    c = Correlator(tree_config(with_bk_tree_level=False, bk_kmax=0.25), load_engines=False)
    assert loop_matrix_ext_name('l0mu0') == 'Mbisp_l0mu0_k3slope_kmax0p31_16_7_9_ext.h5' and c.c["bk_loop_matrix_path"] == [[path("Mbisp_l0mu0_k3slope_12_7_9.h5"), path("Mbisp_l0mu0_k3slope_kmax0p31_16_7_9_ext.h5")]]
    for upd in (dict(bk_kmax=0.21), dict(bk_kmax=0.25, bk_accboost=2)): assert all(isinstance(p, str) for p in Correlator(tree_config(with_bk_tree_level=False, **upd), load_engines=False).c["bk_loop_matrix_path"])


def test_bispectrum_loop_matrix_has_cache_default(tree_config):
    correlator = Correlator(tree_config(with_bk_tree_level=False), load_engines=False)

    assert correlator.c["bk_loop_matrix_path"] == [
        os.path.join(_get_path_cache(), "Mbisp_l0mu0_k3slope_12_7_9.h5") # bk_common.LOOP_GRID (loop-matrices-v1)
    ]


def test_bispectrum_loop_matrix_cache_defaults_follow_multipoles(tree_config):
    correlator = Correlator(
        tree_config(
            with_bk_tree_level=False,
            bk_multipole=[{"l": 0, "mu_i": 1}, {"l": 2, "mu_i": 3}],
        ),
        load_engines=False,
    )

    assert correlator.c["bk_loop_matrix_path"] == [
        os.path.join(_get_path_cache(), "Mbisp_l0mu0_k3slope_12_7_9.h5"),
        os.path.join(_get_path_cache(), "Mbisp_l2mu3_k3slope_12_7_9.h5"),
    ]


def _reduce_symmetric_axes(matrix, degree):
    indices = list(combinations_with_replacement(range(16), degree))
    reduced = np.empty(matrix.shape[:-degree] + (len(indices),))
    for column, index in enumerate(indices):
        reduced[..., column] = sum(
            matrix[(Ellipsis,) + item] for item in set(permutations(index))
        )
    return reduced


def test_reduced_loop_matrix_contractions_match_full(tmp_path):
    rng = np.random.default_rng(42)
    nbias, nk = 2, 3
    full = {
        "M222": rng.normal(size=(nbias, nk, 16, 16, 16)),
        **{
            f"M321_I_{name}": rng.normal(size=(nbias, nk, 16, 16))
            for name in ["p123", "p132", "p213", "p231", "p312", "p321"]
        },
        **{
            f"M321_II_{name}": rng.normal(size=(nbias, nk, 16))
            for name in ["p123", "p132", "p213", "p231", "p312", "p321"]
        },
        **{
            f"M411_{name}": rng.normal(size=(nbias, nk, 16))
            for name in ["p123", "p231", "p312"]
        },
    }
    reduced = {
        "M222_sym": _reduce_symmetric_axes(full["M222"], 3),
        "M321_I_p1_sym": _reduce_symmetric_axes(
            full["M321_I_p123"] + full["M321_I_p132"], 2
        ),
        "M321_I_p2_sym": _reduce_symmetric_axes(
            full["M321_I_p213"] + full["M321_I_p231"], 2
        ),
        "M321_I_p3_sym": _reduce_symmetric_axes(
            full["M321_I_p312"] + full["M321_I_p321"], 2
        ),
        "M321_II_p12": full["M321_II_p123"] + full["M321_II_p213"],
        "M321_II_p23": full["M321_II_p231"] + full["M321_II_p321"],
        "M321_II_p31": full["M321_II_p312"] + full["M321_II_p132"],
        "M411_p123": full["M411_p123"],
        "M411_p231": full["M411_p231"],
        "M411_p312": full["M411_p312"],
    }
    matrix_path = tmp_path / "loop_matrix.h5"
    with h5py.File(matrix_path, "w") as matrix_file:
        for name, matrix in reduced.items():
            matrix_file.create_dataset(name, data=matrix)

    multiplier = _LoopMatMultiplier(matrix_path=matrix_path)
    coef = rng.normal(size=16)
    P1, P2, P3 = rng.uniform(0.5, 1.5, size=(3, nk))
    P12, P23, P31 = P1 * P2, P2 * P3, P3 * P1

    expected_222 = np.einsum(
        "n,m,p,bknmp->bk", coef, coef, coef, full["M222"], optimize=True
    )
    expected_321_I = sum(
        np.einsum("n,m,k,bknm->bk", coef, coef, power, full[name], optimize=True)
        for power, name in [
            (P1, "M321_I_p123"), (P1, "M321_I_p132"),
            (P2, "M321_I_p213"), (P2, "M321_I_p231"),
            (P3, "M321_I_p312"), (P3, "M321_I_p321"),
        ]
    )
    expected_321_II = sum(
        np.einsum("n,k,bkn->bk", coef, power, full[name], optimize=True)
        for power, name in [
            (P12, "M321_II_p123"), (P31, "M321_II_p132"),
            (P12, "M321_II_p213"), (P23, "M321_II_p231"),
            (P31, "M321_II_p312"), (P23, "M321_II_p321"),
        ]
    )
    expected_411 = sum(
        np.einsum("n,k,bkn->bk", coef, power, full[name], optimize=True)
        for power, name in [
            (P12, "M411_p123"),
            (P23, "M411_p231"),
            (P31, "M411_p312"),
        ]
    )

    legs = multiplier.get_legs(coef) # factored loops: per-leg contractions, multiplied by the external power spectra afterwards
    np.testing.assert_allclose(legs["B222"], expected_222, rtol=1e-12)
    for name, power, expected in [("B321_I", (P1, P2, P3), expected_321_I), ("B321_II", (P12, P23, P31), expected_321_II), ("B411", (P12, P23, P31), expected_411)]:
        np.testing.assert_allclose(np.einsum("ak,abk->bk", np.array(power), legs[name]), expected, rtol=1e-12)


def test_linear_fit_diagonal_weights_match_dense_precision():
    rng = np.random.default_rng(7)
    basis = rng.normal(size=(4, 12))
    data = rng.normal(size=12)
    weights = rng.uniform(0.5, 2.0, size=12)

    vector_result = get_linearfit(data, basis, weights)
    dense_result = get_linearfit(data, basis, np.diag(weights))

    np.testing.assert_allclose(vector_result, dense_result, rtol=1e-12, atol=1e-12)


def test_bispectrum_coefficient_fit_is_cached_on_bird():
    nonlinear = bk_NonLinear.__new__(bk_NonLinear)
    nonlinear.ktab1 = np.geomspace(1e-3, 0.7, 20)
    nonlinear.fullbasis1 = np.array([
        np.ones(nonlinear.ktab1.size),
        nonlinear.ktab1,
    ])
    calls = 0

    class LoopBird:
        def iPBloopint(self, k):
            nonlocal calls
            calls += 1
            return 2.0 + 3.0 * k

    bird = LoopBird()
    first = nonlinear.Coef(bird)
    second = nonlinear.Coef(bird)

    assert calls == 1
    assert second is first
    np.testing.assert_allclose(first, [2.0, 3.0], rtol=1e-9, atol=1e-9)


def test_loop_matrices_ordered_by_component(tmp_path):
    """Supplied loop matrices are matched to the internal components by their 'l', 'mu_i' attributes, whatever their order."""
    import h5py
    from pybird.loop_matrices import order_loop_matrices
    def make(name, l, mu):
        with h5py.File(tmp_path / name, "w") as f: f.attrs["l"], f.attrs["mu_i"] = l, mu
        return str(tmp_path / name)
    m0, m1, m2, m3 = make("a.h5", 0, 0), make("b.h5", 2, 1), make("c.h5", 2, 2), make("d.h5", 2, 3); e3 = make("d_ext.h5", 2, 3)
    internal = [{"l": 0, "mu_i": 1}, {"l": 2, "mu_i": 3}, {"l": 2, "mu_i": 1}, {"l": 2, "mu_i": 2}]
    assert order_loop_matrices([m0, m1, m2, m3], internal) == [m0, m3, m1, m2]
    assert order_loop_matrices([m3, m2, m1, m0], internal[:1]) == [m0]
    assert order_loop_matrices([[m3, e3], m0, m1, m2], internal) == [m0, [m3, e3], m1, m2]
    with pytest.raises(ValueError, match="No loop matrix"): order_loop_matrices([m0, m1, m2], internal)
    with pytest.raises(ValueError, match="Two loop matrix entries"): order_loop_matrices([m0, m1, m1, m3], internal)
    with pytest.raises(ValueError, match="mixes"): order_loop_matrices([[m2, e3]], internal[3:])
