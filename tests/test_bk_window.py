"""Bispectrum survey windows (_bk_window.py): the operator on the labelled spline, the no-window limit, matrix files with row and output selections, option errors, tripoSH windows."""
from itertools import permutations

import numpy as np
import pytest

from pybird._bk_window import select_window, write_window_matrix
from pybird.bk_common import AP_MULTIPOLES
from pybird.correlator import Correlator
from pybird.io_pb import ReadWrite, save_hdf5


P = np.concatenate([np.array(list(permutations(t))).T for t in ([.045, .065, .085], [.03, .05, .07], [.06, .07, .12])], axis=1) # labelled input triangles
K = np.array([[.04, .05, .06], [.05, .06, .07], [.06, .07, .08]]) # ascending output bins
OUT = [{'l': 0, 'mu_i': 1}, {'l': 2, 'mu_i': 3}]
M = np.random.default_rng(1).normal(size=(2, 4, K.shape[1], P.shape[1]))


def _config(window, **updates):
    return {**dict(output='bBk', z=.57, k123=K, k123_eff=K, bk_multipole=OUT, with_bk_tree_level=True, with_bk_resum=False, with_exact_time=False,
                   with_bk_survey_mask=True, bk_survey_mask=window, bk_survey_mask_pmax=.1), **updates}


def _raw_and_windowed(c, cosmology, monkeypatch):
    window = c.bk_projection.window
    monkeypatch.setattr(c.bk_projection, 'window', lambda bird: None)
    c.compute(cosmology)
    raw = np.asarray(c.bird.B211).copy()
    window(c.bird)
    return raw, np.asarray(c.bird.B211)


def test_window_operator_is_the_matrix_on_the_labelled_spline(linear_cosmology, make_bias, monkeypatch):
    """The cached operator W equals mat_kp contracted with the labelled (B0, Q1, Q2, Q3) splined at arr_p, on the columns with all sides <= pmax"""
    c = Correlator(_config(dict(arr_k=K, arr_p=P, mat_kp=M, input_multipoles=AP_MULTIPOLES, output_multipoles=OUT)))
    columns = c.c['bk_survey_mask']['columns']
    assert 0 < columns.size < P.shape[1] and np.all(P[:, columns] <= .1)
    assert type(c.c['bk_kmax']) is float and c.c['bk_kmax'] == .21 # a Python float: grid limits enter Python min/max under jit; the default bk_kmax is a floor
    assert Correlator(_config(dict(arr_k=K, arr_p=P * 3, mat_kp=M, input_multipoles=AP_MULTIPOLES, output_multipoles=OUT), bk_survey_mask_pmax=.4), load_engines=False).c['bk_kmax'] == pytest.approx(.37)
    raw, windowed = _raw_and_windowed(c, linear_cosmology, monkeypatch)
    expected = np.einsum('alkp,lbp->abk', M[..., columns], np.asarray(c.co.get_spline_3d_legendre(raw, output_multipoles=AP_MULTIPOLES)(P[:, columns])))
    np.testing.assert_allclose(windowed, expected, rtol=0., atol=1e-12 * np.abs(expected).max())
    bias = make_bias(c)
    result = c.get(bias)
    assert result.shape == (2, K.shape[1]) and np.isfinite(result).all()
    for name in ['Bd1', 'Be1', 'Be5']:
        row = c.getmarg(bias, [name])[0].reshape(result.shape)
        np.testing.assert_allclose(c.get({**bias, name: bias[name] + .1}) - result, .1 * row, rtol=1e-6, atol=1e-5)


def test_no_window_limit_is_the_binning(linear_cosmology, make_bias):
    """The windowless limit: a matrix made of the bin quadrature (labelled nodes, weights M W / binvol; outputs B0 <- B0 and the quadrupole along leg 3 <- Q3 of
    the same labelled node) reproduces with_bk_binning to round-off, which checks the leg labels, the output order and the normalisation of the window path"""
    base = dict(output='bBk', z=.57, k123=K, bk_multipole=OUT, bk_binsize=.005, with_bk_tree_level=True, with_bk_resum=False, with_exact_time=False)
    ref = Correlator({**base, 'with_bk_binning': True})
    pr = ref.bk_projection
    nodes, index = np.asarray(pr.k123_3d_unsorted), np.asarray(pr.bin_index)
    weights = np.asarray(pr.M * pr.W).ravel() / np.asarray(pr.binvol)[index]
    matrix = np.zeros((2, 4, K.shape[1], nodes.shape[1])); n = np.arange(nodes.shape[1])
    matrix[0, 0, index, n] = matrix[1, 3, index, n] = weights
    c = Correlator({**base, 'k123_eff': np.asarray(ref.co.k123_eff), 'with_bk_survey_mask': True, 'bk_survey_mask_pmax': 1.,
                    'bk_survey_mask': dict(arr_k=K, arr_p=nodes, mat_kp=matrix, input_multipoles=AP_MULTIPOLES, output_multipoles=OUT)})
    assert c.co.grid_params == ref.co.grid_params
    for model in (c, ref): model.compute(linear_cosmology)
    np.testing.assert_allclose(c.get(make_bias(c)), ref.get(make_bias(ref)), rtol=1e-10)


def test_window_matrix_file_rows_and_outputs(tmp_path, linear_cosmology):
    """A matrix in its own HDF5 file, read lazily with permuted rows and reordered outputs, gives the in-memory result"""
    write_window_matrix(tmp_path / 'W.h5', M[::-1, :, ::-1])
    lazy = select_window(dict(arr_k=K[:, ::-1], arr_p=P, mat_kp=str(tmp_path / 'W.h5'), input_multipoles=AP_MULTIPOLES, output_multipoles=OUT[::-1],
                              rows=np.arange(K.shape[1]), outputs=np.arange(2)), rows=[2, 1, 0], outputs=[1, 0])
    results = []
    for window in (dict(arr_k=K, arr_p=P, mat_kp=M, input_multipoles=AP_MULTIPOLES, output_multipoles=OUT), lazy):
        c = Correlator(_config(window)); c.compute(linear_cosmology); results.append(np.asarray(c.bird.B211))
    np.testing.assert_allclose(results[1], results[0], rtol=1e-12, atol=0.)


def test_real_space_window_takes_the_monopole_input(linear_cosmology, monkeypatch):
    c = Correlator(_config(dict(arr_k=K, arr_p=P, mat_kp=M[:1], input_multipoles=AP_MULTIPOLES, output_multipoles=OUT[:1]), real_space=True, bk_multipole=OUT[:1]))
    assert c.co.bk_multipole == AP_MULTIPOLES[:1]
    raw, windowed = _raw_and_windowed(c, linear_cosmology, monkeypatch)
    columns = c.c['bk_survey_mask']['columns']
    expected = np.einsum('kp,bp->bk', M[0, 0][:, columns], np.asarray(c.co.get_spline_3d(raw)(np.sort(P[:, columns], axis=0)))[0])
    np.testing.assert_allclose(windowed[0], expected, rtol=1e-12, atol=0.)


def test_window_option_errors():
    window = dict(arr_k=K, arr_p=P, mat_kp=M, input_multipoles=AP_MULTIPOLES, output_multipoles=OUT)
    with pytest.raises(ValueError, match='Legendre multipoles'): Correlator(_config(window, bk_basis='sh'), load_engines=False)
    with pytest.raises(ValueError, match='include output binning'): Correlator(_config({**window, 'binned': False}), load_engines=False)
    with pytest.raises(ValueError, match='requested bk_multipole'): Correlator(_config({**window, 'output_multipoles': OUT[::-1]}), load_engines=False)
    with pytest.raises(ValueError, match='incompatible'): Correlator(_config({**window, 'basis': 'sh'}), load_engines=False)
    with pytest.raises(ValueError, match='Legendre components'): Correlator(_config({**window, 'input_multipoles': [(0, 0), (2, 0), (2, 1), (2, 2)]}), load_engines=False)
    with pytest.raises(ValueError, match='pmax'): Correlator(_config(window, bk_survey_mask_pmax=.01), load_engines=False)


@pytest.fixture
def window_data(tmp_path):
    writer = ReadWrite()
    sky = {}
    writer.write_common(sky, 1., 1., 1., .285, 1., 1.)
    centres = np.array([[.01, .02, .03, .04], [.02, .03, .04, .05], [.025, .04, .055, .07]])
    covariance = np.eye(8) + np.arange(1., 9.)[:, None] * np.arange(1., 9.)[None, :]
    weights = np.arange(2 * 4 * 2 * 3.).reshape(2, 4, 2, 3)
    write_window_matrix(tmp_path / 'window.h5', weights)
    window = dict(arr_k=centres[:, [2, 1]], arr_p=P[:, :3], mat_kp='window.h5', input_multipoles=np.array([(0, 1), (2, 1), (2, 2), (2, 3)]),
                  output_multipoles=np.array([(2, 3), (0, 1)]), normalization_applied=True)
    writer.write_bk(sky, np.arange(10., 18.).reshape(2, 4), k123=centres, k123_eff=centres, cov_bk=covariance, nsims=10000, survey_mask=window,
                    bk_multipole=OUT)
    save_hdf5(tmp_path / 'data.h5', {'fakecone': sky})
    c = dict(data_path=str(tmp_path), data_file='data.h5', output='bBk', bk_multipole=OUT, with_bk_survey_mask=True, with_bk_binning=True,
             sky={'fakecone': {'min_bk': .02, 'max_bk': .06}})
    return c, sky, weights


def test_embedded_window_rows_covariance_and_outputs(window_data, tmp_path):
    from pybird._bk_window import read_window
    c, sky, weights = window_data
    raw, fc, fd = ReadWrite().read(c, verbose=False)
    window = fc[0]['bk_survey_mask']
    np.testing.assert_array_equal(fc[0]['k123'], sky['bBk']['k123'][:, [1, 2]])
    assert window['mat_kp'] == str(tmp_path / 'window.h5') and window['output_multipoles'] == OUT
    (pos, block), = list(read_window(window))
    np.testing.assert_array_equal(block[:, :, np.argsort(pos)], weights[[1, 0]][:, :, [1, 0]]) # outputs in the requested order, rows matched to the data
    np.testing.assert_array_equal(fd[0]['y'], [11., 12., 15., 16.])
    rows = [1, 2, 5, 6]
    np.testing.assert_allclose(fd[0]['p_uncorrected'], np.linalg.inv(sky['cov']['cov_bk'][np.ix_(rows, rows)]))
    np.testing.assert_array_equal(raw['fakecone']['cov']['cov_bk'], sky['cov']['cov_bk']) # the source data are not mutated


def test_window_outputs_must_cover_the_request(window_data):
    c, _, _ = window_data
    c['bk_multipole'] = [{'l': 0, 'mu_i': 1}, {'l': 2, 'mu_i': 1}]
    with pytest.raises(ValueError, match='does not produce'): ReadWrite().read(c, verbose=False)


def test_disabled_window_and_no_coverage(window_data):
    c, sky, _ = window_data
    raw, fc, fd = ReadWrite().read({**c, 'with_bk_survey_mask': False}, verbose=False)
    assert fd[0]['k123'].shape[1] == 4 # no window coverage selection when disabled
    c['sky']['fakecone']['min_bk'] = .09
    with pytest.raises(ValueError, match='No measured triangles'): ReadWrite().read(c, verbose=False)


@pytest.mark.slow
def test_triposh_window_takes_labelled_asymmetric_multipoles(linear_cosmology, make_bias):
    """A TripoSH window evaluates 022 at labelled pairs on both sides of the diagonal, i.e. 202 at the swapped pair when k1 > k2"""
    from pybird.bk_common import restore_legendre_symmetries
    p = np.array([[.05, .08, .1, .12, .07], [.08, .05, .1, .07, .12]]) # both orderings
    inputs = [{'l1': 0, 'l2': 0, 'L': 0}, {'l1': 0, 'l2': 2, 'L': 2}, {'l1': 1, 'l2': 1, 'L': 0}, {'l1': 1, 'l2': 1, 'L': 2}, {'l1': 2, 'l2': 2, 'L': 0}, {'l1': 2, 'l2': 2, 'L': 2}]
    matrix = np.zeros((2, 6, p.shape[1], p.shape[1])); matrix[0, 0] = matrix[1, 1] = np.eye(p.shape[1]) # identity: outputs are the 000 and 022 inputs at p
    c = Correlator(dict(output='bBk', z=.57, k12=p, k12_eff=p, with_bk_tripoSH=True, bk_tripoSH_multipole=[{'l1': 0, 'l2': 0, 'L': 0}, {'l1': 2, 'l2': 0, 'L': 2}],
                        with_bk_tree_level=True, with_bk_resum=False, with_exact_time=False, with_exact_tree_tripoSH=True,
                        with_bk_survey_mask=True, bk_survey_mask_arr_k=p, bk_survey_mask_arr_p=p, bk_survey_mask_mat_kp=matrix))
    c.compute(linear_cosmology)
    proj = c.bk_projection
    _, _, k123, mat = proj._set_tripoSH(p, l1l2L=inputs[:2]) # direct projection at the labelled pairs
    iB = restore_legendre_symmetries(c.bird.get_B211_analytic, c.co.bk_multipole, proj.tripoSH_input_multipoles)
    B = np.asarray(iB(np.stack([k123[0].ravel(), k123[1].ravel(), k123[2].ravel()])))
    expected = np.einsum('lpam,ptam->lta', mat, B.reshape(B.shape[0], B.shape[1], p.shape[1], -1))
    actual = np.asarray(c.bird.B211)
    scale = np.abs(expected).max(axis=-1, keepdims=True)
    assert np.abs(expected[1, :, 1] - expected[1, :, 0]).max() > 0.1 * scale[1].max() # (0.08, 0.05) and (0.05, 0.08) differ for 022: the test sees the ordering
    np.testing.assert_allclose(actual / scale, expected / scale, atol=5e-3) # the 2D spline of the internal grid
