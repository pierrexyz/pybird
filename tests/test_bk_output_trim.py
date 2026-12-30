"""Output cuts must change neither retained predictions nor covariance indexing."""
from copy import deepcopy

import numpy as np
import pytest

from pybird.io_pb import ReadWrite, save_hdf5, load_hdf5
from pybird.likelihood import Likelihood
from pybird._io_schema import resolve_config
from pybird._io_bk_trim import _window


@pytest.fixture(autouse=True)
def compact_internal_grid(monkeypatch):
    from pybird.bk_common import bk_Common
    original = bk_Common.__init__
    def initialize(self, *args, **kwargs):
        kwargs['bk_dk'] = .03
        original(self, *args, **kwargs)
    monkeypatch.setattr(bk_Common, '__init__', initialize)


@pytest.fixture
def sample(tmp_path):
    rw = ReadWrite()
    k = np.array([.03, .05, .07, .09, .11, .13])
    triangles = np.tile(k, (3, 1))
    sky = {}
    rw.write_common(sky, .57, .57, .57, .31, 1., 1.)
    rw.write_pk(sky, 3, k[:4], np.arange(12.).reshape(3, 4), np.eye(12), binsize=.02)
    # Distinct cross covariances reveal ordering errors, including reversed
    # requested multipoles and a stored multipole omitted from the fit.
    rng = np.random.default_rng(82)
    factor = rng.normal(size=(30, 30)) * .01
    joint = np.eye(30) + factor @ factor.T
    rw.write_bk(sky, np.arange(18.).reshape(3, 6), k123=triangles,
                k123_eff=triangles*1.001, cov_bk=joint[12:, 12:],
                cov_pkbk=joint[:12, 12:], nsims=2048,
                bk_multipole=[{'l': 0, 'mu_i': 1}, {'l': 2, 'mu_i': 1}, {'l': 2, 'mu_i': 3}])
    sky['cov']['cov_pk'] = joint[:12, :12]
    cfg = dict(output='bPk,bBk', multipole=3, with_wedge=True, wedge_type='PA-P0-P2',
               with_bk_binning=True, bk_multipole=[{'l': 2, 'mu_i': 3}, {'l': 0, 'mu_i': 1}],
               sky={'sky': dict(min_pk=[.04, .02, .02], max_pk=[.1, .08, .06],
                                min_bk=[.049, .089], max_bk=[.091, .111])},
               write=dict(fake=False, save=False, plot=False, show=False,
                          out_path=str(tmp_path), out_name='trim'),
               data_path=str(tmp_path), data_file='source.h5')
    save_hdf5(tmp_path/'source.h5', {'sky': sky})
    return resolve_config(cfg), {'sky': sky}


def formatted_pair(cfg, data):
    rw = ReadWrite()
    full = rw.format(dict(cfg, with_bk_output_trim=False), data, verbose=False)[0]
    trimmed = rw.format(cfg, data, verbose=False)[0]
    return full, trimmed, rw.config(cfg, [trimmed])[0]


@pytest.mark.parametrize('pk', [False, True])
def test_union_masks_reordered_multipoles_and_cross_covariance(sample, pk):
    cfg, data = sample
    if not pk: cfg['output'] = 'bBk'
    full, cut, model_config = formatted_pair(cfg, data)
    rows = np.array([1, 2, 3, 4])
    np.testing.assert_array_equal(cut['bk_model_indices'], rows)
    np.testing.assert_array_equal(cut['bk_model_mask_arr'][0], [0, 1, 2])
    np.testing.assert_array_equal(cut['bk_model_mask_arr'][1], [2, 3])
    for key in ('y', 'c', 'p', 'p_uncorrected', 'data_mask', 'bk_data', 'k123', 'k123_eff'):
        np.testing.assert_array_equal(cut[key], full[key])
    np.testing.assert_array_equal(model_config['k123'], full['k123'][:, rows])
    np.testing.assert_array_equal(model_config['k123_eff'], full['k123_eff'][:, rows])
    assert model_config['bk_binsize'] == pytest.approx(.02)
    prefix = np.arange(12.) if pk else np.array([])
    b = np.arange(12.).reshape(2, 6) + 30
    old_model = np.concatenate([prefix, b.ravel()])
    new_model = np.concatenate([prefix, b[:, rows].ravel()])
    np.testing.assert_array_equal(new_model[cut['mask']], old_model[full['mask']])


def test_single_bin_preserves_width_and_all_bins_is_identity(sample):
    cfg, data = sample
    cfg['bk_multipole'] = [{'l': 0, 'mu_i': 1}]
    cfg['sky']['sky'].update(min_bk=.089, max_bk=.091)
    _, cut, mc = formatted_pair(cfg, data)
    assert mc['k123'].shape == (3, 1)
    assert mc['bk_binsize'] == pytest.approx(.02)
    cfg['bk_binsize'] = .007
    assert formatted_pair(cfg, data)[2]['bk_binsize'] == .007
    cfg['sky']['sky'].update(min_bk=0, max_bk=1)
    full, cut, mc = formatted_pair(cfg, data)
    assert 'bk_model_indices' not in cut
    np.testing.assert_array_equal(full['mask'], cut['mask'])
    assert mc['k123'].shape == (3, 6)


def test_multiple_skies_and_empty_selection(sample):
    cfg, data = sample
    data['other'] = deepcopy(data['sky'])
    cfg['sky']['other'] = dict(cfg['sky']['sky'], min_bk=[.029, .049], max_bk=[.031, .051])
    rw = ReadWrite()
    fd = rw.format(cfg, data, verbose=False)
    fc = rw.config(cfg, fd)
    assert [s['k123'].shape[1] for s in fc] == [4, 2]
    cfg['bk_multipole'] = [{'l': 0, 'mu_i': 1}]
    cfg['sky']['sky'].update(min_bk=1., max_bk=2.)
    with pytest.raises(ValueError, match='empty'):
        rw.format(cfg, data, verbose=False)


def test_pair_cuts_trim_union_and_keep_pair_geometry(sample):
    cfg, data = sample
    sky = data['sky']
    pairs = np.array([[.03, .05, .07, .09, .11, .13], [.04, .06, .08, .10, .12, .14]])
    sky['bBk'] = {'k12': pairs, 'k12_eff': pairs*1.001, '000': np.arange(6.), '202': np.arange(6.)+10}
    sky['cov']['cov_bk'] = np.eye(12)
    sky['cov']['cov_pkbk'] = np.zeros((12, 12))
    cfg.update(with_bk_tripoSH=True, bk_tripoSH_multipole=['202', '000'])
    cfg['sky']['sky'].update(min_bk=[.04, .08], max_bk=[.105, .125], S_max=[.16, .2], R_max=[1.3, 1.2])
    full, cut, mc = formatted_pair(cfg, data)
    rows = np.unique(np.concatenate(full['bk_mask_arr']))
    np.testing.assert_array_equal(mc['k12'], pairs[:, rows])
    np.testing.assert_array_equal(mc['k12_eff'], pairs[:, rows]*1.001)
    assert mc['bk_binsize'] == pytest.approx(.02)
    b = np.arange(12.).reshape(2, 6)
    np.testing.assert_array_equal(np.r_[np.arange(12.), b[:, rows].ravel()][cut['mask']],
                                  np.r_[np.arange(12.), b.ravel()][full['mask']])


@pytest.mark.parametrize('pair', [False, True])
def test_window_keeps_all_input_columns_and_trims_output_rows(sample, pair):
    cfg, data = sample
    cfg['output'] = 'bBk'
    cfg['bk_multipole'] = [{'l': 0, 'mu_i': 1}]
    cfg['sky']['sky'].update(min_bk=.049, max_bk=.091)
    cfg['with_bk_survey_mask'] = True
    bk = data['sky']['bBk']
    ninput = 9
    window = dict(arr_p=np.tile(np.linspace(.01, .4, ninput), (3, 1)),
                  arr_k=bk['k123'], mat_kp=np.arange(6*ninput).reshape(1, 1, 6, ninput))
    if pair:
        cfg.update(with_bk_tripoSH=True, bk_tripoSH_multipole=['000'])
        bk = data['sky']['bBk'] = dict(k12=bk['k123'][:2], k12_eff=bk['k123_eff'][:2], **{'000': bk['l0']})
        data['sky']['cov']['cov_bk'] = np.eye(6)
        window['arr_k'] = bk['k12']
    bk['survey_mask'] = window
    _, cut, mc = formatted_pair(cfg, data)
    rows = cut['bk_model_indices']
    selected = _window(cfg, mc)
    assert selected['arr_p'] is window['arr_p']
    np.testing.assert_array_equal(selected['mat_kp'], window['mat_kp'][:, :, rows, :])
    assert window['mat_kp'].shape == (1, 1, 6, ninput)
    # The window mixes contributions from *every* input point, including k>kmax.
    inputs = np.arange(ninput, dtype=float)[None, None]
    original = np.einsum('alkp,lbp->abk', window['mat_kp'], inputs)
    reduced = np.einsum('alkp,lbp->abk', selected['mat_kp'], inputs)
    np.testing.assert_array_equal(reduced, original[..., rows])


def test_plotting_ascii_and_fake_output(sample):
    import matplotlib
    matplotlib.use('Agg', force=True)
    cfg, data = sample
    rw = ReadWrite()
    full, cut, _ = formatted_pair(cfg, data)
    model = np.arange(12.).reshape(2, 6)+100
    rows = cut['bk_model_indices']
    likelihood = Likelihood.__new__(Likelihood)
    likelihood.c, likelihood.nsky = cfg, 1
    likelihood.d_sky, likelihood.m_sky = [cut], [cut['mask']]
    likelihood.set_out([np.arange(12.).reshape(3, 4), model[:, rows]], 1., {})
    out = likelihood.out[0]
    for i, mask in enumerate(full['bk_mask_arr']):
        np.testing.assert_array_equal(out['bk_arr'][i], model[i, mask])
    np.testing.assert_array_equal(out['bk_arr_unmasked'][:, rows], model[:, rows])
    assert np.isnan(out['bk_arr_unmasked'][:, [0, 5]]).all()
    cfg['write']['save'] = True
    rw.write(cfg, [cut], likelihood.out)
    ascii_data = np.loadtxt(cfg['write']['out_path']+'/fit_trim_sky_bk.dat')
    np.testing.assert_array_equal(ascii_data[:, :3], data['sky']['bBk']['k123'].T)
    np.testing.assert_array_equal(ascii_data[rows, -2:], model[:, rows].T)
    import matplotlib.pyplot as plt
    fig = rw._plot_bk_fit(cfg, cut, out, 'sky')
    plt.close(fig)
    cfg['write']['fake'] = True
    _, untrimmed, mc = formatted_pair(cfg, data)
    assert 'bk_model_indices' not in untrimmed
    assert mc['k123'].shape[1] == 6
    with pytest.raises(ValueError, match='Full-grid fake'):
        rw.write(cfg, [cut], likelihood.out)


def test_legacy_radial_window_retains_existing_grid(sample):
    cfg, data = sample
    cfg['with_bk_survey_mask'] = True
    window = dict(arr_k=np.arange(4.), arr_p=np.arange(9.), mat_kp=np.ones((2, 2, 4, 9)))
    data['sky']['bBk']['survey_mask'] = window
    full, cut, mc = formatted_pair(cfg, data)
    assert 'bk_model_indices' not in cut
    np.testing.assert_array_equal(full['mask'], cut['mask'])
    np.testing.assert_array_equal(mc['k123'], full['k123'])
    for key in window:
        np.testing.assert_array_equal(_window(cfg, mc)[key], window[key])


def test_bao_covariance_mask_is_not_rebased_with_theory(sample):
    cfg, data = sample
    cfg['with_bao_rec'] = True
    data['sky']['bao_rec'] = {
        'fid': {'iso': True}, 'alpha': {'iso': 1.01},
        'cov': {'alpha': np.eye(1), 'cross-bPk': np.arange(12.)[:, None]*.001,
                'cross-bBk': np.arange(18.)[:, None]*.001},
    }
    full, cut, _ = formatted_pair(cfg, data)
    for key in ('y', 'c', 'p', 'data_mask'):
        np.testing.assert_array_equal(cut[key], full[key])
    assert len(cut['mask']) == len(cut['y'])-1 # BAO is added after masking theory
    assert cut['data_mask'][-1] == 24 # 12 Pk + 12 requested Bk entries


def test_full_grid_fake_monopole_roundtrip(sample):
    cfg, data = sample
    cfg['output'] = 'bBk'
    cfg['bk_multipole'] = [{'l': 0, 'mu_i': 1}]
    cfg['sky']['sky'].update(min_bk=.049, max_bk=.091)
    cfg['write']['fake'] = True
    sky = data['sky']
    for key in ('l2mu_1', 'l2mu_3'): sky['bBk'].pop(key)
    sky['bBk']['bk_multipole'] = [{'l': 0, 'mu_i': 1}]
    sky['cov']['cov_bk'] = sky['cov']['cov_bk'][:6, :6]
    sky['cov']['cov_pkbk'] = sky['cov']['cov_pkbk'][:, :6]
    save_hdf5(cfg['data_path']+'/source.h5', data)
    fd = ReadWrite().format(cfg, data, verbose=False)[0]
    likelihood = Likelihood.__new__(Likelihood)
    likelihood.c, likelihood.nsky = cfg, 1
    likelihood.d_sky, likelihood.m_sky = [fd], [fd['mask']]
    model = np.arange(6.)[None]+20
    likelihood.set_out(model, 0., {})
    ReadWrite().write(cfg, [fd], likelihood.out)
    saved = load_hdf5(cfg['write']['out_path']+'/fake_trim.h5')['sky']
    np.testing.assert_array_equal(saved['bBk']['l0'], model[0])
    np.testing.assert_array_equal(saved['cov']['cov_bk'], sky['cov']['cov_bk'])


@pytest.mark.slow
@pytest.mark.parametrize('binning', [False, True])
@pytest.mark.parametrize('ap_method', ['linear', 'tree:integral loop:linear'])
def test_actual_tree_and_marginal_templates_match_full_grid(sample, linear_cosmology, make_bias, binning, ap_method):
    from pybird.correlator import Correlator
    cfg, data = sample
    cfg.update(output='bBk', with_bk_binning=binning, with_bk_ap=True,
               with_bk_ap_method=ap_method, with_bk_tree_level=True, with_bk_resum=False)
    full, cut, mc = formatted_pair(cfg, data)
    baseline_cfg = ReadWrite().config(dict(cfg, with_bk_output_trim=False), [full])[0]
    # Compact internal grid keeps this an output-equivalence test, not an
    # interpolation-accuracy test. Both engines use exactly the same grid.
    engines = [Correlator(dict(c, bk_kmin=.01, bk_kmax=.18)) for c in (baseline_cfg, mc)]
    for engine in engines: engine.compute(linear_cosmology)
    for key in ('_k123', '_k123_low'):
        np.testing.assert_array_equal(getattr(engines[0].co, key), getattr(engines[1].co, key))
    bias = make_bias(engines[0], Bd1=.2, Be1=.3, Be5=.2)
    model = [e.get(bias, concatenated=True)[d['mask']] for e, d in zip(engines, (full, cut))]
    templates = [e.getmarg(bias, ['Bd1', 'Be1', 'Be5'])[:, d['mask']] for e, d in zip(engines, (full, cut))]
    np.testing.assert_allclose(model[1], model[0], rtol=1e-11, atol=1e-5)
    np.testing.assert_allclose(templates[1], templates[0], rtol=1e-11, atol=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize('mono_only', [False, True])
@pytest.mark.parametrize('radial_metadata', [False, True])
def test_diagonal_triposh_window_predictions(sample, linear_cosmology, make_bias, mono_only, radial_metadata):
    from pybird.correlator import Correlator
    cfg, data = sample
    modes = [{'l1': 0, 'l2': 0, 'L': 0}] if mono_only else [{'l1': 2, 'l2': 0, 'L': 2}, {'l1': 0, 'l2': 0, 'L': 0}]
    cfg.update(output='bBk', with_bk_tripoSH=True, bk_tripoSH_multipole=modes,
               with_bk_survey_mask=True, bk_survey_mask_mono_only=mono_only,
               with_bk_ap=True, with_bk_tree_level=True, with_bk_resum=False,
               with_bk_binning=False)
    if mono_only:
        cfg['sky']['sky'].update(min_bk=.069, max_bk=.071)
    bk = data['sky']['bBk']
    pairs = bk['k123'][:2]
    # Diagonal output bins, but a window integrating over off-diagonal pairs
    # and input radii above the likelihood cuts.
    inputs = np.array([[.02, .04, .07, .12, .15], [.04, .07, .09, .16, .18]])
    weights = np.random.default_rng(17).uniform(size=(len(modes), 1 if mono_only else 6, 6, 5))*.01
    window = dict(arr_k=pairs[0] if radial_metadata else pairs, arr_p=inputs, mat_kp=weights)
    data['sky']['bBk'] = dict(k12=pairs, survey_mask=window,
                              **{'000': bk['l0'], '202': bk['l2mu_3']})
    data['sky']['cov']['cov_bk'] = np.eye(12)
    full, cut, mc = formatted_pair(cfg, data)
    baseline = ReadWrite().config(dict(cfg, with_bk_output_trim=False), [full])[0]
    engines = [Correlator(c) for c in (baseline, mc)]
    for engine in engines:
        engine.compute(linear_cosmology)
    np.testing.assert_array_equal(engines[1].bk_projection.arr_p, inputs)
    bias = make_bias(engines[0], Bd1=.2, Be1=.3, Be5=.2)
    for marginal in (False, True):
        values = [e.getmarg(bias, ['Bd1', 'Be1', 'Be5'])[:, d['mask']] if marginal
                  else e.get(bias, concatenated=True)[d['mask']] for e, d in zip(engines, (full, cut))]
        np.testing.assert_allclose(values[1], values[0], rtol=1e-11, atol=1e-5)


@pytest.mark.slow
@pytest.mark.jax
@pytest.mark.parametrize('ap_method', ['linear', 'tree:integral loop:linear'])
@pytest.mark.parametrize('pairs', [False, True])
def test_jax_derivatives_and_taylor_packing(sample, linear_cosmology, tmp_path, ap_method, pairs, run_check):
    import yaml
    pytest.importorskip('jax')
    cfg, data = sample
    cfg.update(output='bBk', with_bk_ap=True, with_bk_ap_method=ap_method,
               with_bk_tree_level=True, with_bk_resum=False)
    if pairs:
        cfg.update(with_bk_binning=False, with_bk_tripoSH=True,
                   bk_tripoSH_multipole=[{'l1': 2, 'l2': 0, 'L': 2}, {'l1': 0, 'l2': 0, 'L': 0}])
        bk = data['sky']['bBk']
        data['sky']['bBk'] = dict(k12=bk['k123'][:2], **{'000': bk['l0'], '202': bk['l2mu_3']})
        data['sky']['cov']['cov_bk'] = np.eye(12)
        save_hdf5(tmp_path/'source.h5', data)
    config_path, cosmo_path = tmp_path/'config.yaml', tmp_path/'cosmo.npz'
    config_path.write_text(yaml.safe_dump(cfg))
    np.savez(cosmo_path, **{k: v for k, v in linear_cosmology.items() if v is not None})
    run_check('bk_trim', config_path, cosmo_path, timeout=180, MPLBACKEND='Agg', XLA_PYTHON_CLIENT_PREALLOCATE='false')


@pytest.mark.slow
@pytest.mark.parametrize('pairs', [False, True])
@pytest.mark.parametrize('binning', [False, True])
def test_inferred_effective_coordinates_and_pair_predictions(sample, linear_cosmology, make_bias, pairs, binning):
    from pybird.correlator import Correlator
    cfg, data = sample
    cfg.update(output='bBk', with_bk_binning=binning, with_bk_ap=True,
               with_bk_tree_level=True, with_bk_resum=False)
    bk = data['sky']['bBk']
    bk.pop('k123_eff')
    if pairs:
        cfg.update(with_bk_tripoSH=True, bk_tripoSH_multipole=[{'l1': 2, 'l2': 0, 'L': 2}, {'l1': 0, 'l2': 0, 'L': 0}])
        data['sky']['bBk'] = dict(k12=bk['k123'][:2], **{'000': bk['l0'], '202': bk['l2mu_3']})
        data['sky']['cov']['cov_bk'] = np.eye(12)
    full, cut, mc = formatted_pair(cfg, data)
    baseline = ReadWrite().config(dict(cfg, with_bk_output_trim=False), [full])[0]
    engines = [Correlator(dict(c, bk_kmin=.01, bk_kmax=.18)) for c in (baseline, mc)]
    for engine in engines:
        engine.compute(linear_cosmology)
    key = 'k12_eff' if pairs else 'k123_eff'
    np.testing.assert_allclose(getattr(engines[1].co, key),
                               getattr(engines[0].co, key)[:, cut['bk_model_indices']], rtol=1e-13)
    bias = make_bias(engines[0], Bd1=.2, Be1=.3, Be5=.2)
    models = [e.get(bias, concatenated=True)[d['mask']] for e, d in zip(engines, (full, cut))]
    templates = [e.getmarg(bias, ['Bd1', 'Be1', 'Be5'])[:, d['mask']] for e, d in zip(engines, (full, cut))]
    if pairs:
        for engine in engines:
            np.testing.assert_array_equal(engine.co.k12_eff[0], engine.co.k12_eff[1])
    np.testing.assert_allclose(models[1], models[0], rtol=1e-11, atol=1e-5)
    np.testing.assert_allclose(templates[1], templates[0], rtol=1e-11, atol=1e-5)


def test_full_grid_fake_reordered_subset_roundtrip(sample):
    # Fixture: stored l0, l2mu_1, l2mu_3; requested [l2mu_3, l0]. The fake keeps both multipoles and their covariance blocks.
    cfg, data = sample
    cfg['output'] = 'bBk'
    cfg['write']['fake'] = True
    sky = data['sky']
    fd = ReadWrite().format(cfg, data, verbose=False)[0]
    likelihood = Likelihood.__new__(Likelihood)
    likelihood.c, likelihood.nsky = cfg, 1
    likelihood.d_sky, likelihood.m_sky = [fd], [fd['mask']]
    model = np.arange(12.).reshape(2, 6) + 20
    likelihood.set_out(model, 0., {})
    ReadWrite().write(cfg, [fd], likelihood.out)
    saved = load_hdf5(cfg['write']['out_path']+'/fake_trim.h5')['sky']
    np.testing.assert_array_equal(saved['bBk']['l2mu_3'], model[0])
    np.testing.assert_array_equal(saved['bBk']['l0'], model[1])
    idx = [2, 0]
    np.testing.assert_array_equal(saved['cov']['cov_bk'], sky['cov']['cov_bk'].reshape(3, 6, 3, 6)[idx][:, :, idx].reshape(12, 12))
    np.testing.assert_array_equal(saved['cov']['cov_pkbk'], sky['cov']['cov_pkbk'].reshape(-1, 3, 6)[:, idx].reshape(-1, 12))
    readback = ReadWrite().format(dict(cfg, write=dict(cfg['write'], fake=False)), {'sky': saved}, verbose=False)[0]
    np.testing.assert_allclose(readback['c'], fd['c'])


def test_full_grid_fake_triposh_roundtrip(sample):
    cfg, data = sample
    cfg.update(output='bBk', with_bk_tripoSH=True, bk_tripoSH_multipole=[{'l1': 2, 'l2': 0, 'L': 2}, {'l1': 0, 'l2': 0, 'L': 0}])
    cfg['write']['fake'] = True
    bk = data['sky']['bBk']
    data['sky']['bBk'] = dict(k12=bk['k123'][:2], **{'000': bk['l0'], '202': bk['l2mu_3']})
    data['sky']['cov'] = dict(cov_bk=np.diag(np.arange(1., 13.)), nsims=2048)
    save_hdf5(cfg['data_path']+'/source.h5', data)
    fd = ReadWrite().format(cfg, data, verbose=False)[0]
    likelihood = Likelihood.__new__(Likelihood)
    likelihood.c, likelihood.nsky = cfg, 1
    likelihood.d_sky, likelihood.m_sky = [fd], [fd['mask']]
    model = np.arange(12.).reshape(2, 6) + 20
    likelihood.set_out(model, 0., {})
    ReadWrite().write(cfg, [fd], likelihood.out)
    saved = load_hdf5(cfg['write']['out_path']+'/fake_trim.h5')['sky']
    np.testing.assert_array_equal(saved['bBk']['k12'], bk['k123'][:2])
    np.testing.assert_array_equal(saved['bBk']['202'], model[0])
    np.testing.assert_array_equal(np.diag(saved['cov']['cov_bk']), np.r_[np.arange(7., 13.), np.arange(1., 7.)])  # stored order 000, 202
    readback = ReadWrite().format(dict(cfg, write=dict(cfg['write'], fake=False)), {'sky': saved}, verbose=False)[0]
    np.testing.assert_allclose(readback['c'], fd['c'])
