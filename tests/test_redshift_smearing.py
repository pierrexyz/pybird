"""Redshift-error smearing (redshift_smearing.py): the damping of a measured PDF, Pk against brute force, the Bk operator against the exact tree, the per-sky
configuration, and the Taylor expansion in vsmear^2."""
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss, legval

from pybird.correlator import Correlator
from pybird.redshift_smearing import BispectrumSmearing, RedshiftSmearing, tabulate_pdf_damping

SIGMA, AH = 300., 90.  # Gaussian velocity errors [km/s]; aH_fid [km/s per Mpc/h]
DV = np.linspace(-3000., 3000., 4001)
PDF = {'dv': DV, 'pdf': np.exp(-0.5 * (DV / SIGMA)**2)}  # unnormalised: the tabulation normalises


def test_gaussian_pdf_damping_is_analytic():
    q, D = tabulate_pdf_damping(DV, PDF['pdf'], AH, qmax=0.5)
    np.testing.assert_allclose(D, np.exp(-0.5 * (q * SIGMA / AH)**2), atol=1e-10)
    smearing = RedshiftSmearing(PDF, AH, qmax=0.5)
    q = np.array([0.05, 0.2]); np.testing.assert_allclose(smearing.D(q, 0.) * smearing.D(-q, 0.) * smearing.D(0. * q, 0.), smearing.D(q, 0.)**2)  # P(q) = B(q, -q, 0)


def _cosmo(linear_cosmology): return {**linear_cosmology}


def test_power_spectrum_smearing_matches_brute_force(linear_cosmology, make_bias):
    x = np.array([0.03, 0.08, 0.15, 0.2])
    H_fid = float(linear_cosmology['H'])
    base = dict(output='bPk', multipole=3, xdata=x, z=0.57, with_resum=False, H_fid=H_fid, D_fid=float(linear_cosmology['DA']))
    plain = Correlator(base); plain.compute(linear_cosmology)
    bias = make_bias(plain)
    Pl = np.asarray(plain.get(bias))
    smeared = Correlator({**base, 'with_redshift_smearing': True, 'redshift_smearing_pdf': PDF})
    assert smeared.c['ap_n_GL'] >= 16
    smeared.compute({**linear_cosmology, 'vsmear2': 9.})
    xg, wg = leggauss(200); L = np.array([legval(xg, [0] * l + [1]) for l in (0, 2, 4)])
    D2 = np.asarray(smeared.smearing.D(x[:, None] * xg[None, :], 9.))**2  # vsmear^2
    expected = np.einsum('lk,lm,km,jm,m->jk', Pl, L, D2, L, wg) * (2 * np.array([0, 2, 4])[:, None] + 1) / 2
    np.testing.assert_allclose(np.asarray(smeared.get(bias)), expected, rtol=1e-3, atol=1e-3 * np.abs(Pl[0]).max())


def test_power_spectrum_smearing_with_no_damping_is_identity(linear_cosmology, make_bias):
    x = np.array([0.03, 0.08, 0.15])
    base = dict(output='bPk', multipole=3, xdata=x, z=0.57, with_resum=False, H_fid=float(linear_cosmology['H']), D_fid=float(linear_cosmology['DA']))
    plain = Correlator(base); plain.compute(linear_cosmology)
    narrow = {'dv': np.linspace(-1e-3, 1e-3, 5), 'pdf': np.ones(5)}  # D_PDF = 1
    smeared = Correlator({**base, 'with_redshift_smearing': True, 'redshift_smearing_pdf': narrow}); smeared.compute({**linear_cosmology, 'vsmear2': 0.})
    bias = make_bias(plain)
    np.testing.assert_allclose(np.asarray(smeared.get(bias)), np.asarray(plain.get(bias)), rtol=1e-6)


def test_bispectrum_operator_matches_exact_tree_smearing(linear_cosmology):
    k123 = np.array([[.03, .05, .08, .1], [.04, .06, .09, .12], [.05, .08, .1, .15]])
    mult = [{'l': 0, 'mu_i': 1}] + [{'l': 2, 'mu_i': i} for i in (1, 2, 3)]
    base = dict(output='bBk', z=0.57, k123=k123, k123_eff=k123, bk_multipole=mult, with_bk_tree_level=True, with_bk_resum=False, with_bk_binning=False,
                H_fid=float(linear_cosmology['H']), D_fid=float(linear_cosmology['DA']))
    plain = Correlator(base); plain.compute(linear_cosmology)
    smeared = Correlator({**base, 'with_redshift_smearing': True, 'redshift_smearing_pdf': PDF}); smeared.compute({**linear_cosmology, 'vsmear2': 9.})
    exact = np.asarray(smeared.bird.B211).sum(axis=1)
    op = BispectrumSmearing(smeared.smearing, [k123], plain.co)
    approx = np.einsum('tab,bjt->ajt', np.asarray(op.operator(k123.shape[-1], 9.)), np.asarray(plain.bird.B211)[op.canonical]).sum(axis=1)[op.internal]
    assert np.max(np.abs(exact[0] / np.asarray(plain.bird.B211).sum(axis=1)[0] - 1)) > 0.05  # the damping is significant
    np.testing.assert_allclose(approx[0], exact[0], rtol=3e-3)  # input L >= 4 neglected by the operator
    np.testing.assert_allclose(approx[1:], exact[1:], atol=3e-2 * np.abs(exact[0]).max())


def test_smearing_configuration_errors():
    with pytest.raises(ValueError, match='H_fid'):
        Correlator({'output': 'bPk', 'z': 0.57, 'with_redshift_smearing': True, 'redshift_smearing_pdf': PDF}, load_engines=False)
    with pytest.raises(ValueError, match='redshift_smearing_pdf'):
        Correlator({'output': 'bPk', 'z': 0.57, 'with_redshift_smearing': True, 'H_fid': 1.5}, load_engines=False)
    with pytest.raises(ValueError, match='redshift-space'):
        Correlator({'output': 'bCf', 'z': 0.57, 'with_redshift_smearing': True, 'H_fid': 1.5, 'redshift_smearing_pdf': PDF}, load_engines=False)


def test_smearing_only_for_the_sky_with_a_pdf(tmp_path):
    from conftest import _write_pk_sky
    from pybird.io_pb import ReadWrite, save_hdf5
    from pybird.likelihood import Likelihood
    x = np.linspace(0.02, 0.16, 8); multipoles = np.vstack((1000. / (1. + 10. * x), -200. * x)); cov = np.diag(np.linspace(1., 2., x.size * 2))
    skies = {name: _write_pk_sky(ReadWrite(), x, multipoles, cov) for name in ('LRG', 'QSO')}
    skies['QSO']['redshift_error'] = {**PDF, 'dv_unit': 'km/s'}
    save_hdf5(tmp_path / 'data.h5', skies)
    eft_prior = {p: {'type': 'gauss', 'mean': [0., 0.], 'range': [2., 2.]} for p in ('Bb1', 'Bb2', 'Bb5', 'Bb3', 'Bb8', 'Bc1', 'Bc2', 'Bc3', 'Bc4')}
    config = {'output': 'bPk', 'data_path': str(tmp_path), 'data_file': 'data.h5', 'multipole': 2, 'eft_basis': 'eth', 'with_resum': False, 'with_stoch': False,
              'with_redshift_smearing': True, 'sky': {s: {'min_pk': [.02, .02], 'max_pk': [.16, .16]} for s in skies}, 'eft_prior': eft_prior}
    L = Likelihood(config, verbose=False)
    assert [c.c['with_redshift_smearing'] for c in L.correlator_sky] == [False, True]
    assert L.correlator_sky[1].co.Nl == 3 and L.correlator_sky[0].co.Nl == 2  # smearing mixes the hexadecapole in


@pytest.mark.slow
@pytest.mark.jax
def test_taylor_expansion_in_vsmear_squared_matches_direct_computation(run_check):
    run_check("smearing_taylor")


def test_one_loop_monopole_with_smearing_marginalises_bd3():
    # Like AP and the window, the smearing mixes the quadrupoles (Bd3's k^2 mu^2 stochastic term) into B000
    config = {'output': 'bBk', 'z': 0.57, 'H_fid': 1.5, 'with_bk_tree_level': False, 'with_bk_tripoSH': True,
              'bk_tripoSH_multipole': [{'l1': 0, 'l2': 0, 'L': 0}], 'k12': np.array([[.05, .1], [.05, .1]])}
    assert 'Bd3' not in Correlator(config, load_engines=False).gauss_eft_parameters_list
    assert 'Bd3' in Correlator({**config, 'with_redshift_smearing': True, 'redshift_smearing_pdf': PDF}, load_engines=False).gauss_eft_parameters_list


def test_smeared_stochastic_template_survives_taylor_pack(linear_cosmology):
    # With smearing, Bstoch1 depends on vsmear^2: it must be in the Taylor-expanded vector
    k123 = np.array([[.03, .05], [.04, .06], [.05, .08]])
    c = Correlator(dict(output='bBk', z=0.57, k123=k123, k123_eff=k123, with_bk_tree_level=True, with_bk_resum=False, with_bk_binning=False,
                        H_fid=float(linear_cosmology['H']), D_fid=float(linear_cosmology['DA']), with_redshift_smearing=True, redshift_smearing_pdf=PDF))
    c.compute({**linear_cosmology, 'vsmear2': 9.})
    original, vector = c.bird.Bstoch1.copy(), c.bird.concatenate()
    c.bird.Bstoch1[:] = 0.
    c.bird.unravel(vector)
    np.testing.assert_array_equal(c.bird.Bstoch1, original)


def test_l2_operator_on_flat_triangles_is_rank_two():
    """k1 + k2 = k3: the legs are collinear, L2(nu1) = L2(nu2) = L2(nu3), and G has rank 2. The 4x4 operator of a damping must then keep (B0, Q, Q, Q) of that form,
    stay bounded, and not depend on round-off (same triangle with permuted legs): the round-off singular values of G must not be inverted"""
    from pybird.redshift_smearing import l2_orientations
    k123 = np.array([[0.02191235701125858, 0.18808764298874142, 0.21], [0.003590241985370088, 0.05245575306098648, 0.056045995046356566],
                     [0.026290287137430993, 0.13356060936884956, 0.15985089650628054]]).T # nodes of the flattened face of the tree grid (k3 = k1 + k2 to round-off), where G's round-off singular values exceed pinv's default cutoff
    def operator(k):
        kk, nu, weight, basis, Ginv = l2_orientations(k, 3, 5)
        D = np.prod(np.exp(-(kk * nu)**2 * 40.**2 * 0.5), axis=0) # smooth anisotropic damping of the three legs
        return np.einsum('tab,tbc->tac', np.einsum('atmp,tmp,btmp->tab', weight, D, basis), Ginv)
    M = operator(k123)
    assert np.abs(M).max() < 10.
    out = np.einsum('tab,b->ta', M, [1., 0.3, 0.3, 0.3])
    np.testing.assert_allclose(out[:, 1], out[:, 2], atol=1e-10); np.testing.assert_allclose(out[:, 1], out[:, 3], atol=1e-10)
    swapped = operator(k123[[1, 0, 2]]) # legs 1 <-> 2 relabelled: the same physical triangle
    np.testing.assert_allclose(np.einsum('tab,b->ta', swapped, [1., 0.3, 0.3, 0.3]), out, atol=1e-10)
