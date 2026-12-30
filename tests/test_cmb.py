"""pybird.cmb (P-ACT likelihoods) and the CMB block of Inference. Slow tests need the cobaya packages data ($PYBIRD_CMB_DATA or
$COBAYA_PACKAGES_PATH/data) and the ACT-lite .npz (or sacc to build it); they are skipped without them.
Reference values: the official codes (cobaya native low-l, act_dr6_cmbonly, act_dr6_lenslike) on Capse spectra."""
import importlib.util
import os
from pathlib import Path
import numpy as np
import pytest
from pybird import cmb

DATA = os.environ.get('PYBIRD_CMB_DATA') or os.path.join(os.environ.get('COBAYA_PACKAGES_PATH', ''), 'data')
ACT = Path(cmb.cache_root()) / 'cmb' / 'act_dr6_cmbonly_v1.0.npz'
def _has_sacc(): return importlib.util.find_spec('sacc') is not None
need_data = pytest.mark.skipif(not (all(os.path.isdir(os.path.join(DATA, d)) for d in ('planck_2018_lowT_native', 'planck_sroll2_lowE_native', 'planck_2018_pliklite_native')) and (ACT.is_file() or _has_sacc())),
                               reason='CMB likelihood data not installed (Planck folders and the ACT-lite cache or sacc)') # the ACT cache alone enabled tests failing on the Planck files
PIECES = ['lowl_tt', 'lowl_ee', 'planck_act_cut', 'act_lite', 'lensing']
REFERENCE = [  # Capse inputs (ln10As, ns, tau, H0, omega_b, omega_c, Mnu, w0, wa), (A_act, P_act), official ln L per piece (smooth_ee=False)
    ([3.055, 0.973, 0.058, 67.6, 0.0224, 0.1195, 0.06, -1.0, 0.0], [1.0, 1.0], [-11.13510082271705, -195.09752905451506, -114.8668028315885, -83.04865786455302, -10.084423577054466]),
    ([3.069939680848277, 0.9640215943045629, 0.058121102759931924, 67.44800092522156, 0.022221951701668737, 0.11844965586745364, 0.06, -1.0, 0.0],
     [1.0059001206038825, 1.0089470501860318], [-12.232858205823277, -195.06494223341994, -130.49496660096062, -95.81354128639103, -13.899764416424578])]

def _synthetic_ee(table, smooth):
    from scipy.interpolate import CubicSpline
    E = cmb.LowlEE.__new__(cmb.LowlEE); E.table, E.smooth, E.n = table, smooth, table.shape[0]
    if smooth: E.coef = CubicSpline(np.arange(E.n) + 0.5, table, axis=0).c
    return E

def test_lowl_ee_table_and_spline():
    """Floor lookup = cobaya's (int(D/step)); the smooth variant passes through the cell centres; -inf beyond the table."""
    rng = np.random.default_rng(0); t = -0.5 * ((np.arange(300)[:, None] - rng.uniform(100, 200, 28)) / 40.)**2
    cl = {'ee': np.concatenate([np.zeros(2), (rng.integers(0, 299, 28) + 0.5) * 1e-4])}; i = (cl['ee'][2:30] / 1e-4).astype(int)
    assert np.isclose(_synthetic_ee(t, False).loglkl(cl), t[i, np.arange(28)].sum(), rtol=0, atol=1e-12)
    assert np.isclose(_synthetic_ee(t, True).loglkl(cl), t[i, np.arange(28)].sum(), rtol=0, atol=1e-10)
    cl['ee'][5] = 0.031; assert _synthetic_ee(t, True).loglkl(cl) == -np.inf

def test_short_spectra_raise():
    G = cmb.ACTLite.__new__(cmb.ACTLite); G.lmax = 8000
    with pytest.raises(ValueError): G.loglkl({k: np.zeros(5000) for k in ('tt', 'te', 'ee')})

@pytest.mark.slow
@need_data
def test_pact_against_official_codes():
    """Goal (i) of the CMB plan: |Delta ln L| <= 1e-6 per piece against the official codes ACT used, on the same spectra."""
    from pybird.bonici import Capse
    capse, P = Capse(), cmb.PACT(data_path=DATA, smooth_ee=False)
    for x, (a, p), ref in REFERENCE:
        r = P.loglkl(cmb.spectra_from_capse(capse(np.array(x)), capse.ell), A_act=a, P_act=p, per_piece=True)
        assert np.allclose([float(r[k]) for k in PIECES], ref, rtol=0, atol=1e-6), [float(r[k]) - v for k, v in zip(PIECES, ref)]

COSMO = {'omega_b': 0.0224, 'omega_cdm': 0.1195, 'H0': 67.6, 'ln10^{10}A_s': 3.055, 'n_s': 0.973, 'm_ncdm': 0.06, 'N_ncdm': 1, 'N_ur': 2.0328}

@pytest.mark.slow
@need_data
def test_inference_cmb_block():
    """[cosmo | EFT | CMB]: the LSS part is unchanged by the CMB block, the logp adds the P-ACT ln L, the CMB parameters close the vector."""
    import yaml
    from pybird.inference import Inference
    root = Path(__file__).resolve().parents[1]
    lc = yaml.safe_load(open(root / 'data/desi_dr1/likelihood_config_v1/LRG2.yaml')); lc['data_path'] = str(root / 'data/desi_dr1') + '/'
    lc.setdefault('write', {}).update({'save': False, 'plot': False, 'show': False})
    free = ['omega_cdm', 'H0', 'ln10^{10}A_s']
    I0 = Inference(free, dict(COSMO), dict(lc), boltzmann='bonici', verbose=False)
    I = Inference(free, dict(COSMO), dict(lc), boltzmann='bonici', cmb={'data_path': DATA, 'free': ['tau_reio', 'A_act']}, verbose=False)
    n0, x0 = I0.get_param_name_and_pos(verbose=False); n, x = I.get_param_name_and_pos(verbose=False)
    assert n == n0 + ['tau_reio', 'A_act'] and I.l['||'] == len(n0) and I.flat_prior['tau_reio'] == [0.01, 0.8]
    x = np.asarray(x, dtype=float); x[:3] += [0.002, 0.3, -0.02]; x[-2:] = [0.06, 1.002]
    assert np.isclose(float(I._loglkl(x)), float(I0._loglkl(x[:len(n0)])), rtol=0, atol=1e-10)
    assert np.isclose(float(I._logp(x)), float(I0._logp(x[:len(n0)])) + float(I._cmb_loglkl(x)), rtol=0, atol=1e-10)
    c = {**COSMO, 'omega_cdm': x[0], 'H0': x[1], 'ln10^{10}A_s': x[2]}
    from pybird.bonici import Capse
    capse, P = Capse(), cmb.PACT(data_path=DATA)
    ref = P.loglkl(cmb.spectra_from_capse(capse(np.array([c['ln10^{10}A_s'], c['n_s'], 0.06, c['H0'], c['omega_b'], c['omega_cdm'], 0.06, -1., 0.])), capse.ell), A_act=1.002)
    assert np.isclose(float(I._cmb_loglkl(x)), float(ref) - .5 * (0.002 / 0.003)**2, rtol=0, atol=1e-9)  # default A_act ~ N(1, 0.003) of the ACT chains
    I.cmb_gauss_prior = {}; assert np.isclose(float(I._cmb_loglkl(x)), float(ref), rtol=0, atol=1e-9)
    with pytest.raises(NotImplementedError): I.get_pte(x)

### Planck PR4 CamSpec and the presets; reference values: cobaya (planck_NPIPE_highl_CamSpec, float64 inverse; planck_2018_lowl.EE;
### act_dr6_cmbonly with the PR4+ACT ell_cuts) on Capse spectra
CAMSPEC_NUIS = ['A_planck', 'calTE', 'calEE', 'amp_143', 'amp_217', 'amp_143x217', 'n_143', 'n_217', 'n_143x217']
CAMSPEC_REFERENCE = [  # Capse inputs, CamSpec nuisances, official ln L: CamSpec TTTEEE, CamSpec at the PR4+ACT cuts, SimAll, ACT-lite at the PR4+ACT cuts (A_act, P_act = A_planck, calTE)
    ([3.055, 0.973, 0.058, 67.6, 0.0224, 0.1195, 0.06, -1.0, 0.0], [1., 1., 1., 10., 20., 10., 1., 1., 1.],
     [-5644.175604974778, -4082.2272377169193, -198.39275240241554, -62.006475290200726]),
    ([3.0769602105096676, 0.9785429342152568, 0.058551720197517115, 67.08592331221153, 0.022132358421428994, 0.1188002132847131, 0.06, -1.0, 0.0],
     [0.996285702027692, 0.9999711144976046, 1.0040599343049343, 1.1475603348777819, 5.917043383098237, 37.12844091841478, 0.49013555561633143, 0.6503896633781046, 2.860486823887793],
     [-18148.91013758117, -15465.26647482915, -198.5437483653915, -128.37121496523463])]

@pytest.mark.slow
@need_data
def test_camspec_against_cobaya():
    """CamSpec TTTEEE (default ranges and PR4+ACT cuts), SimAll and the PR4+ACT ACT-lite cuts against cobaya and act_dr6_cmbonly (|Delta ln L| <= 1e-6)."""
    from pybird.bonici import Capse
    capse = Capse(); C, Ccut = cmb.CamSpec(DATA), cmb.CamSpec(DATA, lmax=cmb.PRESETS['pr4_act']['camspec']['lmax'])
    E, A = cmb.LowlEE(DATA, smooth=False, table='simall'), cmb.ACTLite(**cmb.PRESETS['pr4_act']['act_lite'])
    assert (C.n, Ccut.n) == (9915, 6910)
    for x, nu, ref in CAMSPEC_REFERENCE:
        cl, p = cmb.spectra_from_capse(capse(np.array(x)), capse.ell), dict(zip(CAMSPEC_NUIS, nu))
        ours = [C.loglkl(cl, **p), Ccut.loglkl(cl, **p), E.loglkl(cl, calib=nu[0]), A.loglkl(cl, A_act=nu[0], P_act=nu[1])]
        assert np.allclose([float(o) for o in ours], ref, rtol=0, atol=1e-6), [float(o) - r for o, r in zip(ours, ref)]

@pytest.mark.slow
@need_data
def test_presets_and_calibration_routing():
    """Pieces and nuisances per preset; A_planck = A_act with ACT-lite in (P-ACT, PR4+ACT), its own parameter otherwise (PR4)."""
    from pybird.bonici import Capse
    capse = Capse(); cl = cmb.spectra_from_capse(capse(np.array(CAMSPEC_REFERENCE[0][0])), capse.ell)
    P4, P4A = cmb.CMB('pr4', data_path=DATA), cmb.CMB('pr4_act', data_path=DATA)
    assert list(P4.pieces) == ['lowl_tt', 'lowl_ee', 'camspec', 'lensing'] and P4.nuisance == ['tau_reio', 'A_planck'] + list(cmb.CAMSPEC_NUISANCE)
    assert list(P4A.pieces) == ['lowl_tt', 'lowl_ee', 'camspec', 'act_lite', 'lensing'] and P4A.nuisance == ['tau_reio', 'A_act', 'P_act'] + list(cmb.CAMSPEC_NUISANCE)
    assert P4.pieces['lowl_ee'].table.shape == cmb.LowlEE(DATA).table.shape and P4.pieces['camspec'].n == 9915 and P4A.pieces['camspec'].n == 6910
    nu = {'calTE': 1.003, 'calEE': 0.995, 'amp_143': 12., 'amp_217': 18., 'amp_143x217': 9., 'n_143': 1.2, 'n_217': 0.9, 'n_143x217': 1.1}
    r = P4.loglkl(cl, per_piece=True, A_planck=1.002, **nu)
    assert np.isclose(float(r['camspec']), float(P4.pieces['camspec'].loglkl(cl, A_planck=1.002, **nu)), rtol=0, atol=1e-9)
    assert np.isclose(float(r['lowl_tt']), float(P4.pieces['lowl_tt'].loglkl(cl, calib=1.002)), rtol=0, atol=1e-9)
    r = P4A.loglkl(cl, per_piece=True, A_act=1.002, P_act=0.99, A_planck=1.1, **nu)  # A_planck ignored: tied to A_act
    assert np.isclose(float(r['camspec']), float(P4A.pieces['camspec'].loglkl(cl, A_planck=1.002, **nu)), rtol=0, atol=1e-9)
    assert np.isclose(float(r['act_lite']), float(P4A.pieces['act_lite'].loglkl(cl, A_act=1.002, P_act=0.99)), rtol=0, atol=1e-9)

@pytest.mark.slow
@need_data
def test_inference_cmb_block_pr4():
    """preset 'pr4': A_planck and the 8 CamSpec nuisances close the vector, with cobaya's priors."""
    import yaml
    from pybird.inference import Inference
    root = Path(__file__).resolve().parents[1]
    lc = yaml.safe_load(open(root / 'data/desi_dr1/likelihood_config_v1/LRG2.yaml')); lc['data_path'] = str(root / 'data/desi_dr1') + '/'
    lc.setdefault('write', {}).update({'save': False, 'plot': False, 'show': False})
    I = Inference(['omega_cdm', 'H0', 'ln10^{10}A_s'], dict(COSMO), dict(lc), boltzmann='bonici', cmb={'data_path': DATA, 'preset': 'pr4'}, verbose=False)
    assert I.l['ext_name'] == ['tau_reio', 'A_planck'] + list(cmb.CAMSPEC_NUISANCE) and 'A_act' not in I.l['ext']
    assert I.flat_prior['amp_217'] == [0., 50.] and I.flat_prior['n_143'] == [0., 5.] and I.cmb_gauss_prior == {'A_planck': [1., 0.0025], 'calTE': [1., 0.01], 'calEE': [1., 0.01]}
    n, x = I.get_param_name_and_pos(verbose=False); x = np.asarray(x, dtype=float); i = n.index('A_planck'); x[i] = 1.005
    from pybird.bonici import Capse
    capse, c = Capse(), {**COSMO, **dict(zip(n[:3], x[:3]))}
    ref = I.cmb.loglkl(cmb.spectra_from_capse(capse(np.array([c['ln10^{10}A_s'], c['n_s'], 0.0544, c['H0'], c['omega_b'], c['omega_cdm'], 0.06, -1., 0.])), capse.ell), **{k: v for k, v in zip(n[I.l['||']:], x[I.l['||']:]) if k != 'tau_reio'})
    assert np.isclose(float(I._cmb_loglkl(x)), float(ref) - .5 * (0.005 / 0.0025)**2, rtol=0, atol=1e-8)

@pytest.mark.slow
@need_data
def test_class_tau_reio_without_free_lss_cosmology():
    """CMB block on CLASS with no free LSS cosmology and tau_reio sampled: each tau_reio gets its own CLASS spectra (the CLASS state was computed once,
    before set_cmb, and never updated); the log posterior equals that of a fresh Inference at each tau"""
    import yaml
    from pybird.inference import Inference
    root = Path(__file__).resolve().parents[1]
    lc = yaml.safe_load(open(root / 'data/desi_dr1/likelihood_config_v1/LRG2.yaml')); lc['data_path'] = str(root / 'data/desi_dr1') + '/'
    lc.setdefault('write', {}).update({'save': False, 'plot': False, 'show': False})
    cosmo = {k: v for k, v in COSMO.items()}
    mk = lambda tau: Inference([], dict(cosmo), dict(lc), boltzmann='class', cmb={'data_path': DATA, 'preset': 'p_act', 'use': ['lowl_ee'], 'free': ['tau_reio'], 'fiducial': {'tau_reio': tau}}, verbose=False)
    I = mk(0.0544); n, x = I.get_param_name_and_pos(verbose=False); x = np.asarray(x, dtype=float)
    lp = {}
    for tau in (0.05, 0.08): x[-1] = tau; lp[tau] = float(I._logp(x))
    assert abs(lp[0.05] - lp[0.08]) > 1.
    for tau in (0.05, 0.08):
        J = mk(tau); _, y = J.get_param_name_and_pos(verbose=False); y = np.asarray(y, dtype=float); y[-1] = tau
        assert np.isclose(lp[tau], float(J._logp(y)), rtol=0, atol=1e-6)
