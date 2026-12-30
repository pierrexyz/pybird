"""Inference: log-posterior, minimisers, samplers, Fisher matrices and fast surrogates (Taylor, Chebyshev) of the cosmology dependence."""
from pybird.module import *
from pybird.utils import diff_all
from pybird.correlator import Correlator, PYBIRD_COSMO
from pybird.likelihood import Likelihood
from time import perf_counter as tic
from itertools import combinations_with_replacement
from math import factorial
import builtins, warnings
from pybird._sampler_diagnostics import synchronize, chain_ess, split_rhat, efficiency

### Chebyshev boxes when the Fisher matrix cannot be computed (Boltzmann code not JAX-differentiable): about +-3-4 sigma of single-tracer EFT posteriors
CHEBYSHEV_BOUNDS = {'omega_b': [0.019, 0.026], 'omega_cdm': [0.08, 0.16], 'h': [0.58, 0.78], 'H0': [58., 78.], 'ln10^{10}A_s': [2.4, 3.7], 'n_s': [0.85, 1.08],
                    'Omega_m': [0.20, 0.45], 'sigma8': [0.6, 1.0], 'sigma_8': [0.6, 1.0], 'm_ncdm': [0., 0.6], 'w0_fld': [-1.6, 0.], 'wa_fld': [-2.5, 1.5], 'w0_fld+wa_fld': [-2.9, -0.3], 'mnu_eff': [-0.5, 0.5], 'vsmear2': [0., 150.]}
CHEBYSHEV_NODES = {'omega_cdm': 7, 'h': 7, 'H0': 7, 'ln10^{10}A_s': 5, 'omega_b': 3, 'n_s': 3} # default nodes per parameter (5 otherwise); omega_b, n_s under BBN-like priors
JAX_ENGINES = ('Symbolic', 'CPJ', 'CPJ_custom', 'bonici')

def resolve_sums(cosmo):
    """Cosmology with each sampled sum 'p1+...+pn' (a free parameter, e.g. 'w0_fld+wa_fld' sampled with 'w0_fld') replaced by its last term pn = value - p1 - ... - p(n-1)"""
    out = {k: v for k, v in cosmo.items() if '+' not in k}
    for k, v in cosmo.items():
        if '+' not in k: continue
        *others, last = k.split('+')
        for p in others: v = v - cosmo[p]
        out[last] = v
    return out

CMB_DEFAULTS = {'tau_reio': 0.0544, 'A_act': 1., 'P_act': 1., 'A_planck': 1., 'calTE': 1., 'calEE': 1., 'amp_143': 10., 'amp_217': 20., 'amp_143x217': 10., 'n_143': 1., 'n_217': 1., 'n_143x217': 1.} # CMB block: fiducials (CamSpec: cobaya's reference values)
CMB_FLAT_PRIOR = {'tau_reio': [0.01, 0.8], 'A_act': [0.5, 1.5], 'P_act': [0.9, 1.1], 'A_planck': [0.9, 1.1], 'calTE': [0.9, 1.1], 'calEE': [0.9, 1.1], # P-ACT flat priors; CamSpec (cobaya): amplitudes U[0, 50], tilts U[0, 5]
                  'amp_143': [0., 50.], 'amp_217': [0., 50.], 'amp_143x217': [0., 50.], 'n_143': [0., 5.], 'n_217': [0., 5.], 'n_143x217': [0., 5.]}
CMB_CLASS = {'output': 'tCl,pCl,lCl', 'lensing': 'yes', 'non_linear': 'hmcode', 'hmcode_version': '2020'} # CMB block on CLASS (exact path): settings required whatever the precision (Capse's training: HMcode-2020); l_max_scalars from the likelihoods
CMB_GAUSS_PRIOR = {'A_act': [1., 0.003], 'A_planck': [1., 0.0025], 'calTE': [1., 0.01], 'calEE': [1., 0.01]} # CMB block: Gaussian priors (mean, sigma): A_act of the ACT DR6 chains (cal_dip_prior, LAMBDA DR6.02; not in p_act_lite.yaml); A_planck, calTE, calEE of CamSpec (cobaya) # JAX-differentiable Boltzmann engines: Taylor derivatives and Chebyshev nodes by jit/jacfwd

def svd_cosmo_box(fiducial, rel, u):
    """Uniform draws on fiducial +/- rel abs(fiducial) from the unit-cube points u (get_svd_mode; scipy's uniform(loc, scale) spans [loc, loc + scale])"""
    fiducial = np.asarray(fiducial, dtype=float); return fiducial - rel * np.abs(fiducial) + 2. * rel * np.abs(fiducial) * np.asarray(u)

class Inference():
    """Cosmological inference with the PyBird `Likelihood`: log-posterior, minimisers, samplers, Fisher matrices, fast surrogates of the cosmology dependence.

    The parameter vector is ``[free cosmology | free nuisances | CMB nuisances]``, split at ``l['|']`` and ``l['||']``.

    Args:
        free_cosmo_name: sampled cosmological parameters, ordered as in fiducial_cosmo (names absent from it are dropped); a name 'p1+p2' samples
            the sum, its last term derived (`resolve_sums`).
        fiducial_cosmo: cosmology passed to the engine: values of the fixed parameters and starting point.
        likelihood_config: likelihood config (dict), see `Likelihood`.
        cosmo_prior_config: Gaussian prior on cosmological parameters, {name, mean, inv_mat} (applied with cosmo_prior=True).
        boltzmann: engine, 'class', 'camb', 'camb2017_PTsettings', 'hi_class', 'Symbolic', 'bonici', 'baccoemu', 'CPJ' or 'CPJ_custom'.
        free_nuisance_name: sampled EFT (and fNL) parameters, named bn (single sky), bn_<sky> or bn_<i+1>; default: the keys of fiducial_nuisance,
            else every flat, gauss and lognormal one (marg_gauss parameters are marginalised).
        fiducial_nuisance: starting values; the entries not sampled fix those parameters (default: prior means, exp(mean) for lognormal, 2 without
            a mean; fNL 0).
        flat_prior: {name: [low, high]}: -inf outside, and the minimiser bounds; a key 'p1+p2' bounds the sum.
        cmb: CMB likelihoods, see `set_cmb`.

    Attributes:
        L: the `Likelihood`; likelihood_config: its formatted config.
        M: the Boltzmann engine.
        l: free parameter names, fiducial cosmology and nuisances, engine, split indices, and the last best fit 'maxp_pos'.
        need_cosmo_update: False with no free cosmological parameter (the cosmology is then computed once).
        T, T_logm: surrogates of the cosmology-dependent birds and of the log-measure.
        C_fisher: inverse Fisher matrix of the last Fisher or NUTS run (is_fisher).
        bias: debiasing shift added to the samples.
    """
    def __init__(self, free_cosmo_name, fiducial_cosmo, likelihood_config, 
        cosmo_prior_config=None, boltzmann='class', free_nuisance_name=None, fiducial_nuisance=None, flat_prior=None, cmb=None, verbose=True):
        
        self.cosmo_prior_config = cosmo_prior_config
        self.flat_prior = flat_prior or {} # {parameter: [low, high]}: -inf outside (minimizer bounds by default); a key 'p1+p2' bounds the sum (e.g. 'w0_fld+wa_fld': [-inf, 0.])

        self.L = Likelihood(likelihood_config, verbose=verbose)
        self.likelihood_config = self.L.c
        
        free_nuisance_name, fiducial_nuisance = self.set_nuisance(self.likelihood_config, free_nuisance_name, fiducial_nuisance)
        self.set_config_and_boltzmann(free_cosmo_name, free_nuisance_name, fiducial_cosmo, fiducial_nuisance, boltzmann=boltzmann)
        self.set_cmb(cmb)

        self.is_fisher = False

    def set_nuisance(self, likelihood_config, free_nuisance_name=None, fiducial_nuisance=None):
        """Free nuisance names and fiducial values, defaults filled in (see the class docstring) and checked by set_fixed_nuisance."""
        nsky, nuisance_prior = len(likelihood_config['sky']), likelihood_config['eft_prior']
        user_fiducial = isinstance(fiducial_nuisance, dict) # only user-provided fiducials fix non-free parameters (default ones are not meant to)
        if user_fiducial: # if fiducial nuisance provided as a dict, trust it and infer free_nuisance_name if needed
            print("fiducial nuisance", fiducial_nuisance)
            if free_nuisance_name is None: free_nuisance_name = list(fiducial_nuisance.keys())
        else: # infer fiducial nuisance and free_nuisance_name from specified prior
            if fiducial_nuisance is None: # default fiducial nuisances
                fiducial_nuisance = {}
                def pname(param, i): return param if nsky == 1 else '%s_%s' % (param, i) # helper
                if likelihood_config['with_fnl']:
                    fiducial_nuisance.update({'fnl_%s' % fnl_shape: 0. for fnl_shape in likelihood_config['fnl_shape']})
                    if not likelihood_config['with_bfnl_from_collapse']: fiducial_nuisance.update({f"db{k}fnl_{s}": 1. for k in (1, 2) for s in likelihood_config["fnl_shape"]}) # 1 since multiplicative factor
                def fiducial(prior, i): return (np.exp(prior['mean'][i]) if prior['type'] == 'lognormal' else prior['mean'][i]) if 'mean' in prior else 2. # lognormal: mean is that of log(b)
                for i in range(nsky): fiducial_nuisance.update({pname(param, i+1): fiducial(prior, i) for param, prior in nuisance_prior.items() if prior["type"] in ['flat', 'gauss', 'lognormal']})
            if free_nuisance_name is None: free_nuisance_name = list(fiducial_nuisance.keys())
        self.set_fixed_nuisance(free_nuisance_name, fiducial_nuisance, user_fiducial)
        return free_nuisance_name, fiducial_nuisance

    def set_fixed_nuisance(self, free_nuisance_name, fiducial_nuisance, user_fiducial):
        """Check nuisance names against eft_prior and pass fixed EFT values (from a user-provided fiducial dict only) to the likelihood"""
        L, extra = self.L, ('fnl_', 'db1fnl_', 'db2fnl_') # non-EFT nuisances, read by name in Likelihood.get_nuisance
        sfx = ([''] if L.nsky == 1 else []) + [f'_{sky}' for sky in L.c['sky']] + [f'_{i+1}' for i in range(L.nsky)] # naming as in Likelihood.get_nuisance
        def base(k): return next((bn for bn in L.b_name for s in sfx if k == bn + s), None) # eft_prior name matched by k, if any
        fixed = {k: v for k, v in fiducial_nuisance.items() if k not in free_nuisance_name} if user_fiducial else {}
        unknown = [k for k in [*free_nuisance_name, *fixed] if not k.startswith(extra) and base(k) is None]
        if unknown: raise ValueError(f"Unknown nuisance parameters {unknown}: expected an eft_prior name as bn (single sky), bn_<sky> or bn_<i+1>.")
        marg = [k for k in free_nuisance_name if base(k) in L.bg_name]
        if marg: raise ValueError(f"Nuisance parameters {marg} are 'marg_gauss' (analytically marginalised): remove them from free_nuisance_name or change their prior type.")
        dropped = [k for k in fixed if base(k) in L.bg_name]
        if dropped: warnings.warn(f"Ignoring fixed values of 'marg_gauss' parameters {dropped}: they are analytically marginalised.")
        L.fixed_nuisance = {k: v for k, v in fixed.items() if base(k) is not None and base(k) not in L.bg_name} # EFT parameters neither sampled nor marginalised
    
    def set_config_and_boltzmann(self, free_cosmo_name, free_nuisance_name, fiducial_cosmo, fiducial_nuisance, boltzmann='class'):
        """Parameter dict l (free names, fiducial cosmology and nuisances, engine) and the Boltzmann engine M."""
        self.l = {
            'free_cosmo_name': [key for key in fiducial_cosmo.keys() if key in free_cosmo_name], # sorted as in the same order in the cosmo dict
            'free_nuisance_name': free_nuisance_name, 
            'cosmo': deepcopy(fiducial_cosmo),  # Ensuring a unique copy per instance- otherwise get issues when making two instances of Inference in the same file
            'nuisance': deepcopy(fiducial_nuisance),
            'boltzmann': boltzmann,
        }
        for k in fiducial_cosmo: # sampled sums: wa_fld = (w0_fld+wa_fld) - w0_fld
            if '+' in k and any(p not in fiducial_cosmo or '+' in p for p in k.split('+')[:-1]): raise ValueError(f"fiducial_cosmo: the sum {k} needs {k.split('+')[:-1]} in fiducial_cosmo (its last term is derived)")

        if self.l['boltzmann'] == 'class':
            from classy import Class
            self.M = Class()
            self.M.set(self.L.class_settings)
        elif self.l['boltzmann'] in ('camb', 'camb2017_PTsettings', 'hi_class'):
            from pybird.cosmo import CLASSY_ENGINES
            self.M = CLASSY_ENGINES[self.l['boltzmann']]()
            self.M.set(self.L.class_settings)
        elif self.l['boltzmann'] == 'Symbolic':
            from pybird.symbolic import Symbolic
            self.M = Symbolic()
        elif self.l['boltzmann'] == 'baccoemu':
            from pybird.baccoemu import Baccoemu
            self.M = Baccoemu()
        elif self.l['boltzmann'] == 'bonici':
            from pybird.bonici import Bonici
            self.M = Bonici(); self.M.set(resolve_sums(self.l['cosmo']))
        elif self.l['boltzmann'] == 'CPJ':
            from cosmopower_jax.cosmopower_jax import CosmoPowerJAX as CPJ
            from pybird.integrated_model_jax import IntegratedModel
            class CosmoModule():
                def __init__(self, cosmo):
                    self.cosmo = cosmo # dictionary of cosmological parameters
            self.M = CosmoModule(resolve_sums(self.l['cosmo']))
            self.M.CPJ = CPJ(probe='mpk_lin')
            self.M.growth = IntegratedModel(None, None, None)
            if "emu_path" in self.L.c: self.M.growth.restore(self.L.c["emu_path"] + "/growth_model_new.h5") # change path only if provided otherwise use default
        elif self.l['boltzmann'] == 'CPJ_custom':
            from cosmopower_jax.cosmopower_jax import CosmoPowerJAX as CPJ
            class CosmoModule():
                def __init__(self, cosmo):
                    self.cosmo = cosmo # dictionary of cosmological parameters
            self.M = CosmoModule(resolve_sums(self.l['cosmo']))
            # These custom models are large enough that loading them at every
            # likelihood evaluation is both noisy and unnecessarily expensive.
            self.M.CPJ_pk = CPJ(probe='custom', filename=os.path.join('mnu', 'PK', 'PKL_mnu_v1.npz'), verbose=False)
            self.M.CPJ_H = CPJ(probe='custom_log', filename=os.path.join('mnu', 'growth-and-distances', 'HZ_mnu_v1.npz'), verbose=False)
            self.M.CPJ_DA = CPJ(probe='custom', filename=os.path.join('mnu', 'growth-and-distances', 'DAZ_mnu_v1.pkl'), verbose=False)
            self.M.CPJ_s8 = CPJ(probe='custom', filename=os.path.join('mnu', 'growth-and-distances', 'S8Z_mnu_v1.npz'), verbose=False)
        else:
            raise Exception('Boltzmann %s not recognized, please choose between class, camb, camb2017_PTsettings, Symbolic, bonici, baccoemu, CPJ or CPJ_custom' % self.l['boltzmann'])

        self.set_need_cosmo_update()

    def set_cmb(self, cmb):
        """CMB probe (run config 'cmb'): a combination of pybird.cmb likelihoods (`preset` 'p_act' (default), 'pr4', 'pr4_act'; or `use`,
        with per-piece `options`; `lowl_ee` 'sroll2' (default) or 'simall') on the Capse spectra of the 'bonici' engine, or on CLASS's lensed spectra
        with boltzmann 'class' or 'hi_class' (the only one allowed with 'mg'; exact path only, one CLASS call for P(k) and C_ell: the
        importance-reweighting reference). Its free parameters
        (default `free`: the combination's, CMB.nuisance: tau_reio, A_act, P_act for P-ACT; A_planck and the 8 CamSpec nuisances for PR4; flat priors CMB_FLAT_PRIOR unless given in flat_prior; Gaussian priors `gauss_prior`, default CMB_GAUSS_PRIOR, {} for none) close the parameter vector ``[cosmo | EFT | CMB]``; the LSS (and its
        surrogate) never sees them."""
        self.cmb, self.l['ext_name'], self.l['ext'], self.l['||'] = None, [], {}, None
        if not cmb: return
        if self.l['boltzmann'] not in ('bonici', 'class', 'hi_class'): raise ValueError("cmb: needs boltzmann: bonici (Capse spectra), class or hi_class")
        if self.likelihood_config.get('mg') is not None and self.l['boltzmann'] != 'hi_class': raise ValueError("cmb with modified gravity ('mg'): GR CMB spectra are inconsistent, use boltzmann: hi_class (eftofde)")
        if 'tau_reio' in self.l['free_cosmo_name']: raise ValueError("cmb: tau_reio is a CMB parameter (cmb: free), not a free cosmological one")
        from pybird.cmb import CMB
        self.cmb = CMB(cmb.get('preset', 'p_act'), use=cmb.get('use'), data_path=cmb.get('data_path'), act_lite_file=cmb.get('act_lite_file'), smooth_ee=cmb.get('smooth_ee', True),
                       lowl_ee_table=cmb.get('lowl_ee', 'sroll2'), options=cmb.get('options', {}))
        if self.l['boltzmann'] in ('class', 'hi_class'): self.M.set({**CMB_CLASS, 'output': self.L.class_settings['output'] + ',' + CMB_CLASS['output'], 'l_max_scalars': self.cmb.lmax + 500}) # CLASS's lensed C_ell are accurate to l_max_scalars - delta_l_max (500)
        else:
            from pybird.bonici import Capse
            if self.M.capse is None: self.M.capse = Capse()
            if self.M.capse.ell[-1] < self.cmb.lmax: raise ValueError(f'cmb: Capse stops at ell = {self.M.capse.ell[-1]}, the likelihoods need {self.cmb.lmax}')
        self.l['ext'] = {**{k: CMB_DEFAULTS[k] for k in self.cmb.nuisance}, **cmb.get('fiducial', {})}
        self.l['ext_name'] = [k for k in self.l['ext'] if k in cmb.get('free', self.cmb.nuisance)]
        for k in self.l['ext_name']:
            if k in CMB_FLAT_PRIOR: self.flat_prior.setdefault(k, CMB_FLAT_PRIOR[k])
        self.l['||'] = self.l['|'] + len(self.l['free_nuisance_name'])
        self.cmb_gauss_prior = {k: v for k, v in cmb.get('gauss_prior', CMB_GAUSS_PRIOR).items() if k in self.l['ext_name']}

    def _cmb_loglkl(self, params, taylor=False):
        """CMB ln L, plus the Gaussian priors of the CMB nuisances, at params ``[cosmo | EFT | CMB]`` (from the parameters alone, not the engine state: also valid on the LSS surrogate)"""
        from pybird.cmb import spectra_from_capse, spectra_from_class
        cosmo = resolve_sums({**self.l['cosmo'], **dict(zip(self.l['free_cosmo_name'], params[:self.l['|']]))})
        ext = {**self.l['ext'], **dict(zip(self.l['ext_name'], params[self.l['||']:]))}
        if self.l['boltzmann'] in ('class', 'hi_class'): # the CLASS state computed by _loglkl at these params (tau_reio included)
            if taylor: raise NotImplementedError('cmb with boltzmann: class or hi_class needs the exact path (taylor: False)')
            cl = spectra_from_class(self.M, self.cmb.lmax)
        else: cl = spectra_from_capse(self.M.cmb({**cosmo, 'tau_reio': ext['tau_reio']}), self.M.capse.ell)
        lnl = self.cmb.loglkl(cl, **{k: v for k, v in ext.items() if k != 'tau_reio'})
        for k, (m, s) in self.cmb_gauss_prior.items(): lnl = lnl - .5 * ((ext[k] - m) / s)**2
        return lnl

    def set_need_cosmo_update(self): 
        """Split index ``l['|']``; with no free cosmological parameter, computes the cosmology-dependent pieces once (need_cosmo_update False)."""
        self.need_cosmo_update = True
        self.l['|'] = len(self.l['free_cosmo_name'])
        if self.l['|'] == 0: # if no free cosmo, run cosmo module only once and for all
            free_nuisance = array([self.l['nuisance'][key] for key in self.l['free_nuisance_name']])
            init = self._loglkl(free_nuisance) 
            self.need_cosmo_update = False
        return 

    def get_param_name_and_pos(self, verbose=True):
        """Free parameter names and starting position: the last best fit (maxp_pos), else the fiducial values (kept in l['pos'])."""
        if 'maxp_pos' in self.l: 
            if verbose: print ('starting from previously found best-fit')
            name, pos = list(self.l['maxp_pos'].keys()), array(list(self.l['maxp_pos'].values())) # if finds final positions from e.g., previous minimization, use it as initial positions for the next run
        else: 
            if 'pos' in self.l: 
                name, pos = list(self.l['pos'].keys()), array(list(self.l['pos'].values())) 
            else: 
                name = self.l['free_cosmo_name'] + self.l['free_nuisance_name'] + self.l.get('ext_name', [])
                # pos = array([val for (key, val) in self.l['cosmo'].items() if key in self.l['free_cosmo_name']] + [val for (key, val) in self.l['nuisance'].items() if key in self.l['free_nuisance_name']]) # this messes things badly as it does not put things in the right order if 'free_cosmo_name' and 'cosmo' are not in the same order
                pos = array([self.l['cosmo'][p] for p in self.l['free_cosmo_name']] + [self.l['nuisance'][p] for p in self.l['free_nuisance_name']] + [self.l['ext'][p] for p in self.l.get('ext_name', [])]) 
                self.l['pos'] = {key: val for key, val in zip(name, pos)} # can be useful for another run (without tracing leakage from jitting over self.l['cosmo'] / self.l['nuisance'])
        return name, pos

    def get_covariance_parameter_counts(self):
        """Number of parameters per sky for the Percival correction: free cosmology, shared and per-sky nuisances, and marginalised parameters."""
        nsky = self.L.nsky
        nuisance_names = self.l['free_nuisance_name']
        if nsky == 1:
            nuisance_per_sky = [len(nuisance_names)]
            n_global_nuisance = 0
        else:
            nuisance_per_sky = [
                len([name for name in nuisance_names if name.endswith(('_%s' % (i + 1),) + (('_%s' % sky,) if sky is not None else ()))]) # bn_<i+1> or bn_<sky>, as Likelihood.get_nuisance
                for i, sky in enumerate(list(getattr(self.L, 'c', {}).get('sky') or [None] * nsky))
            ]
            n_local_nuisance = builtins.sum(nuisance_per_sky)
            n_global_nuisance = len(nuisance_names) - n_local_nuisance
            if n_local_nuisance == 0 and len(nuisance_names) % nsky == 0:
                nuisance_per_sky = [len(nuisance_names) // nsky] * nsky
                n_global_nuisance = 0

        shared = len(self.l['free_cosmo_name']) + n_global_nuisance
        return [shared + count + self.L.Ng for count in nuisance_per_sky]

    def init(self, minimize=False, cosmo_prior=False, ext_probe=False, ext_loglkl=None, jax_jit=False, measure=False, taylor_measure=False, debiasing=False, hessian_type=None, vectorize=False, emulate: bool | None = None, taylor=False, taylor_order=3, warmup=True, verbose=True):
        """Set up everything the log-posterior reads before tracing it (emulator switch, surrogate, marginal or profile likelihood, covariance
        corrections, model cache at the mode, log-measure surrogate), then build it (`set_logp`) and, with jax_jit and warmup, compile it by one
        evaluation; debiasing shift last. Returns (get_logp, initial_pos, free_param_name)."""
        if vectorize or measure or taylor or emulate: jax_jit = True
        if not is_jax and jax_jit: raise Exception('To jit, switch to jax-mode!')
        if measure and debiasing: raise Exception('Can\'t apply measure and debiasing at the same time, choose one!')
        if (measure or debiasing) and hessian_type is None: raise Exception('Asking \'measure\' or \'debiasing\', please choose \'hessian_type\' = \'H\', \'F\', or \'FH\' in run_config')
        self.cosmo_prior_on = cosmo_prior # the Chebyshev boxes include the Gaussian cosmological prior in their Fisher sigma
        if emulate is not None: self.set_emu(emulate, verbose=verbose) # if emulate = None (left unspecified), emulator option is set by likelihood_config['with_emu']; else (if specified), re-set correlator classes accordingly
        if taylor: self.set_taylor(self._get_bird_correlator, bird_correlator=True, log_measure=False, taylor_order=taylor_order, verbose=verbose)
        if self.L.marg_lkl: 
            if (minimize or measure or debiasing): self.L.c["get_maxlkl"] = True # equivalent as dropping the logdet on the nuisance subspace, however simplifying the implementation of the residual measure / debiasing on the nuisance-projected cosmo subspace
            else: self.L.c["get_maxlkl"] = False # flat measure
        free_param_name, initial_pos = self.get_param_name_and_pos(verbose=verbose)
        self.L.set_covariance_correction(self.get_covariance_parameter_counts(), verbose=verbose)
        if (measure or debiasing) and hessian_type is not None: self.set_model_cache(verbose=verbose) # caching model at the mode for H-measure evaluations
        if taylor_measure:
            def _logm(params): return self._logm(params, hessian_type=hessian_type, cosmo_prior=cosmo_prior, ext_probe=ext_probe, ext_loglkl=ext_loglkl, taylor=taylor)
            self.set_taylor(_logm, bird_correlator=False, log_measure=True, taylor_order=taylor_order, verbose=verbose)
        get_logp = self.set_logp(cosmo_prior=cosmo_prior, ext_probe=ext_probe, ext_loglkl=ext_loglkl, jax_jit=jax_jit, measure=measure, hessian_type=hessian_type, taylor_measure=taylor_measure, vectorize=vectorize, taylor=taylor)
        if jax_jit and not vectorize and warmup: synchronize(get_logp(initial_pos)) # complete compilation before sampling
        if debiasing: self.set_debiasing(hessian_type=hessian_type, cosmo_prior=cosmo_prior, ext_probe=ext_probe, ext_loglkl=ext_loglkl, taylor=taylor, verbose=verbose)
        return get_logp, initial_pos, free_param_name

    def set_sampler(self, sampler='emcee', cosmo_prior=False, ext_probe=False, ext_loglkl=None, jax_jit=False, measure=False, taylor_measure=False, debiasing=False, hessian_type=None, vectorize=False, emulate: bool | None = None, taylor=False, taylor_order=3, return_extras=False, options={}, verbose=True):
        
        """Set ``self.get_p(initial_pos=None, **kwargs)`` for `sampler`, which returns (samples, free_param_name[, extras]); `options` are passed
        to it. Samplers and options (defaults; n: number of free parameters):

        * 'emcee': num_samples (4000 n steps per walker, burn-in included), discard (250 n), thin (20 n), n_walkers (4 n), initial_scale (1e-4);
          'zeus': the same without initial_scale. Walkers start in a Gaussian ball, or from C_fisher after a Fisher run, inside the flat prior.
        * 'nuts': BlackJAX NUTS with window adaptation, chains vmapped in one jitted program and whitened by the Fisher matrix at the start;
          num_samples (2000 per chain), num_warmup (max(500, num_samples // 4)), num_chains (16), target_accept (0.8), max_num_doublings (10),
          use_fisher (True), seed.
        * 'mclmc' (BlackJAX, one chain): num_samples (25000 n), num_adaptation (10000 n: the whole tuning budget, metric readjustment included),
          diagonal_preconditioning (True, initialised from C_fisher when available unless use_fisher=False), desired_energy_var (5e-4), seed.
        * 'nautilus': max_calls, prior_dict (default: Gaussians of 3 Fisher sigma after a Fisher run, divided out of the likelihood; else U(-5, 5)).
        * 'fisher' (first-derivative Fisher matrix, `get_fisher`) and 'fisher_hessian' (Hessian of the log-posterior, slow): size (1000 n) Gaussian
          draws; with a non-differentiable Boltzmann code they switch on the surrogate.

        With return_extras, extras holds for every method: setup_seconds (configuration, compilation and burn-in/adaptation), sampling_seconds
        (production only; None for Nautilus's interleaved stages), total_seconds (diagnostics included, but not the wait between set_sampler and
        get_p), ess, ess_min, ess_kind, ess_reliable (ESS of the unthinned production draws; reliability is a length heuristic, not a convergence
        test), ess_per_sec (over total_seconds) and ess_per_sampling_sec (production only), None when undefined (the Fisher methods leave the
        timings and ESS undefined: Run times their calls), plus native diagnostics (NUTS: chain, logp, step_size, rhat...; MCLMC: L, step_size,
        inverse_mass_matrix, adaptation_steps; Nautilus: its importance ESS and the sampler, nautilus_sampler).
        """
        time_sampler = sampler not in ('fisher', 'fisher_hessian')
        set_started = tic() if time_sampler else None
        timing = {}

        def start_sampling():
            timing['setup_seconds'] = configuration_seconds + tic() - timing['call_start']
            timing['production_start'] = tic()

        def stop_sampling(samples):
            synchronize(samples)
            timing['sampling_seconds'] = tic() - timing['production_start']

        if verbose: print("----- sampling with %s -----" % sampler)
        if vectorize and sampler not in ['emcee', 'zeus']: 
            if verbose: print ('warning: no vectorization in %s; switching off' % sampler)
            vectorize = False
        if taylor and not self.need_cosmo_update:
            if verbose: print ('warning: fix cosmo: taylor irrelevant; switching off')
            taylor = False
        if 'fisher' in sampler: 
            if measure: 
                if verbose: print ('warning: measure irrelevant in fisher; switching off')
                measure = False
            if taylor_measure and not hasattr(self, 'T_logm'):
                if verbose: print ('warning: taylor_measure irrelevant in fisher; switching off')
                taylor_measure = False
            # if taylor and self.l['boltzmann'] in ['Symbolic', 'CPJ'] and not hasattr(self, 'T'): # no need to Taylor expand for Fisher, so let's switch off - except if Taylor already exists (the results will be anyway the same, this is only for timing consideration)
            #    if verbose: print ('warning: %s Boltzmann solver is JAX-differentiable --- switching off Taylor' % self.l['boltzmann'])
            #    taylor = False
            if not taylor and self.need_cosmo_update and self.l['boltzmann'] in ['class', 'camb', 'camb2017_PTsettings', 'hi_class']: # if Boltzmann is not differentiable, we need to switch to Taylor expansion to perform Fisher
                if verbose: print ('warning: %s Boltzmann solver not JAX-differentiable --- switching on Taylor' % self.l['boltzmann'])
                taylor = True
            if debiasing: 
                if verbose: print ('warning: debiasing irrelevant in fisher; switching off')
                debiasing = False
            if sampler == 'fisher_hessian': 
                hessian_type = 'F'

        get_logp, _initial_pos, free_param_name = self.init(minimize=False, cosmo_prior=cosmo_prior, ext_probe=ext_probe, ext_loglkl=ext_loglkl, jax_jit=jax_jit, measure=measure, taylor_measure=taylor_measure, debiasing=debiasing, hessian_type=hessian_type, vectorize=vectorize, emulate=emulate, taylor=taylor, taylor_order=taylor_order, warmup=sampler != 'mclmc', verbose=verbose) # mclmc only calls value_and_grad (nuts screens its starting points with get_logp)
        n = len(free_param_name)

        if sampler == 'fisher':
            from numpy.random import multivariate_normal
            from numpy.linalg import inv
            def _get_p(initial_pos=None, size=1000*n, verbose=verbose):
                if initial_pos is None: initial_pos = _initial_pos
                F = self.get_fisher(initial_pos, taylor=taylor)
                F = .5 * (F + F.T)
                self.is_fisher, self.C_fisher = True, inv(F)
                self.C_fisher = .5 * (self.C_fisher + self.C_fisher.T)
                samples = multivariate_normal(initial_pos, self.C_fisher, size=size)
                extras = {'Fisher': F}
                return samples, extras

        elif sampler == 'fisher_hessian':
            if verbose: print('\'fisher_hessian\' slow (mainly for debugging); for most use case, use \'fisher\' instead')
            from numpy.random import multivariate_normal
            from numpy.linalg import inv
            def _get_p(initial_pos=None, size=1000*n, verbose=verbose):
                if initial_pos is None: initial_pos = _initial_pos
                F = -hessian(get_logp)(initial_pos) 
                F = .5 * (F + F.T)
                self.is_fisher, self.C_fisher = True, inv(F)
                self.C_fisher = .5 * (self.C_fisher + self.C_fisher.T)
                samples = multivariate_normal(initial_pos, self.C_fisher, size=size)
                extras = {'Fisher': F}
                return samples, extras

        elif sampler == 'emcee':
            import emcee
            from numpy.random import randn, multivariate_normal
            if verbose and vectorize: print("emcee: vectorized")
            def _get_p(initial_pos=None, num_samples=4000*n, discard=1000*n//4, thin=20*n, n_walkers=4*n, initial_scale=1e-4, verbose=verbose):
                if initial_pos is None: initial_pos = _initial_pos
                if self.is_fisher: 
                    if verbose: print ('Fisher matrix found: drawing initial conditions from multivariate normal')
                    self.pos = self._draw_in_flat_prior(lambda m: multivariate_normal(initial_pos, self.C_fisher, size=m), n_walkers, free_param_name, taylor=taylor)
                else:
                    initial_scale = asarray(initial_scale)
                    if initial_scale.ndim > 0 and initial_scale.size != len(initial_pos):
                        raise ValueError("initial_scale must be a scalar or have one entry per parameter")
                    self.pos = self._draw_in_flat_prior(lambda m: initial_pos + initial_scale * array(randn(m, len(initial_pos))), n_walkers, free_param_name, taylor=taylor)
                self.nwalkers, self.ndim = self.pos.shape
                sampler = emcee.EnsembleSampler(self.nwalkers, self.ndim, get_logp, vectorize=vectorize)
                if not 0 <= discard < num_samples:
                    raise ValueError("discard must satisfy 0 <= discard < num_samples")
                if vectorize: synchronize(get_logp(self.pos))
                if discard: sampler.run_mcmc(self.pos, discard, progress=verbose)
                start_sampling()
                sampler.run_mcmc(None if discard else self.pos, num_samples - discard, progress=verbose)
                stop_sampling(sampler.get_chain())
                extras = {'emcee_sampler': sampler}
                tau = array(sampler.get_autocorr_time(discard=discard, quiet=True)) # after burn-in (c is the window factor, not the thinning)
                if verbose: 
                    with printoptions(precision=0): print('autocorr time: ', tau)
                extras['tau'] = tau
                if return_extras: extras.update(chain_ess(sampler.get_chain(discard=discard, thin=1)))
                flat_samples = sampler.get_chain(discard = discard, thin = thin, flat = True)
                
                return flat_samples, extras

        elif sampler == 'zeus':
            import zeus
            from numpy.random import randn, multivariate_normal
            if verbose and vectorize: print("zeus: vectorized")
            def _get_p(initial_pos=None, num_samples=4000*n, discard=1000*n//4, thin=20*n, n_walkers=4*n, verbose=verbose):
                if initial_pos is None: initial_pos = _initial_pos
                if self.is_fisher: 
                    if verbose: print ('Fisher matrix found: drawing initial conditions from multivariate normal')
                    self.pos = self._draw_in_flat_prior(lambda m: multivariate_normal(initial_pos, self.C_fisher, size=m), n_walkers, free_param_name, taylor=taylor)
                else: self.pos = self._draw_in_flat_prior(lambda m: initial_pos + 1e-4 * array(randn(m, len(initial_pos))), n_walkers, free_param_name, taylor=taylor)
                self.nwalkers, self.ndim = self.pos.shape
                sampler = zeus.EnsembleSampler(self.nwalkers, self.ndim, get_logp, verbose=verbose, vectorize=vectorize)
                if not 0 <= discard < num_samples:
                    raise ValueError("discard must satisfy 0 <= discard < num_samples")
                if vectorize: synchronize(get_logp(self.pos))
                if discard: sampler.run_mcmc(self.pos, discard, progress=verbose)
                # Freeze the slice-scale tuning after the designated burn-in.
                sampler.tune = False
                start_sampling()
                sampler.run_mcmc(None if discard else self.pos, num_samples - discard, progress=verbose)
                stop_sampling(sampler.get_chain())
                chain = sampler.get_chain(discard = discard, thin = thin, flat = True)
                extras = {'zeus_sampler': sampler}
                if return_extras: extras.update(chain_ess(sampler.get_chain(discard=discard, thin=1)))
                return chain, extras

        elif sampler == 'nuts':
            # BlackJAX NUTS, window adaptation, chains vmapped (one jitted program), target whitened by the Fisher matrix at the starting point
            import jax, blackjax
            from datetime import date
            def _get_p(initial_pos=None, num_samples=2000, num_warmup=None, num_chains=16, target_accept=0.8, max_num_doublings=10, use_fisher=True, seed=None, verbose=verbose):
                """num_samples post-warm-up draws per chain (default warm-up max(500, num_samples // 4)); use_fisher whitens x = x0 + L z with L L^T the inverse Fisher matrix (cosmo_prior and CMB included), without it the scales span 1e-4 to 1 and the trees hit max_num_doublings"""
                if initial_pos is None: initial_pos = _initial_pos
                if num_warmup is None: num_warmup = max(500, num_samples // 4)
                x0 = np.asarray(initial_pos, dtype=float)
                if use_fisher: C = np.linalg.inv(self._fisher_with_prior(x0, taylor=taylor)); C = .5 * (C + C.T); self.is_fisher, self.C_fisher = True, C
                else: C = np.diag(np.full(n, 1e-8))
                Lc = np.linalg.cholesky(C)
                Lj, x0j = jax.numpy.asarray(Lc), jax.numpy.asarray(x0)
                logp_z = lambda z: get_logp(x0j + Lj @ z)
                ### initial positions: Fisher draws inside the flat prior (and Chebyshev boxes), off the -BIG plateau of _safe
                rng = np.random.default_rng(int(date.today().strftime("%Y%m%d")) if seed is None else seed)
                draw = lambda m: x0 + rng.standard_normal((m, n)) @ (Lc.T if use_fisher else 1e-4 * np.eye(n))
                p0 = self._draw_in_flat_prior(draw, num_chains, free_param_name, taylor=taylor)
                for _ in range(100):
                    bad = np.array([float(get_logp(x)) < -1e25 for x in p0]) # the -BIG plateau of _safe
                    if not bad.any(): break
                    p0[bad] = self._draw_in_flat_prior(draw, int(bad.sum()), free_param_name, taylor=taylor)
                z0 = jax.numpy.asarray(np.linalg.solve(Lc, (p0 - x0).T).T)
                keys = jax.random.split(jax.random.key(int(rng.integers(2**31))), 2 * num_chains)
                ### warm-up (step size and diagonal mass matrix in the whitened space), then the vmapped production loop
                def warm(key, z):
                    (state, par), _ = blackjax.window_adaptation(blackjax.nuts, logp_z, target_acceptance_rate=target_accept, max_num_doublings=max_num_doublings).run(key, z, num_steps=num_warmup)
                    return state, par
                def run(key, state, par):
                    kern = blackjax.nuts(logp_z, **{**par, "max_num_doublings": max_num_doublings}).step # static tree depth (par carries it traced)
                    def one(s, k): s, info = kern(k, s); return s, (s.position, s.logdensity, info.num_integration_steps, info.is_divergent, info.acceptance_rate)
                    return jax.lax.scan(one, state, jax.random.split(key, num_samples))[1]
                toc = tic()
                state, par = jax.jit(jax.vmap(warm))(keys[:num_chains], z0); jax.block_until_ready(state)
                walltime_warmup = tic() - toc
                if verbose: print('NUTS: %d chains, warm-up (%d steps, with compilation) done in %.2f sec.' % (num_chains, num_warmup, walltime_warmup))
                run_c = jax.jit(jax.vmap(run)).lower(keys[num_chains:], state, par).compile()
                start_sampling()
                pos, lp, nsteps, div, acc = run_c(keys[num_chains:], state, par)
                stop_sampling(pos)
                chain = np.swapaxes(np.asarray(pos), 0, 1) @ Lc.T + x0 # (num_samples, num_chains, n), back to the parameters
                extras = {'chain': chain, 'logp': np.asarray(lp).T, 'walltime_warmup': walltime_warmup, 'walltime_sampling': timing['sampling_seconds'],
                          'step_size': np.asarray(par['step_size']), 'leapfrog_mean': float(np.mean(nsteps)), 'acceptance_rate': float(np.mean(acc)), 'divergences': float(np.mean(div))}
                if verbose: print('NUTS: %d x %d draws in %.2f sec., %.1f leapfrog steps per draw, accept rate %.2f, frac divergent %.4f' % (num_samples, num_chains, extras['walltime_sampling'], extras['leapfrog_mean'], extras['acceptance_rate'], extras['divergences']))
                if return_extras: extras.update(chain_ess(chain), rhat=split_rhat(chain))
                return chain.reshape(-1, n), extras

        elif sampler == 'mclmc':
            import jax, blackjax
            import jax.numpy as jnp
            import numpy as onp
            from blackjax.adaptation.mclmc_adaptation import MCLMCAdaptationState
            from datetime import date
            
            def _get_p(
                initial_pos=None, 
                num_samples=25000*n, 
                num_adaptation=10000*n,
                num_chains=1,
                target_acceptance_rate=None,
                verbose=verbose,
                diagonal_preconditioning=True,
                use_fisher=True,
                desired_energy_var=5e-4,
                seed=None,
            ):
                if num_chains != 1:
                    raise ValueError('MCLMC currently supports num_chains=1 only')
                if not isinstance(num_adaptation, (int, onp.integer)) or num_adaptation < 10:
                    raise ValueError('MCLMC requires an integer num_adaptation >= 10')
                if not onp.isfinite(desired_energy_var) or desired_energy_var <= 0:
                    raise ValueError('desired_energy_var must be finite and positive')
                if target_acceptance_rate is not None:
                    import warnings
                    warnings.warn('MCLMC ignores target_acceptance_rate; use desired_energy_var instead.',
                                  FutureWarning, stacklevel=2)
                if initial_pos is None: 
                    initial_pos = _initial_pos
                initial_pos = jnp.asarray(initial_pos)

                # BlackJAX adds a metric-readjustment phase of phase2 / 3.
                # Multiples of three avoid version-dependent round/floor differences.
                phase2 = (num_adaptation * 3 // 10 if diagonal_preconditioning
                          else num_adaptation // 3)
                if diagonal_preconditioning:
                    phase2 -= phase2 % 3
                readjustment = phase2 // 3 if diagonal_preconditioning else 0
                phase1 = (num_adaptation - phase2 - readjustment) // 2
                phase3 = num_adaptation - phase1 - phase2 - readjustment

                initial_params = None
                if diagonal_preconditioning and use_fisher and getattr(self, 'is_fisher', False):
                    covariance = onp.asarray(self.C_fisher)
                    if (covariance.shape != (n, n) or not onp.all(onp.isfinite(covariance))
                            or onp.any(onp.diag(covariance) <= 0)):
                        raise ValueError('MCLMC needs a finite C_fisher with positive diagonal; '
                                         'set use_fisher=False to adapt without it')
                    initial_params = MCLMCAdaptationState(
                        L=jnp.sqrt(float(n)), step_size=0.25 * jnp.sqrt(float(n)),
                        inverse_mass_matrix=jnp.asarray(onp.diag(covariance)))
                
                rng_key = jax.random.key(seed if seed is not None else int(date.today().strftime("%Y%m%d")))
                rng_key, init_key, tune_key, sample_key = jax.random.split(rng_key, 4)
                
                if verbose:
                    print(f"MCLMC: Running adaptation for {num_adaptation} steps...")
                
                try:
                    initial_state = blackjax.mcmc.mclmc.init(
                        position=initial_pos, 
                        logdensity_fn=get_logp, 
                        rng_key=init_key
                    )
                    from inspect import signature
                    adaptation_parameters = signature(blackjax.mclmc_find_L_and_step_size).parameters
                    if "logdensity_fn" in adaptation_parameters:
                        kernel = blackjax.mcmc.mclmc.build_kernel(
                            integrator=blackjax.mcmc.integrators.isokinetic_mclachlan,
                        )
                    else:
                        kernel = lambda inverse_mass_matrix: blackjax.mcmc.mclmc.build_kernel(
                            logdensity_fn=get_logp,
                            integrator=blackjax.mcmc.integrators.isokinetic_mclachlan,
                            inverse_mass_matrix=inverse_mass_matrix,
                        )
                    
                    # Find L and step_size using the adaptation function
                    adaptation_kwargs = {
                        "mclmc_kernel": kernel,
                        "num_steps": num_adaptation,
                        "state": initial_state,
                        "rng_key": tune_key,
                        "diagonal_preconditioning": diagonal_preconditioning,
                        "desired_energy_var": desired_energy_var,
                        "params": initial_params,
                        "frac_tune1": phase1 / num_adaptation,
                        "frac_tune2": phase2 / num_adaptation,
                        "frac_tune3": phase3 / num_adaptation,
                    }
                    if "logdensity_fn" in adaptation_parameters:
                        adaptation_kwargs["logdensity_fn"] = get_logp
                    adaptation_result = blackjax.mclmc_find_L_and_step_size(**adaptation_kwargs)
                    
                    adapted_state, mclmc_params = adaptation_result[:2]
                    adaptation_steps = (int(adaptation_result[2]) if len(adaptation_result) == 3
                                        else num_adaptation)
                    
                    L_adapted = mclmc_params.L
                    step_size_adapted = mclmc_params.step_size
                    
                    if verbose:
                        print(f"MCLMC: Adaptation successful...")
                
                except Exception as e:
                    if verbose:
                        print(f"MCLMC: Adaptation failed: {e}")
                        print("Try upgrading BlackJAX to 1.3 or later")
                    raise e
                
                # Create the final MCLMC kernel with adapted parameters
                final_mclmc = blackjax.mclmc(
                    get_logp,
                    L=L_adapted,
                    step_size=step_size_adapted,
                    inverse_mass_matrix=mclmc_params.inverse_mass_matrix,
                )
                
                if verbose:
                    print(f"MCLMC: Running sampling for {num_samples} steps...")
                
                # Generate keys outside of JIT-compiled function
                keys = jax.random.split(sample_key, num_samples)
                
                @jax.jit
                def sampling_loop(keys, initial_state):
                    def one_step(state, rng_key):
                        new_state, info = final_mclmc.step(rng_key, state)
                        return new_state, (new_state.position, info)
                    
                    final_state, (positions, infos) = jax.lax.scan(
                        one_step, initial_state, keys
                    )
                    return positions, infos
                
                jax.block_until_ready((keys, adapted_state))
                compiled_loop = sampling_loop.lower(keys, adapted_state).compile()
                start_sampling()
                positions, infos = compiled_loop(keys, adapted_state)
                jax.block_until_ready((positions, infos))
                stop_sampling(positions)
                
                if verbose:
                    print(f"MCLMC: Sampling completed...")
                
                extras = chain_ess(positions) if return_extras else {}
                if return_extras:
                    extras.update(L=float(L_adapted), step_size=float(step_size_adapted),
                                  inverse_mass_matrix=onp.asarray(mclmc_params.inverse_mass_matrix),
                                  adaptation_steps=adaptation_steps)
                return positions, extras

        elif sampler == 'nautilus':
            from nautilus import Prior, Sampler
            from random import choices
            def _get_p(initial_pos=None, max_calls=None, prior_dict=None, verbose=verbose):
                if initial_pos is None: initial_pos = _initial_pos
                prior, proposal = Prior(), None
                if prior_dict is not None:
                    for name in free_param_name: prior.add_parameter(name, dist=prior_dict[name])
                elif self.is_fisher: 
                    if verbose: print ('Fisher matrix found: setting Nautilus prior to Gaussians with width F^{-1/2} x 3 (divided out of the likelihood: get_logp holds the priors)')
                    from scipy.stats import norm
                    proposal = [norm(loc=initial_pos[i], scale=3 * self.C_fisher[i,i]**.5) for i in range(len(free_param_name))]
                    for name, dist in zip(free_param_name, proposal): prior.add_parameter(name, dist=dist)
                else:
                    if verbose: print("Warning: using default prior of [-5, 5] for all parameters - note for Nautilus this is not recommended and will likely lead to NaNs")
                    for name in free_param_name: prior.add_parameter(name, dist=(-5,5))

                def loglkl_wrapper(param_dict):
                    param_pos = [param_dict[key] for key in free_param_name]
                    logp = get_logp(param_pos)
                    if proposal is not None: logp = logp - np.sum([dist.logpdf(x) for dist, x in zip(proposal, param_pos)]) # the posterior is prior x likelihood: the Gaussian sampling prior is not part of it
                    return logp
            
                sampler = Sampler(prior, loglkl_wrapper)
                timing['setup_seconds'] = configuration_seconds + tic() - timing['call_start']
                if max_calls:
                    sampler.run(verbose=verbose, n_like_max = max_calls)
                else:
                    sampler.run(verbose=verbose)
                samples, log_w, log_l = sampler.posterior()

                random_idx = choices(range(len(log_w)), weights=exp(log_w), k=500*n)
                samples = samples[random_idx]
                
                extras = {'nautilus_sampler': sampler}
                if return_extras:
                    ess = float(sampler.n_eff)
                    extras.update(ess=ess, ess_min=ess, ess_kind='importance',
                                  ess_reliable=None)
                return samples, extras
        else:
            raise Exception('sampler %s not recognized, please choose between emcee, zeus, nuts, mclmc, fisher, or nautilus' % sampler)

        configuration_seconds = tic() - set_started if time_sampler else None

        def get_p(**kwargs):
            timing.clear()
            if time_sampler: timing['call_start'] = tic()
            samples, extras = _get_p(**kwargs, **options)
            if debiasing: samples = samples + self.bias
            if time_sampler and taylor and getattr(getattr(self, 'T', None), 'box', None): self._check_box(samples, free_param_name)
            synchronize(samples)
            if is_jax: clear_caches() # useful if we want to do consecutive runs
            total_seconds = configuration_seconds + tic() - timing['call_start'] if time_sampler else None
            if return_extras:
                extras.setdefault('ess', None)
                extras.setdefault('ess_min', None)
                extras.setdefault('ess_kind', None)
                extras.setdefault('ess_reliable', None)
                extras.update(setup_seconds=timing.get('setup_seconds', configuration_seconds),
                              sampling_seconds=timing.get('sampling_seconds'),
                              total_seconds=total_seconds)
                extras['ess_per_sec'] = efficiency(extras['ess_min'], total_seconds)
                extras['ess_per_sampling_sec'] = efficiency(extras['ess_min'], extras['sampling_seconds'])
                return samples, free_param_name, extras
            else: return samples, free_param_name

        self.get_p = get_p

        return

    def set_minimizer(self, minimizer='', cosmo_prior=False, ext_probe=False, ext_loglkl=None, jax_jit=False, emulate: bool | None = None, taylor=False, taylor_order=3, parameter_bounds=None, options={}, verbose=True):
        """Set ``self.get_maxp(initial_pos=None)``, which minimises chi2 = -2 log p (marginalised EFT parameters profiled), stores the best fit in
        l['maxp_pos'] and returns (chi2, bestfit, free_param_name). minimizer: 'minuit' (MIGRAD; bounds from parameter_bounds, else the hard bounds
        (flat prior, Chebyshev boxes), else positive omega_b, omega_cdm, h, H0, A_s, sigma8), 'minuit_jax' (the same with one jitted value and
        gradient), 'adam' (optax), 'scipy.optimize' (BFGS, unbounded) or 'onestep' (the chi2 at the initial position)."""
        # currently we are not jitting the minimizer itself. could eventually also consider that. 
        
        if verbose: print("----- minimisation with %s -----" % minimizer)
        if minimizer == 'minuit_jax' and not is_jax:
            raise ValueError("minuit_jax requires JAX mode. Enable JAX or use 'minuit'.")
        if taylor and not self.need_cosmo_update:
            if verbose: print ('warning: fix cosmo: taylor irrelevant; switching off')
            taylor = False

        get_logp, _initial_pos, free_param_name = self.init(minimize=True, cosmo_prior=cosmo_prior, ext_probe=ext_probe, ext_loglkl=ext_loglkl, jax_jit=jax_jit, emulate=emulate, taylor=taylor, taylor_order=taylor_order, warmup=minimizer not in ('minuit_jax', 'adam'), verbose=verbose) # these compile value_and_grad instead
        n = len(free_param_name)

        def chi2(params): return -2. * get_logp(params)

        if minimizer == 'onestep': # simply return the global chi2 on the provided initial position
            print ('... just computing the chi2 on initial position')
            def _get_maxp(initial_pos=None): 
                if initial_pos is None: initial_pos = _initial_pos
                return chi2(initial_pos), initial_pos
        
        if minimizer == 'scipy.optimize':
            if is_jax: from jax.scipy.optimize import minimize
            else: from scipy.optimize import minimize
            def _get_maxp(initial_pos=None): 
                if initial_pos is None: initial_pos = _initial_pos
                m = minimize(chi2, initial_pos, method="BFGS", tol=1e-5)
                return m.fun, m.x

        if minimizer in ('minuit', 'minuit_jax'):
            from iminuit import minimize
            fun, jac = chi2, None
            if minimizer == 'minuit_jax': # one compiled program for chi2 and its gradient (memoised on x: MIGRAD asks for both at the same points; its line-search value-only calls then also pay the gradient, cheaper than a second compile)
                vg, last = jax.jit(jax.value_and_grad(chi2)), {}
                def _vg(x):
                    x = np.asarray(x, dtype=float)
                    if 'x' not in last or not np.array_equal(last['x'], x): v, g = vg(array(x)); last.update(x=x.copy(), v=float(v), g=np.asarray(g, dtype=float))
                    return last['v'], last['g']
                fun, jac = lambda x: _vg(x)[0], lambda x: _vg(x)[1]
            positive_cosmo = {'omega_b', 'omega_cdm', 'h', 'H0', 'A_s', 'sigma8', 'sigma_8'}
            lower = np.finfo(float).tiny
            if parameter_bounds is None: parameter_bounds = {}
            hard = self._hard_bounds(taylor)
            bounds = [tuple(parameter_bounds[name]) if name in parameter_bounds else tuple(hard[name]) if name in hard else (lower, None) if name in positive_cosmo else (None, None) for name in free_param_name]
            def _get_maxp(initial_pos=None): 
                if initial_pos is None: initial_pos = _initial_pos
                m = minimize(fun, initial_pos, bounds=bounds, jac=jac)
                return m['fun'], m['x']

        if minimizer == 'adam':
            if not is_jax: raise Exception('To use optax, switch to jax-mode!')
            import optax
            def _get_maxp(initial_pos=None, steps=1000*(n+10), lr=1e-3, tolerance=1e-4, patience=10*(n+10)):
                if initial_pos is None: initial_pos = _initial_pos
                opt, vg = optax.adam(lr), jax.jit(jax.value_and_grad(chi2)) # one compiled program for chi2 and its gradient
                params, opt_state, prev_chi2, no_improvement_steps = initial_pos, opt.init(initial_pos), None, 0
                for step in range(steps):
                    current_chi2, grads = vg(params)
                    if prev_chi2 is not None and abs(prev_chi2 - current_chi2) < tolerance:
                        no_improvement_steps += 1
                        if no_improvement_steps >= patience: print(f"Stopping at step {step} due to chi2 plateauing."); break
                    else: no_improvement_steps = 0 # reset if improvement is seen
                    prev_chi2 = current_chi2
                    updates, opt_state = opt.update(grads, opt_state); params = optax.apply_updates(params, updates)
                else: current_chi2 = vg(params)[0] # the chi2 of the last update
                return current_chi2, params
        
        def get_maxp(initial_pos=None):
            chi2, maxp = _get_maxp(initial_pos=initial_pos)
            self.l['maxp_pos'] = {key: val for key, val in zip(free_param_name, maxp)} # useful to store for a next run 
            if is_jax: clear_caches() # if we want to do consecutive runs
            return chi2, maxp, free_param_name
        
        self.get_maxp = get_maxp

        return 
    
    def set_debiasing(self, hessian_type='H', cosmo_prior=False, ext_probe=False, ext_loglkl=None, taylor=False, verbose=True):
        """Debiasing shift self.bias = H^-1 grad(log det H) / 2 at the best fit, H minus the Hessian of log p of type hessian_type (eigenvalues
        floored at 1e-10 of the largest); added to the samples by get_p."""
        if verbose: print ('Computing debiasing...')
        if 'maxp_pos' not in self.l: raise Exception('No best-fit values found to compute debiasing. Please first perform a minimization. ')
        _, p = self.get_param_name_and_pos()
        # if 'H' in hessian_type: self.set_model_cache(verbose=verbose)

        # def _H(params): 
        #     return - hessian(self._logp)(params, cosmo_prior=cosmo_prior, ext_probe=ext_probe, ext_loglkl=ext_loglkl, taylor=taylor, hessian_type=hessian_type) 
        # def _logdetH(params):
        #     H = _H(params)
        #     sign, logdetH = slogdet(H)
        #     return sign * logdetH
        
        # toc = tic() 
        # self.bias = 0.5 * einsum('ar,r->a', linalg.inv(_H(p)), jacfwd(_logdetH)(p)) ### This is just first order the taylor expansion of log(sqrt(det H))
        # elapse_time = tic() - toc  

        """Inversion with clipped zero-eigenvalue (if applicable)"""
        def _sym(A): return 0.5 * (A + A.T)
        def _regularized_eigh(H, rcond=1e-10):
            H = _sym(H)
            evals, evecs = linalg.eigh(H)
            scale = maximum(npmax(abs(evals)), 1.0)
            floor = rcond * scale
            evals_clipped = maximum(evals, floor)
            return evals_clipped, evecs
        def _H(params):
            return - _sym(hessian(self._logp)(params, cosmo_prior=cosmo_prior, ext_probe=ext_probe, ext_loglkl=ext_loglkl, taylor=taylor, hessian_type=hessian_type))
        def _logdetH(params):
            evals, _ = _regularized_eigh(_H(params))
            return sum(log(evals))
        
        toc = tic() 
        evals, evecs = _regularized_eigh(_H(p))
        g = jacfwd(_logdetH)(p)
        self.bias = 0.5 * (evecs @ ((evecs.T @ g) / evals))
        elapse_time = tic() - toc  
        if verbose: print ('Debiasing computed in %.3f sec.' % (elapse_time))
        return 

    def set_model_cache(self, verbose=True):
        """Evaluate the likelihood at the best fit (without JAX) and cache its model (`Likelihood.set_model_cache`), read by the 'H' measure."""
        if verbose: print ('Caching model best-fit')
        if 'maxp_pos' not in self.l: raise Exception('No best-fit values found to compute H-measure. Please first perform a minimization. ')
        self.L.c['cache'] = True
        get_logp = self.set_logp(jax_jit=False, measure=False, vectorize=False, taylor=False, verbose=False) # important to reset the likelihood in no-jax to avoid tracing issue
        _ = get_logp(array(list(self.l['maxp_pos'].values()))) # setting Likelihood on the mode
        self.L.set_model_cache() # storing the theory model evaluated on the mode for potential future usage
        self.L.c['cache'] = False # turning off in future calls of self.L
        return 

    def set_emu(self, emulate: bool, verbose=True):
        """Switch the emulator of every correlator on or off (reloading its engines when it changes)."""
        for i in range(self.L.nsky): 
            if self.L.correlator_sky[i].c['with_emu'] == emulate: # no need to reload_engines if already well setup
                pass
            else: 
                self.L.correlator_sky[i].c['with_emu'] = emulate
                self.L.correlator_sky[i].load_engines()
                if verbose and i == 0: 
                    if emulate: print ('Emulator: on')
                    else: print ('Emulator: off')
        return 
    
    def plot_bestfit(self, verbose=True):
        """Write (and with verbose, show) the best-fit plot at maxp_pos."""
        if verbose: print ('Creating best-fit plot')
        if 'maxp_pos' not in self.l: raise Exception('No best-fit values found to generate best-fit plot. Please first perform a minimization. ')
        if self.L.marg_lkl: self.L.c["get_maxlkl"] = True
        self.L.c['write'].update({'save': True, 'plot': True}) # to write the best-fit plot to file
        if verbose: self.L.c['write']['show'] = True 
        get_logp = self.set_logp(jax_jit=False, measure=False, vectorize=False, taylor=False, verbose=False) # important to reset the likelihood in no-jax to avoid tracing issue
        _ = get_logp(array(list(self.l['maxp_pos'].values()))) # setting Likelihood on the mode
        self.L.write() # writing the best-fit plot to file
        self.L.c['write'].update({'save': False, 'plot': False, 'show': False}) # turning off in future calls of self.L
        return
    
    def set_fake(self, sample_fake=False, options={}, verbose=True):
        """Write noiseless fake data from the best-fit model; with sample_fake, the next fits use them, with the EFT prior means moved to the
        best-fit values. Returns those EFT parameters ({name: [value per sky]}) with sample_fake, else None."""
        if verbose: print ('Generating noiseless fake data from model best-fit')
        if 'maxp_pos' not in self.l: raise Exception('No best-fit values found to generate fake data. Please first perform a minimization. ')
        if self.L.marg_lkl: self.L.c["get_maxlkl"] = True
        self.L.c['write']['fake'] = True 
        get_logp = self.set_logp(jax_jit=False, measure=False, vectorize=False, taylor=False, verbose=False) # resetting the likelihood in no-jax to avoid tracing issue (so can't use taylor; measure irrelevant)
        _ = get_logp(array(list(self.l['maxp_pos'].values()))) # setting Likelihood on the mode
        self.L.write() # writing to file the fake data
        self.L.c['write']['fake'] = False # turning off in future calls of self.L
        p = None # EFT parameters at the mode, returned when sample_fake
        if sample_fake:
            if verbose: print ('Future sampling set on fake data from best-fit (w/ EFT prior centred on best-fit)')
            self.likelihood_config['data_file'] = 'fake_%s.h5' % self.L.c['write']['out_name'] # replacing original data to fake data (as written by _io_output)
            self.likelihood_config['data_path'] = self.L.c['write']['out_path']
            p = self.L.get_eft_parameters(in_eft_prior_format=True)
            for k, v in p.items(): 
                if k in self.likelihood_config['eft_prior']: self.likelihood_config['eft_prior'][k]['mean'] = np.log(v).tolist() if self.likelihood_config['eft_prior'][k]['type'] == 'lognormal' else v # lognormal: mean of log(b)
            fixed_nuisance = self.L.fixed_nuisance
            self.L = Likelihood(self.likelihood_config, verbose=verbose) # resetting likelihood
            self.L.fixed_nuisance = fixed_nuisance
            if not self.need_cosmo_update: self.set_need_cosmo_update() # when not varying the cosmology, computing at least once the cosmology-dependent pieces 
            else: _ = self.set_logp(jax_jit=False, measure=False, vectorize=False, taylor=False, verbose=False)(array(list(self.l['maxp_pos'].values()))) # the new correlators hold a bird, which a cached surrogate (self.T) fills
        return p

    def set_taylor(self, f, bird_correlator=True, log_measure=False, taylor_order=3, verbose=True): 
        """Surrogate of f around the best fit, self.T for the birds (bird_correlator) or self.T_logm for the log-measure (log_measure), kept when
        the existing one has the same expansion point (birds: and Chebyshev specification) and rebuilt otherwise."""
        to_set = True
        if bird_correlator: T_engine = 'T'
        elif log_measure: T_engine = 'T_logm' 
        if hasattr(self, T_engine):
            # fiducial_cosmo = array([val for (key, val) in self.l['maxp_pos'].items() if key in self.l['free_cosmo_name']])
            if bird_correlator: 
                x0 = array([self.l['maxp_pos'][key] for key in self.l['free_cosmo_name']])
                fixed_nodes = set(self._chebyshev_names()) == set(self.l['free_cosmo_name']) <= set(getattr(self, 'chebyshev_bounds', None) or {}) # all on nodes in fixed boxes: independent of x0
                if (fixed_nodes or array_equal(self.T.x0, x0)) and getattr(self.T, 'spec', None) == self._chebyshev_spec():
                    to_set = False
                    if verbose: print ('Taylor expansion found, with no update in fiducials: using existing.' )
                else: 
                    if verbose: print ('Taylor expansion found, but update in fiducials: re-computing.')
            elif log_measure: 
                x0 = array(list(self.l['maxp_pos'].values()))
                if array_equal(self.T_logm.x0, x0): 
                    to_set = False
                    if verbose: print ('Taylor expansion found, with no update in fiducials: using existing.' )
                else: 
                    if verbose: print ('Taylor expansion found, but update in fiducials: re-computing.')
        if to_set: self._set_taylor(f, bird_correlator=bird_correlator, log_measure=log_measure, taylor_order=taylor_order, verbose=verbose)
        return 

    def _set_taylor(self, f, bird_correlator=True, log_measure=False, taylor_order=3, verbose=True): # order 3 ok, order 2 mainly for testing (= Fisher)
        """Build the surrogate around maxp_pos (else the fiducials): Taylor expansion of order taylor_order (jacfwd or serial jvp with a JAX engine,
        else finite differences), or Chebyshev interpolation in the 'chebyshev' parameters of Taylor expansions in the others."""
        if verbose: 
            if bird_correlator: words = 'cosmology-dependent correlator pieces'
            elif log_measure: words = 'log-measure'
            else: words = ''
            print ('Taylor: expanding %s...' % words)
        if 'maxp_pos' not in self.l: 
            # raise Exception('No best-fit values found to Taylor-expand around. Please first perform a minimization. ')
            if verbose: print ("Taylor: no best-fit values found --- using provided fiducial values instead")
            # fiducial_cosmo = array([val for (key, val) in self.l['cosmo'].items() if key in self.l['free_cosmo_name']])
            name, pos = self.get_param_name_and_pos(verbose=False) # in the order the log-posterior reads: free cosmo, free nuisance, CMB block
            self.l['maxp_pos'] = {key: val for key, val in zip(name, pos)}
        else: 
            if verbose: print ("Taylor: best-fit values found --- using them as fiducials")
        # fiducial_cosmo = array([val for (key, val) in self.l['maxp_pos'].items() if key in self.l['free_cosmo_name']])
        if bird_correlator: x0 = array([self.l['maxp_pos'][key] for key in self.l['free_cosmo_name']])
        elif log_measure: x0 = array(list(self.l['maxp_pos'].values()))

        toc = tic() 
        multi_indices = None
        if self.l['boltzmann'] in JAX_ENGINES: # JAX-differentiable Boltzmann code
            def compute_taylor_terms_jax(f, x, max_order, return_size_per_sky=False):
                assert max_order >= 0, "Order must be ≥ 0"

                def current(z):
                    if return_size_per_sky:
                        value, sizes = f(z, return_size_per_sky=True)
                    else:
                        value, sizes = f(z), None
                    return value, ((value,), sizes)

                indices = [[()]]
                previous = [()]
                for order in range(1, max_order+1):
                    current_jacfwd = jacfwd(current, has_aux=True)
                    current_indices = list(combinations_with_replacement(range(x.size), order))
                    indices.append(current_indices)

                    if order == 1:
                        def current(z, current_jacfwd=current_jacfwd):
                            derivative, (lower, sizes) = current_jacfwd(z)
                            return derivative, (lower + (derivative,), sizes)
                    else:
                        lookup = {index: i for i, index in enumerate(previous)}
                        selectors = [(lookup[index[:-1]], index[-1]) for index in current_indices]
                        def current(z, current_jacfwd=current_jacfwd, selectors=selectors):
                            derivative, (lower, sizes) = current_jacfwd(z)
                            derivative = stack([derivative[..., i, axis] for i, axis in selectors], axis=-1)
                            return derivative, (lower + (derivative,), sizes)
                    previous = current_indices

                _, (terms, sizes) = current(x)
                return list(terms), indices, sizes

            def compute_taylor_terms_jax_serial(f, x, max_order, return_size_per_sky=False):
                from jax import device_get, jvp

                assert max_order >= 0, "Order must be ≥ 0"

                if return_size_per_sky:
                    value, sizes = f(x, return_size_per_sky=True)
                else:
                    value, sizes = f(x), None

                terms, indices = [value], [[()]]
                directions = eye(x.size)
                for order in range(1, max_order+1):
                    current_indices = list(combinations_with_replacement(range(x.size), order))
                    derivatives = []
                    for index in current_indices:
                        current = lambda z: f(z)
                        for axis in index:
                            previous = current
                            tangent = directions[axis]
                            current = lambda z, previous=previous, tangent=tangent: jvp(previous, (z,), (tangent,))[1]
                        # Synchronize each direction before starting the next one.
                        derivatives.append(device_get(current(x)))
                    terms.append(stack(derivatives, axis=-1))
                    indices.append(current_indices)
                return terms, indices, sizes

            taylor_ad_mode = getattr(self, 'taylor_ad_mode', 'jacfwd')
            def build(f, x): return (compute_taylor_terms_jax_serial if taylor_ad_mode == 'serial_jvp' else compute_taylor_terms_jax)(f, x, taylor_order, return_size_per_sky=bird_correlator)
        else: # Using finite difference
            def build(f, x): return diff_all(f, x, max_order=taylor_order), None, (f(x, return_size_per_sky=True)[1] if bird_correlator else None) # , epsilon=array([3., 4., 5.])*1e-3) #2.e-2 * fiducial_cosmo) # stable stepsize

        class Taylor():
            """Taylor expansion about x0: fn the derivative tensors of orders 0 to 5, or, with multi_indices, the derivatives per multi-index."""
            def __init__(self, x0, fn, multi_indices=None):
                
                self.x0, self.fn, self.multi_indices = x0, fn, multi_indices
                self.order = len(fn)-1
                
                if self.multi_indices is None:
                    self.op1 = einsum_path('a,...a->...', x0, fn[1], optimize='optimal')[0]
                    if self.order >= 2: self.op2 = einsum_path('a,b,...ab->...', x0, x0, fn[2], optimize='optimal')[0]
                    if self.order >= 3: self.op3 = einsum_path('a,b,c,...abc->...', x0, x0, x0, fn[3], optimize='optimal')[0]
                    if self.order >= 4: self.op4 = einsum_path('a,b,c,d,...abcd->...', x0, x0, x0, x0, fn[4], optimize='optimal')[0]
                    if self.order >= 5: self.op5 = einsum_path('a,b,c,d,e,...abcde->...', x0, x0, x0, x0, x0, fn[5], optimize='optimal')[0]

            def compute(self, x): 
                da = x - self.x0
                if self.multi_indices is not None:
                    f = self.fn[0]
                    for derivative, indices in zip(self.fn[1:], self.multi_indices[1:]):
                        weights = []
                        for index in indices:
                            weight = 1.
                            for axis in index: weight *= da[axis]
                            for axis in set(index): weight /= factorial(index.count(axis))
                            weights.append(weight)
                        f += einsum('...u,u->...', derivative, stack(weights), optimize=True)
                elif self.order == 1:
                    f0, f1 = self.fn
                    f = f0 + einsum('a,...a->...', da, f1, optimize=self.op1) 
                elif self.order == 2: 
                    f0, f1, f2 = self.fn
                    f = f0 + einsum('a,...a->...', da, f1, optimize=self.op1) + .5 * einsum('a,b,...ab->...', da, da, f2, optimize=self.op2) 
                elif self.order == 3: 
                    f0, f1, f2, f3 = self.fn
                    f = f0 + einsum('a,...a->...', da, f1, optimize=self.op1) + .5 * einsum('a,b,...ab->...', da, da, f2, optimize=self.op2) + 1/6. * einsum('a,b,c,...abc->...', da, da, da, f3, optimize=self.op3)
                elif self.order == 4:
                    f0, f1, f2, f3, f4 = self.fn
                    f = f0 + einsum('a,...a->...', da, f1, optimize=self.op1) + .5 * einsum('a,b,...ab->...', da, da, f2, optimize=self.op2) + 1/6. * einsum('a,b,c,...abc->...', da, da, da, f3, optimize=self.op3) + 1/24. * einsum('a,b,c,d,...abcd->...', da, da, da, da, f4, optimize=self.op4)    
                elif self.order == 5:
                    f0, f1, f2, f3, f4, f5 = self.fn
                    f = f0 + einsum('a,...a->...', da, f1, optimize=self.op1) + .5 * einsum('a,b,...ab->...', da, da, f2, optimize=self.op2) + 1/6. * einsum('a,b,c,...abc->...', da, da, da, f3, optimize=self.op3) + 1/24. * einsum('a,b,c,d,...abcd->...', da, da, da, da, f4, optimize=self.op4) + + 1/120. * einsum('a,b,c,d,e,...abcde->...', da, da, da, da, da, f5, optimize=self.op5)    
                return f

        class Chebyshev():
            """Tensor-product Chebyshev interpolation in the parameters ic, of Taylor expansions in the parameters it held at each node"""
            def __init__(self, x0, taylor, ic, it, nodes, box):
                self.x0, self.taylor, self.ic, self.it, self.nodes, self.box = x0, taylor, array(ic), array(it, dtype=int), nodes, box
                self.den = [np.array([np.prod(np.delete(xn[k] - xn, k)) for k in range(len(xn))]) for xn in nodes] # Lagrange denominators

            def weights(self, xc): # products of 1D Lagrange basis polynomials, in the order of the node grid
                w = array([1.])
                for d, (xn, den) in enumerate(zip(self.nodes, self.den)):
                    l = stack([prod(stack([xc[d] - xn[j] for j in range(len(xn)) if j != k])) for k in range(len(xn))]) / den
                    w = (w[:, None] * l[None, :]).reshape(-1)
                return w

            def compute(self, x): return einsum('n,n...->...', self.weights(x[self.ic]), self.taylor.compute(x[self.it]))

        class TaylorBird():
            """Surrogate of the concatenated birds of all skies: compute(x) evaluates it at the free cosmology, set(L) unravels it into the correlators (and BAO alphas)."""
            def __init__(self, surrogate, size_per_sky, bao_size_per_sky, spec):
                self.surrogate, self.x0, self.box, self.spec = surrogate, surrogate.x0, getattr(surrogate, 'box', {}), spec
                self.size_per_sky = size_per_sky
                self.bao_size_per_sky = bao_size_per_sky

            def compute(self, x):
                self.bird_1D = self.surrogate.compute(x)
                return

            def set(self, L):
                idx = 0
                for i, s in enumerate(self.size_per_sky): 
                    nbao = self.bao_size_per_sky[i]
                    stop = idx + s
                    L.correlator_sky[i].bird.unravel(self.bird_1D[idx:stop - nbao])
                    if nbao: L.alpha_sky[i] = self.bird_1D[stop - nbao:stop]
                    idx += s
                return

        def make(fn, multi_indices, size_per_sky, grid=None):
            """Bird surrogate: Taylor expansion, or Chebyshev interpolation of Taylor expansions (grid from _build_chebyshev)"""
            bao_size_per_sky = [(1 if d['bao_rec_fid'].get('iso', False) else 2) for d in self.L.d_sky] if self.L.c.get('with_bao_rec', False) else [0] * self.L.nsky
            surrogate = Chebyshev(x0, Taylor(x0[array(grid['it'], dtype=int)], fn, multi_indices=multi_indices), **grid) if grid else Taylor(x0, fn, multi_indices=multi_indices)
            return TaylorBird(surrogate, size_per_sky, bao_size_per_sky, self._chebyshev_spec())

        cheb = self._chebyshev_names() if bird_correlator else []
        if cheb: # box sigma: the last staged-minimisation Fisher at this best fit; else, without a JAX-differentiable Boltzmann code, the Fisher of a coarse surrogate on CHEBYSHEV_BOUNDS
            sigma, explicit, staged = None, getattr(self, 'chebyshev_bounds', None) or {}, getattr(self, 'staged_sigma', None)
            xm, free_box = np.asarray(list(self.l['maxp_pos'].values()), dtype=float), any(k not in explicit for k in cheb)
            if free_box and staged is not None and staged[0].shape == xm.shape and np.array_equal(staged[0], xm): sigma = staged[1]
            elif free_box and self.l['boltzmann'] not in JAX_ENGINES:
                if not is_jax: warnings.warn('Chebyshev boxes from CHEBYSHEV_BOUNDS: their Fisher sigma (coarse surrogate) needs the JAX backend.')
                else:
                    self.T = make(*self._build_chebyshev(f, x0, cheb, build, coarse=getattr(self, 'chebyshev_coarse_nodes', 5), verbose=verbose))
                    sigma = self._box_sigma(xm, taylor=True)
            fn, multi_indices, size_per_sky, grid = self._build_chebyshev(f, x0, cheb, build, sigma=sigma, verbose=verbose)
        else: fn, multi_indices, size_per_sky = build(f, x0)
        elapse_time = tic() - toc   # ... timing ends
        if verbose: print ('Taylor: %s computed in %.3f sec.' % ('Chebyshev nodes (Taylor order %s in the other parameters)' % taylor_order if cheb else 'derivatives up to order %s' % taylor_order, elapse_time))

        if bird_correlator: self.T = make(fn, multi_indices, size_per_sky, grid if cheb else None)
        elif log_measure: self.T_logm = Taylor(x0, fn, multi_indices=multi_indices)
        return

    def _draw_in_flat_prior(self, draw, n, names, taylor=False, max_tries=1000):
        """n initial walkers from draw(m), redrawing those outside the flat prior (and Chebyshev boxes): there the logp is a flat -BIG plateau (_safe), on which ensemble moves drift away"""
        pos, box = np.array(draw(n)), self._bound_indices(names, taylor)
        for _ in range(max_tries):
            out = np.zeros(n, bool)
            for i, c, lo, hi in box: v = pos[:, i] @ np.array(c, dtype=float); out |= (v < lo) | (v > hi)
            if not out.any(): return pos
            pos[out] = np.asarray(draw(int(out.sum())))
        raise ValueError('Could not draw the initial walkers inside the flat prior %s' % self._hard_bounds(taylor))

    def _hard_bounds(self, taylor=False):
        """Flat-prior box, narrowed to the Chebyshev boxes (outside which the interpolation is meaningless) when the surrogate is used"""
        return {**self.flat_prior, **(getattr(getattr(self, 'T', None), 'box', None) or {} if taylor else {})}

    def _bound_indices(self, names, taylor=False):
        """[(indices, coefficients, low, high)] of the hard bounds, linear forms of the parameters names: a key 'p1+p2' bounds the sum (a free parameter of that name, sampled sum,
        directly); a term that is the derived last term of a sampled sum (wa_fld = (w0_fld+wa_fld) - w0_fld) is expanded; keys on parameters that are neither free nor derived are ignored"""
        out = []
        for k, (lo, hi) in self._hard_bounds(taylor).items():
            c = {names.index(k): 1.} if k in names else {}
            for p in ([] if k in names else k.split('+')):
                s = next((n for n in names if '+' in n and n.split('+')[-1] == p and all(q in names for q in n.split('+')[:-1])), None)
                if p in names: c[names.index(p)] = c.get(names.index(p), 0.) + 1.
                elif s is not None:
                    for q, w in [(s, 1.)] + [(q, -1.) for q in s.split('+')[:-1]]: c[names.index(q)] = c.get(names.index(q), 0.) + w
                else: c = None; break
            if c: out.append((list(c), list(c.values()), lo, hi))
        return out

    def _check_box(self, samples, names, width=.05, tol=.01):
        """Warn when more than tol of the samples lie within width of a Chebyshev box edge (edges on the flat prior excepted): the box then cuts the posterior"""
        for k, (lo, hi) in self.T.box.items():
            x, w, flat = np.asarray(samples)[:, names.index(k)], width * (hi - lo), self.flat_prior.get(k, [None, None])
            near = np.mean(((x < lo + w) & (lo != flat[0])) | ((x > hi - w) & (hi != flat[1])))
            if near > tol: warnings.warn(f"{100*near:.1f}% of the samples lie near the Chebyshev box edges of {k} {[lo, hi]}: increase its chebyshev_nsigma.")

    def _chebyshev_names(self):
        """Free cosmological parameters interpolated on Chebyshev nodes rather than Taylor-expanded (run config 'chebyshev': a list, or 'all')"""
        c, names = getattr(self, 'chebyshev', None) or [], self.l['free_cosmo_name']
        if c == 'all': return list(names)
        unknown = [k for k in c if k not in names]
        if unknown: raise ValueError(f"Chebyshev parameters {unknown} are not free cosmological parameters {names}.")
        return [k for k in names if k in c]

    def _chebyshev_spec(self):
        """((name, nodes, nsigma), ...) and explicit boxes: the Taylor cache is rebuilt when they change. Nodes (default CHEBYSHEV_NODES, else 5) and nsigma (default 3) are numbers or per-name dicts (completed by the defaults)"""
        n, ns, b = getattr(self, 'chebyshev_nodes', None) or {}, getattr(self, 'chebyshev_nsigma', 3.), getattr(self, 'chebyshev_bounds', None) or {}
        per = lambda v, k, default: v.get(k, default) if isinstance(v, dict) else v
        return tuple((k, per(n, k, CHEBYSHEV_NODES.get(k, 5)), per(ns, k, 3.)) for k in self._chebyshev_names()), tuple((k, tuple(v)) for k, v in sorted(b.items()))

    def _build_chebyshev(self, f, x0, cheb, build, sigma=None, coarse=None, verbose=True):
        """Taylor terms in the other free cosmological parameters at each node of a tensor grid of Chebyshev-Lobatto nodes. Boxes: run config 'chebyshev_bounds',
        else +-nsigma Fisher sigma around the mode (sigma: given by _set_taylor, from the last staged-minimisation stage or, Boltzmann code not JAX-differentiable,
        from a coarse surrogate (coarse: nodes per parameter) on CHEBYSHEV_BOUNDS, within which the box then stays; else CHEBYSHEV_BOUNDS); always within the flat prior"""
        from itertools import product
        names, (spec, _), explicit = self.l['free_cosmo_name'], self._chebyshev_spec(), getattr(self, 'chebyshev_bounds', None) or {}
        ic, it, jax_ok = [names.index(k) for k in cheb], [i for i, k in enumerate(names) if k not in cheb], self.l['boltzmann'] in JAX_ENGINES
        cosmo = dict(self.l['cosmo']) # restored at the end: the Fisher derivatives and the node evaluations leave tracers in it
        if sigma is None and jax_ok and any(k not in explicit for k in cheb): sigma = self._box_sigma(np.asarray(list(self.l['maxp_pos'].values()), dtype=float))
        missing = [k for k in cheb if k not in explicit and not jax_ok and k not in CHEBYSHEV_BOUNDS]
        if missing: raise ValueError(f"No Chebyshev box for {missing}: the Fisher matrix needs a JAX-differentiable Boltzmann code, so give them in the run config 'chebyshev_bounds'.")
        box, nodes = {}, []
        for (k, n, nsigma), i in zip(spec, ic):
            if coarse: n = coarse
            lo, hi = explicit[k] if k in explicit else CHEBYSHEV_BOUNDS[k] if coarse or sigma is None else (float(x0[i]) - nsigma * sigma[i], float(x0[i]) + nsigma * sigma[i])
            if k not in explicit and not jax_ok: lo, hi = float(np.maximum(lo, CHEBYSHEV_BOUNDS[k][0])), float(np.minimum(hi, CHEBYSHEV_BOUNDS[k][1]))
            if k in self.flat_prior: lo, hi = float(np.maximum(lo, self.flat_prior[k][0])), float(np.minimum(hi, self.flat_prior[k][1])) # not max/min: the star import shadows the builtins
            box[k] = [lo, hi]; nodes.append(.5 * (lo + hi) + .5 * (hi - lo) * np.cos(np.pi * np.arange(n) / (n - 1)))
        if verbose: print('Chebyshev: %s nodes in %s (%s)' % (' x '.join(str(coarse or n) for _, n, _ in spec), {k: [round(b, 5) for b in v] for k, v in box.items()}, 'run config' if explicit else 'CHEBYSHEV_BOUNDS, coarse stage' if coarse else 'CHEBYSHEV_BOUNDS' if sigma is None else '+-%s Fisher sigma' % {k: ns for k, _, ns in spec}))
        def assemble(z, xc): return stack([z[it.index(i)] if i in it else xc[ic.index(i)] for i in range(len(names))])
        def at_node(fn, xc):
            """fn(xc), naming the node when the model is not finite there (e.g. an emulator outside its domain, such as w0 + wa > 0 in a (w0, wa) grid)"""
            msg = f"Chebyshev node {dict(zip(cheb, map(float, xc)))}: the model is not finite there; restrict the box (run config 'chebyshev_bounds', 'flat_prior') or expand this parameter in Taylor (leave it out of 'chebyshev')."
            try: out = fn(xc); ok = all(np.all(np.isfinite(np.asarray(v))) for v in (out[0] if isinstance(out[0], (list, tuple)) else [out[0]]))
            except Exception as e: raise ValueError(msg) from e
            if not ok: raise ValueError(msg)
            return out
        if it: # Taylor terms at each node
            terms = [at_node(lambda xc: build(lambda z, return_size_per_sky=False, xc=array(xc): f(assemble(z, xc), return_size_per_sky=return_size_per_sky), x0[array(it)]), xc) for xc in product(*nodes)]
            multi_indices, sizes, terms = terms[0][1], terms[0][2], [t[0] for t in terms]
        else: # values only: one evaluation per node, jitted with a JAX-differentiable Boltzmann code
            g = jit(lambda xc: f(assemble(array([]), xc), return_size_per_sky=True)) if jax_ok else lambda xc: f(np.asarray(xc), return_size_per_sky=True)
            out = [at_node(lambda xc: g(array(xc) if jax_ok else np.array(xc)), xc) for xc in product(*nodes)]
            terms, multi_indices, sizes = [[value] for value, _ in out], [[()]], [int(s) for s in out[0][1]]
            if jax_ok: del g; clear_caches(); f(x0) # free the compiled node function (its own copy of the captured constants); one plain evaluation replaces the tracers it left in the correlators (e.g. a cosmology-independent Bstoch1, not in the surrogate)
        self.l['cosmo'].clear(); self.l['cosmo'].update(cosmo) # drop the tracers left in the cosmology by the derivatives
        return [stack([t[o] for t in terms]) for o in range(len(terms[0]))], multi_indices, sizes, dict(ic=ic, it=it, nodes=nodes, box=box)

    def get_maxp_staged(self, stages, set_minimizer, initial_pos=None, max_repeat=3, verbose=True):
        """Minimisation on a sequence of Chebyshev surrogates: ('fixed', n) n nodes per parameter on the fixed box (run config 'chebyshev_bounds', else CHEBYSHEV_BOUNDS),
        (nsigma, n[, shrink]) n nodes around the previous best fit, of width min(2 nsigma sigma, shrink x the previous stage's box width) (sigma from the previous surrogate's Fisher;
        shrink default 1/3: weak constraints still zoom in), within the fixed box. set_minimizer() sets self.get_maxp.
        Guard: a best fit on an edge of a box (other than the fixed box or the flat prior) is recentred and the stage repeated, at most max_repeat times. Returns get_maxp's (chi2, bestfit, names)"""
        if not is_jax: raise ValueError('Staged Chebyshev minimisation: the Fisher boxes need the JAX backend.')
        cheb, names, nodes, bounds = self._chebyshev_names(), self.l['free_cosmo_name'], getattr(self, 'chebyshev_nodes', None), getattr(self, 'chebyshev_bounds', None)
        missing = [k for k in cheb if k not in (bounds or {}) and k not in CHEBYSHEV_BOUNDS]
        if missing: raise ValueError(f"No fixed Chebyshev box for {missing}: give them in the run config 'chebyshev_bounds'.")
        fixed = {k: list((bounds or {}).get(k, CHEBYSHEV_BOUNDS[k])) for k in cheb}
        x, sigma, prev, self.staged_log = initial_pos, None, fixed, [] # staged_log: one entry per stage (repeats included): chi2, box, wall time (surrogate build included)
        try:
            for ns, n, *shrink in stages:
                half = None if ns == 'fixed' else {k: float(np.minimum(ns * sigma[names.index(k)], .5 * (shrink[0] if shrink else 1/3) * (prev[k][1] - prev[k][0]))) for k in cheb}
                for repeat in range(max_repeat + 1):
                    box = fixed if ns == 'fixed' else {k: [float(np.maximum(x[i] - half[k], fixed[k][0])), float(np.minimum(x[i] + half[k], fixed[k][1]))] for k, i in ((k, names.index(k)) for k in cheb)}
                    self.chebyshev_nodes, self.chebyshev_bounds = n, box; toc = tic()
                    set_minimizer(); chi2, x, free_param_name = self.get_maxp(initial_pos=x); x = np.asarray(x)
                    sigma = self._box_sigma(x, taylor=True)
                    box = self.T.box # as clipped by the flat prior
                    self.staged_log.append({'stage': str(ns), 'nodes': n, 'repeat': repeat, 'min chi2': float(chi2), 'box': {k: [float(b) for b in v] for k, v in box.items()}, 'elapse time (sec.)': tic() - toc})
                    edge = [k for k in cheb for i in [names.index(k)] for lo, hi in [box[k]] if (x[i] - lo < 1e-3 * (hi - lo) and lo > fixed[k][0] and lo > self.flat_prior.get(k, [-np.inf])[0]) or (hi - x[i] < 1e-3 * (hi - lo) and hi < fixed[k][1] and hi < self.flat_prior.get(k, [None, np.inf])[1])]
                    if verbose: print('Chebyshev minimisation, stage %s:%s%s: chi2 %.3f, box %s' % (ns, n, ' (repeat %s)' % repeat if repeat else '', chi2, {k: [round(b, 5) for b in v] for k, v in box.items()}))
                    if not edge: break
                    if repeat == max_repeat: warnings.warn(f"Chebyshev minimisation, stage {ns}:{n}: best fit still on the box edge of {edge} after {max_repeat} repeats.")
                    elif verbose: print('Chebyshev minimisation: best fit on the box edge of %s: recentring' % edge)
                prev = box
        finally: self.chebyshev_nodes, self.chebyshev_bounds = nodes, bounds # the sampler's surrogate
        self.staged_sigma = (np.array(x), sigma) # the last stage's Fisher sigma at the best fit: the sampler's boxes
        return chi2, x, free_param_name

    def _box_sigma(self, x, taylor=False):
        """Fisher sigma at x (all free parameters) for the Chebyshev boxes, with the Gaussian cosmological prior when it is on"""
        if taylor: self.fisher_cache = None # the surrogate's Fisher is not cached for the samplers
        F = self._fisher_with_prior(x, taylor=taylor)
        if taylor: self.fisher_cache = None
        return np.sqrt(np.diag(np.linalg.inv(F)))

    def _fisher_with_prior(self, x, taylor=False):
        """get_fisher at x plus the Gaussian cosmological prior when it is on (get_fisher never includes it)"""
        F, c, names = np.array(self.get_fisher(array(x), taylor=taylor)), self.cosmo_prior_config if getattr(self, 'cosmo_prior_on', False) else None, self.l['free_cosmo_name']
        if c:
            j = [i for i, k in enumerate(c['name']) if k in names]; idx = [names.index(c['name'][i]) for i in j]
            F[np.ix_(idx, idx)] += np.asarray(c['inv_mat'])[np.ix_(j, j)]
        return F

    def _get_pybird_cosmo(self):
        """Cosmology-like inputs of PyBird alone (e.g. vsmear2, not passed to the Boltzmann code), as per-sky cosmo_dict, or None"""
        c = {k: self.l['cosmo'][k] for k in PYBIRD_COSMO if k in self.l['cosmo']}
        return [c] * self.L.nsky if c else None

    def _get_bird_correlator(self, free_cosmo, return_size_per_sky=False):
        """Concatenated bias-independent birds of all skies (with the BAO alphas) at the free cosmology: the function the surrogate expands;
        with return_size_per_sky, also the size of each sky's piece."""
        self.l['cosmo'].update({key: val for key, val in zip(self.l['free_cosmo_name'], free_cosmo)}) 
        self.update_boltzmann(self.l['cosmo'])
        size_per_sky, bird_1D_sky, cosmo_dict = [], [], self._get_pybird_cosmo()
        for i in range(self.L.nsky): 
            self.L.correlator_sky[i].compute(cosmo_engine=self.M, cosmo_module=self.l['boltzmann'], **({'cosmo_dict': cosmo_dict[i]} if cosmo_dict else {}))
            bird = self.L.correlator_sky[i].bird.concatenate()
            if self.L.c.get('with_bao_rec', False):
                alphas = self.L.get_alpha_bao_rec(cosmo_engine=self.M, cosmo_module=self.l['boltzmann'], i_sky=i)
                bird = concatenate((bird, alphas))
            bird_1D_sky.append(bird)
            size_per_sky.append(len(bird_1D_sky[i]))
        if return_size_per_sky: return concatenate((bird_1D_sky)), size_per_sky # the concatanated birds to Taylor expand, size of each bird_1D per sky to unravel them later on
        else: return concatenate((bird_1D_sky)) # the concatanated birds to Taylor expand
    
    def get_svd_mode(self, nbank=int(1e5), rel_sigma_cosmo=0.3, abs_sigma_nuisance=2.,
                     jax_jit=True, vectorize=True, verbose=True):
        """SVD of the whitened model bank (arXiv:2009.03311): nbank Latin-hypercube draws, uniform within +-rel_sigma_cosmo of the fiducial
        cosmology and Gaussian of width abs_sigma_nuisance around the fiducial nuisances (marg_gauss parameters at 0). Needs an analytic covariance
        (nsims <= 0). Returns {'SV': singular values, 'R': rotation Vh p to the SVD modes, 'Vh', 'Cinv_sqrt': the whitened precision p}."""
        
        if not is_jax and (vectorize or jax_jit): raise Exception('[SVD] For JIT or vectorised compute, switch to jax-mode!')
        for nsims in [self.L.d_sky[i]['nsims'] for i in range(self.L.nsky)]: 
            if nsims > 0: raise Exception('[SVD] Use an analytic covariance to perform SVD!')
        if verbose and self.L.bg_name: print ("[SVD] Beware, some Gaussian parameters have their prior set to \'marg_gauss\' in the likelihood_config file: they will be set to 0. Set them to \'gauss\' to avoid this issue.")
        
        ### parameter bank (latin hypercube)
        from scipy.stats import qmc, norm, uniform
        free_param_name, fiducial_pos = self.get_param_name_and_pos(verbose=verbose)
        dim = len(fiducial_pos)
        lhc = qmc.LatinHypercube(d=dim).random(n=nbank)
        fiducial_cosmo, fiducial_nuisance = fiducial_pos[:self.l['|']], fiducial_pos[self.l['|']:]
        prior_cosmo = svd_cosmo_box(fiducial_cosmo, rel_sigma_cosmo, lhc[:,:self.l['|']]) # uniform within +/- rel_sigma_cosmo |fiducial|
        prior_nuisance = norm(loc=fiducial_nuisance, scale=abs_sigma_nuisance).ppf(lhc[:,self.l['|']:]) # Gaussian prior with width +/- 2 around fiducial for EFT pararameters 
        params_bank = hstack([prior_cosmo, prior_nuisance])

        ### model vector bank
        from tqdm.auto import tqdm
        def set_model(vectorize=vectorize, jax_jit=jax_jit): 
            def fn(params): 
                Tng_k_sky, _ = self._get_model(params, marg_lkl=False, concatenated=True)
                return Tng_k_sky
            if vectorize: fn = vmap(fn, in_axes=0, out_axes=0)
            if jax_jit: fn = jit(fn)
            return fn
        get_model = set_model()
        model_bank = []
        if not vectorize: 
            for params in tqdm(params_bank, total=nbank, desc="Building model bank"): 
                model_bank.append(get_model(params))
            model_bank = array(model_bank)
        else: 
            chunk = 1024
            pbar = tqdm(total=nbank, desc="Building model bank")
            for i in range(0, nbank, chunk): 
                params_slice = params_bank[i:i+chunk]
                model_bank.append(get_model(params_slice))
                pbar.update(len(params_slice))
            model_bank = concatenate(model_bank, axis=0)
        assert model_bank.shape[0] == nbank

        ### Whiten model vector bank. From eq. (4) of 2009.03311, but there is a typo, should be X_a = \sum_{b} (C^{-1/2})_{ab} m_b
        model_mean = mean(model_bank, axis=0)
        Cinv_sqrt = self.L.p_all                  # whitened precision p: C^{-1} = p^T p, so p = C^{-1/2} up to an orthogonal rotation
        whiten_model_bank = (model_bank - model_mean) @ Cinv_sqrt.T # rows X_a = (p m_a)^T

        ### SVD: X = U @ diag(s) @ V
        X = whiten_model_bank                              # (Nbank, Nbin) matrix of rank Nsv
        U, s, Vh = np.linalg.svd(X, full_matrices=False)   # eq. (8), U is (Nbank x Nbank), s is a vector of the SV sorted in descending order of rank Nsv, Vh is (Nsv x Nbin)

        ### rotation matrix to SVD mode: c_i = R_{ik} m_k, where c_i is the SVD mode vector and m_k is the model vector. From eqs. (4) + (6), with R_{ik} = V_{ip} C^{-1/2}_{pk}
        R = Vh @ Cinv_sqrt # (Nsv, Nbin)

        if verbose: 
            import matplotlib.pyplot as plt
            plt.title(r"Singular Values of whiten model vector bank matrix $\{X_{ik}\}, i=1, \dots, N_{\rm bank}, k=1, \dots, N_{\rm bin}$ of rank $N_{SV}$")
            plt.plot(s)
            plt.yscale('log')
            plt.show()

        return {'SV': s, 'R': R, 'Vh': Vh, 'Cinv_sqrt': Cinv_sqrt}
    
    def _get_model(self, params, marg_lkl=True, taylor=False, concatenated=True):
        """Masked model vector concatenated over the skies at params, and (sizes per sky, marginalised templates per sky): differentiated by _get_fisher."""
        free_cosmo, free_nuisance = params[:self.l['|']], params[self.l['|']:self.l.get('||')]
        if taylor: 
            self.T.compute(array(free_cosmo))
            Tng_k_sky, dTg_bk_sky = self.L.get_model(free_b=free_nuisance, free_b_name=self.l['free_nuisance_name'], cosmo_engine=self.T, cosmo_module='taylor', need_cosmo_update=True, marg_lkl=marg_lkl)
        else: 
            self.l['cosmo'].update({key: val for key, val in zip(self.l['free_cosmo_name'], free_cosmo)}) 
            self.update_boltzmann(self.l['cosmo'])
            Tng_k_sky, dTg_bk_sky = self.L.get_model(free_b=free_nuisance, free_b_name=self.l['free_nuisance_name'], cosmo_engine=self.M, cosmo_module=self.l['boltzmann'], cosmo_dict=self._get_pybird_cosmo(), need_cosmo_update=True, marg_lkl=marg_lkl)
        if concatenated: 
            size_per_sky = [len(Tng_k_i) for Tng_k_i in Tng_k_sky] # useful to reshape Tng_k_sky later on... 
            return concatenate(Tng_k_sky), (size_per_sky, dTg_bk_sky) # ... as we must concatenate to take the derivatives
        else: return Tng_k_sky, dTg_bk_sky
    
    def _get_fisher(self, fiducial_pos, prior=True, taylor=False):
        """Fisher matrix of the free parameters at fiducial_pos, from the derivatives of the model without the marginalised part (the dT_g b term is
        dropped), Schur-complemented on the marginalised parameters by QR (eq. D.9 of arXiv:2507.20991); with prior, the Gaussian priors of the
        marginalised and of the sampled 'gauss' EFT parameters. Neither the cosmological prior nor the perturbativity prior (with_pt)."""
        dTng_ki, (size_per_sky, dTg_bk_sky) = jacfwd(self._get_model, has_aux=True)(fiducial_pos, marg_lkl=self.L.marg_lkl, taylor=taylor) # no marginalised templates without marg_gauss parameters
        idx, dTng_ki_sky = 0, []
        for i, s in enumerate(size_per_sky): 
            dTng_ki_sky.append(dTng_ki[idx:idx + s]) 
            idx += s
        ### alternative: linearize the first output (to get derivatives) and get the second output as aux (as already derivatives)
        # Tng_k, f_jvp_Tng_k, dTg_bk = linearize(self._get_model, x, has_aux=True) # f_jvp_Tng_k(v) = J.v where J is the jacobian (jvp: jacobian vector product) 
        # I = eye(x.size)                    # n basis directions
        # dTng_ki = vmap(f_jvp_Tng_k)(I).T   # jacobian of Tng_k: this should be as fast as jacfwd(f, x)
        Fij_sky = []
        for n in range(self.L.nsky):
            dTng_ki, dTg_bk, p_kk = dTng_ki_sky[n], dTg_bk_sky[n] if self.L.marg_lkl else None, self.L.p_sky[n] # model derivative w.r.t. non-Gaussian parameters, model derivatives w.r.t. Gaussian parameters, whitened precision matrix (precision = p^T p)
            J = p_kk @ dTng_ki
            if self.L.marg_lkl: # see eq. (D.9) of 2507.20991 (Shur complements formula): Fij - Fia Fab^-1 Fbj = |J - proj_A J|^2, J = p dTng, A = [p dTg^T; prior], by QR (Fab^-1 is wrong in float32)
                A = p_kk @ dTg_bk.T
                if prior: A, J = concatenate([A, diag(self.L.bg_prior_sigma[:, n]**-1)]), concatenate([J, zeros((A.shape[1], J.shape[1]))]) # doesn't support correlated prior for now
                q, _ = linalg.qr(A / sqrt(sum(A**2, axis=0))); J = J - q @ (q.T @ J)
            Fij = J.T @ J
            if prior: # adding contribution from Gaussian prior on non-marginalised EFT parameters
                pad = 0
                if self.likelihood_config['with_fnl']: 
                    pad += len(self.likelihood_config['fnl_shape']) # e.g. (eq, or)
                    if not self.likelihood_config['with_bfnl_from_collapse']: pad += 2 * len(self.likelihood_config['fnl_shape']) # (fnl, b1fnl, b2fnl) 
                Np = int(len(self.l['free_nuisance_name'][pad:]) // self.L.nsky) # number of non-marginalised EFT parameters per sky
                free_nuisance_name_per_sky = [k.split('_', 1)[0] for k in self.l['free_nuisance_name'][pad:pad+Np]] # Bb1_1 -> Bb1, etc.
                d = self.likelihood_config['eft_prior']
                invcov = asarray([(d[k]['range'][n]**-2 if d[k].get('type') == 'gauss' else 0.0) for k in free_nuisance_name_per_sky if k in d])
                prior_diag = zeros(Fij.shape[0])
                start = self.l['|'] + pad + n * Np
                if is_jax: prior_diag = prior_diag.at[start:start+Np].set(invcov) 
                else: prior_diag[start:start+Np] = invcov
                Fij += diag(prior_diag)
            Fij_sky.append(Fij)
        return sum(asarray(Fij_sky), axis=0) # summing all Fisher together
    
    def get_pte(self, x=None, taylor=False, step=None, verbose=True):
        """Goodness of fit at the best fit x (default maxp_pos): PTE of the data chi2 with nu = N_data - N_eff, N_eff = Tr[(F_d + F_p)^-1 F_d] over every parameter, sampled and analytically marginalised.
        F_d = J^T C^-1 J at the profile best fit (marginalised EFT parameters profiled at x); F_p: Gaussian prior precisions (lognormal: 1/(b sigma)^2; flat, fNL, cosmology: 0).
        J by jacfwd when the model is traceable (JAX with the surrogate or a non-classy engine), else central differences with steps `step` (default 0.2 sigma of a pilot pass).
        Returns n_data (rank of the whitened precision), n_params, n_flat, n_eff (and per parameter), chi2_d, chi2_prior, and the PTEs pte_neff, pte_dof (nu = N_data - N_params)
        and pte_total (chi2_d + chi2_prior, nu = N_data - N_flat)."""
        from scipy.stats import chi2 as chi2_dist
        from pybird.cosmo import CLASSY_ENGINES
        L = self.L
        if L.c.get('with_pt'): raise NotImplementedError('get_pte: the perturbativity prior (with_pt) is not included')
        if getattr(self, 'cmb', None) is not None: raise NotImplementedError('get_pte: LSS-only goodness of fit, not defined with a CMB probe')
        names = self.l['free_cosmo_name'] + self.l['free_nuisance_name']
        x0 = np.array([self.l['maxp_pos'][n] for n in names] if x is None else np.asarray(x), dtype=float)
        p, y = np.asarray(L.p_all), np.asarray(L.y_all)
        ### Profile of the marginalised parameters at x0, then the model with them fixed there
        def blocks(x):
            Tng, (_, Tg) = self._get_model(array(x), marg_lkl=L.marg_lkl, taylor=taylor)
            return Tng, (block_diag(*Tg) if L.marg_lkl else None)
        cosmo = dict(self.l['cosmo']); Tng0, Tg0 = blocks(x0)
        bg = np.asarray(L.get_chi2_marg([Tng0 - L.y_all], [Tg0], [L.p_all])[1]) if L.marg_lkl else np.zeros(0)
        Tg0 = np.asarray(Tg0) if L.marg_lkl else np.zeros((0, len(y)))
        def model(x):
            Tng, Tg = blocks(x)
            return Tng + Tg.T @ array(bg) if L.marg_lkl else Tng
        ### Prior precisions and chi2_prior: sampled parameters (eft_prior entry matched as in Likelihood.get_nuisance), then marginalised ones (sky-major)
        def prior(name):
            for i, sky in enumerate(L.c['sky']):
                for bn in L.b_name:
                    if name in ([bn] if L.nsky == 1 else []) + [f"{bn}_{sky}", f"{bn}_{i + 1}"]:
                        d = L.c['eft_prior'][bn]
                        if d['type'] in ('gauss', 'marg_gauss', 'lognormal'): return d['type'], d['mean'][i], d['range'][i]
            return 'flat', 0., np.inf
        priors = [prior(n) for n in self.l['free_nuisance_name']]
        marg_names = [p_ if L.nsky == 1 else f"{p_}_{sky}" for sky in L.c['sky'] for p_ in L.bg_name]
        marg_priors = [('gauss', float(L.bg_prior_mean[j, i]), float(L.bg_prior_sigma[j, i])) for i in range(L.nsky) for j in range(L.Ng)]
        values = np.concatenate([x0[self.l['|']:], bg]); allpriors = [('flat', 0., np.inf)] * self.l['|'] + priors + marg_priors
        allvalues, allnames = np.concatenate([x0, bg]), names + marg_names
        Fp = np.array([(1. / (v * s))**2 if t == 'lognormal' else s**-2. for (t, m, s), v in zip(allpriors, allvalues)])
        chi2_prior = float(builtins.sum(((np.log(v) if t == 'lognormal' else v) - m)**2 / s**2 for (t, m, s), v in zip(allpriors[self.l['|']:], values) if np.isfinite(s)))
        ### Jacobian (whitened), full Fisher, N_eff per parameter by a Jacobi-scaled solve
        def fisher(Js):
            pJ = p @ np.column_stack([Js, Tg0.T]); Fd = pJ.T @ pJ; F = Fd + np.diag(Fp)
            s = 1. / np.sqrt(np.diag(F)); return Fd, F * np.outer(s, s), s
        if is_jax and (taylor or self.l['boltzmann'] not in CLASSY_ENGINES): Js = np.asarray(jacfwd(model)(array(x0)))
        else:
            def fd(h): return np.column_stack([(np.asarray(model(x0 + e)) - np.asarray(model(x0 - e))) / (2. * e[j]) for j, e in enumerate(np.diag(h))])
            if step is None:
                _, Fs, s = fisher(fd(1e-3 * np.maximum(np.abs(x0), 1e-2)))  # pilot
                step = 0.2 * (np.sqrt(np.diag(np.linalg.inv(Fs))) * s)[:len(x0)]
            Js = fd(np.asarray([step[n] for n in names] if isinstance(step, dict) else step, dtype=float))
        self.l['cosmo'].update(cosmo)
        Fd, Fs, s = fisher(Js); per = np.diag(np.linalg.solve(Fs, Fd * np.outer(s, s)))  # [(F_d + F_p)^-1 F_d]_ii
        ### Data chi2, rank of the whitened precision (per sky, columns scaled: the Pk and Bk units span ~17 decades)
        r = p @ (np.asarray(model(x0)) - y); chi2_d = float(r @ r)
        n_data = int(builtins.sum(np.linalg.matrix_rank(np.asarray(ps) / np.linalg.norm(np.asarray(ps), axis=0).clip(1e-300)) for ps in L.p_sky))
        n_eff, n_flat = float(per.sum()), int(builtins.sum(not np.isfinite(s_) for _, _, s_ in allpriors))
        res = {'n_data': n_data, 'n_params': len(allnames), 'n_flat': n_flat, 'n_eff': n_eff, 'n_eff_per_parameter': dict(zip(allnames, map(float, per))), 'chi2_d': chi2_d, 'chi2_prior': chi2_prior,
               'pte_neff': float(chi2_dist.sf(chi2_d, n_data - n_eff)), 'pte_dof': float(chi2_dist.sf(chi2_d, n_data - len(allnames))), 'pte_total': float(chi2_dist.sf(chi2_d + chi2_prior, n_data - n_flat))}
        if verbose: print('N_data %d, N_eff %.2f of %d, chi2_d %.2f, chi2_prior %.2f, PTE %.3f (N_data - N_par: %.3f; total: %.3f)' % (n_data, n_eff, len(allnames), chi2_d, chi2_prior, res['pte_neff'], res['pte_dof'], res['pte_total']))
        return res

    def get_fisher(self, fiducial_pos, taylor=False):
        """First-derivative Fisher matrix (`_get_fisher`; with a CMB block, minus the Hessian of the CMB ln L), cached: reused (e.g. by the Fisher sampler
        after the Chebyshev boxes) while the position is unchanged. Never includes the Gaussian cosmological prior."""
        cache = getattr(self, 'fisher_cache', None)
        if cache is not None and cache[0].shape == np.shape(fiducial_pos) and np.array_equal(cache[0], np.asarray(fiducial_pos)): return cache[1]
        F = self._get_fisher(fiducial_pos, taylor=taylor) # + self._get_fisher_prior(x)
        if getattr(self, 'cmb', None) is not None: # joint Fisher: the CMB term by its exact Hessian (LSS rows/columns of tau and the CMB nuisances are zero)
            if not is_jax: raise Exception('Fisher with a CMB probe: switch to jax-mode')
            F = F - hessian(self._cmb_loglkl)(array(fiducial_pos))
        self.fisher_cache = (np.array(fiducial_pos), F)
        return F
    
    def update_boltzmann(self, cosmo):
        """Set the engine's cosmology (sampled sums resolved, PyBird-only inputs such as vsmear2 left out; Omega_Lambda = 0 with w0_fld on the classy
        engines) and compute it."""
        keep = ('alpha_B0', 'alpha_T0') if self.l['boltzmann'] == 'hi_class' else () # hi_class takes the EFTofDE inputs (cosmo.HiClass)
        cosmo = {k: v for k, v in resolve_sums(cosmo).items() if k not in PYBIRD_COSMO or k in keep} # sampled sums resolved; PyBird-only inputs (e.g. vsmear2) go to Correlator.compute
        if self.l['boltzmann'] in ['class', 'camb', 'camb2017_PTsettings', 'hi_class']: 
            if 'w0_fld' in cosmo.keys():
                if 'Omega_Lambda' not in cosmo.keys(): cosmo['Omega_Lambda'] = 0
            self.M.set(cosmo)
            self.M.compute()
        elif self.l['boltzmann'] == 'Symbolic':
            self.M.set(cosmo)
        elif self.l['boltzmann'] in ('baccoemu', 'bonici'):
            self.M.set(cosmo)
        elif self.l['boltzmann'] == 'CPJ': 
            self.M.cosmo = cosmo 
        elif self.l['boltzmann'] == 'CPJ_custom': 
            self.M.cosmo = cosmo 
        else: 
            pass
        return

    def _loglkl(self, params, taylor=False, hessian_type=None):
        """Log-likelihood (EFT priors included) at params, on the surrogate (taylor) or the engine (with a CMB block on CLASS, the same call)."""
        free_cosmo, free_nuisance = params[:self.l['|']], params[self.l['|']:self.l.get('||')] # arrays of values ordered as keys
        if taylor: 
            self.T.compute(array(free_cosmo))
            loglkl = self.L.loglkl(free_nuisance, self.l['free_nuisance_name'], cosmo_engine=self.T, 
                need_cosmo_update=self.need_cosmo_update, cosmo_dict=None, cosmo_module='taylor', hessian_type=hessian_type)
        else: 
            if self.need_cosmo_update: self.l['cosmo'].update({key: val for key, val in zip(self.l['free_cosmo_name'], free_cosmo)})
            if getattr(self, 'cmb', None) is not None and self.l['boltzmann'] in ('class', 'hi_class'): # one CLASS call for the LSS and the CMB
                tau = float({**self.l['ext'], **dict(zip(self.l['ext_name'], params[self.l['||']:]))}['tau_reio'])
                if self.need_cosmo_update or tau != getattr(self, '_class_tau', None): # also with no free LSS cosmology: a new tau_reio (or the first call after set_cmb) needs CLASS again
                    self.update_boltzmann({**self.l['cosmo'], 'tau_reio': tau}); self._class_tau = tau
            elif self.need_cosmo_update: self.update_boltzmann(self.l['cosmo'])
            loglkl = self.L.loglkl(free_nuisance, self.l['free_nuisance_name'], cosmo_engine=self.M, 
                need_cosmo_update=self.need_cosmo_update, cosmo_dict=self._get_pybird_cosmo(), cosmo_module=self.l['boltzmann'], hessian_type=hessian_type)
        return self._safe(loglkl)

    def _safe(self, loglkl, BIG=1e30): # finite in float32 too (max ~3e38)
        """NaN and infinities to -BIG."""
        # Use vectorised masking; works for both JAX & NumPy thanks to symbols
        return nan_to_num(loglkl, nan=-BIG, posinf=-BIG, neginf=-BIG)

    def _logpr(self, params):
        """Gaussian prior on the cosmological parameters (cosmo_prior_config: name, mean, inv_mat)."""
        free_cosmo = params[:self.l['|']]
        delta_cosmo = array([free_cosmo[self.l['free_cosmo_name'].index(k)] - mu for k, mu in zip(self.cosmo_prior_config['name'], self.cosmo_prior_config['mean'])])
        return -.5 * einsum('a,ab,b->', delta_cosmo, array(self.cosmo_prior_config['inv_mat']), delta_cosmo)

    def _logm(self, params, hessian_type='H', taylor_measure=False, cosmo_prior=False, ext_probe=False, ext_loglkl=None, taylor=False):
        """Log-measure log det(H) / 2, H minus the Hessian of log p of type hessian_type, or its surrogate T_logm (taylor_measure)."""
        if taylor_measure: 
            return self.T_logm.compute(params)
        else: 
            H = - hessian(self._logp)(params, cosmo_prior=cosmo_prior, ext_probe=ext_probe, ext_loglkl=ext_loglkl, taylor=taylor, hessian_type=hessian_type) 
            sign, logdetH = slogdet(H)
            return .5 * sign * logdetH

    def _logp(self, params, cosmo_prior=False, ext_probe=False, ext_loglkl=None, taylor=False, hessian_type=None):
        """Log-posterior: log-likelihood, -inf outside the hard bounds (flat prior; Chebyshev boxes with taylor), Gaussian cosmological prior,
        CMB block and external probe."""
        loglkl = self._loglkl(params, taylor=taylor, hessian_type=hessian_type)
        names = self.l['free_cosmo_name'] + self.l['free_nuisance_name'] + self.l.get('ext_name', [])
        for idx, coef, low, high in self._bound_indices(names, taylor):
            v = coef[0] * params[idx[0]]
            for k, w in zip(idx[1:], coef[1:]): v = v + w * params[k] # a linear form: a key 'p1+p2' bounds the sum
            loglkl = where((v < low) | (v > high), -inf, loglkl)
        if cosmo_prior: loglkl += self._logpr(params)
        if getattr(self, 'cmb', None) is not None: loglkl += self._cmb_loglkl(params, taylor=taylor)
        if ext_probe: loglkl += ext_loglkl(params)
        return self._safe(loglkl)

    def _logpm(self, params, cosmo_prior=False, ext_probe=False, ext_loglkl=None, measure=False, taylor_measure=False, hessian_type=None, taylor=False): 
        """Log-posterior, plus the log-measure with measure."""
        loglkl = self._logp(params, cosmo_prior=cosmo_prior, ext_probe=ext_probe, ext_loglkl=ext_loglkl, taylor=taylor)
        if measure: loglkl += self._logm(params, hessian_type=hessian_type, taylor_measure=taylor_measure, cosmo_prior=cosmo_prior, ext_probe=ext_probe, ext_loglkl=ext_loglkl, taylor=taylor)
        return self._safe(loglkl)

    def set_logp(self, cosmo_prior=False, ext_probe=False, ext_loglkl=None, jax_jit=False, measure=False, taylor_measure=False, hessian_type=None, vectorize=False, taylor=False, verbose=True):   
        """Log-posterior as a function of the parameter vector ``[cosmo | EFT | CMB]``, vmapped (vectorize) and jitted (jax_jit) on request; the
        Gaussian cosmological prior only with cosmo_prior=True. Every ``self.*`` it reads is frozen at trace time when jitted."""
            
        # cosmo_prior, taylor, measure?
        def _logp_0(a): return self._logpm(a, cosmo_prior=cosmo_prior, ext_probe=ext_probe, ext_loglkl=ext_loglkl, measure=measure, taylor_measure=taylor_measure, hessian_type=hessian_type, taylor=taylor)

        # vectorize?
        def _logp_1():
            if vectorize: return vmap(_logp_0, in_axes=(0))
            else: return _logp_0

        # jit?
        get_logp = jit(_logp_1()) if jax_jit else _logp_1()
        return get_logp
