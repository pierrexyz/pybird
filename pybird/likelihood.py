"""EFT likelihood of the skies of a likelihood config: data, priors, analytic marginalisation of the linear EFT parameters."""
from pybird.module import *
from pybird.correlator import Correlator
from pybird.io_pb import ReadWrite
from pybird._io_format import hartlap_factor, percival_factor
from pybird.symbolic import Symbolic
import numpy as np
import time, warnings

def get_whitening(P):
    """Whitened precision p of a precision matrix P = p^T p (r^T P r = norm(p r)^2), from a float64 Cholesky of the Jacobi-scaled P: the Pk and Bk units span ~17 decades.
    A P that is not positive definite loses its negative eigenvalues (with a warning)."""
    P = np.asarray(P, dtype=np.float64); d = np.sqrt(np.abs(np.diag(P))); Ps = P / np.outer(d, d) # abs: an indefinite precision can have negative diagonal entries (then handled below)
    try: return np.linalg.cholesky(Ps).T * d
    except np.linalg.LinAlgError:
        lam, V = np.linalg.eigh(.5 * (Ps + Ps.T)); warnings.warn(f"precision matrix not positive definite (lowest scaled eigenvalue {lam[0]:.2e}): negative eigenvalues dropped in the marginalised chi2")
        return np.sqrt(np.clip(lam, 0., None))[:, None] * V.T * d

class Likelihood(object):
    """EFT likelihood of one or several skies (one `Correlator` per sky) for cosmological inference.

    The ``marg_gauss`` EFT parameters enter the model linearly and are marginalised analytically (`get_chi2_marg`, least squares by QR),
    or profiled when ``c['get_maxlkl']`` (minimisation, measure, debiasing); the ``gauss`` and ``lognormal`` ones are sampled with their
    priors (`get_prior`). Options: BAO-reconstruction alphas appended to the data vector (``with_bao_rec``), primordial non-Gaussianity
    (``with_fnl``).

    Args:
        config: likelihood config (dict), read with the data by `ReadWrite.read`.
        verbose: print the options switched on.

    Attributes:
        c, c_sky, d_sky: formatted config, and per sky the `Correlator` config and the data dict (``d_sky[i]['p']``: precision matrix).
        io: the `ReadWrite` handler.
        nsky: number of skies.
        m_sky, y_sky: per sky, the mask of the model vector and the data vector.
        p_sky, p_all: whitened precisions (precision = p^T p, `get_whitening`), per sky and block-diagonal over the skies; y_all: joint data vector.
        correlator_sky: the `Correlator` of each sky.
        alpha_sky: BAO-reconstruction alphas per sky (with ``with_bao_rec``).
        out: per-sky outputs to write (`set_out`).
        Tng_k_sky_cache, Tng_k_cache: masked model at the mode, per sky and concatenated (`set_model_cache`; None until computed).
        b_name: EFT parameter names (keys of ``eft_prior``); b_sky: their current values per sky.
        fixed_nuisance: fixed (non-sampled) EFT values, set by `Inference` from a user-provided ``fiducial_nuisance``.
        bg_name, bg_prior_mean, bg_prior_sigma: ``marg_gauss`` parameters and their prior means and widths, (Ng, nsky).
        bng_name, bng_prior_mean, bng_prior_sigma: same for the ``gauss`` parameters.
        bnlog_name, bnlog_prior_mean, bnlog_prior_sigma: same for the ``lognormal`` parameters (mean and width of log b).
        Ng: number of marginalised parameters per sky; marg_lkl: Ng > 0.
        P_bg_prior, z_bg_prior: Gaussian prior of the marginalised parameters as least-squares rows, norm(P_bg_prior b + z_bg_prior)^2.
        prior_inv_corr_matrix: inverse correlation matrix of the priors across skies (identity: uncorrelated skies).
        class_settings: settings of the CLASS call (outputs, z_max_pk, P_k_max_h/Mpc).
    """
    def __init__(self, config, verbose=True):
        self.io = ReadWrite()
        self.c, _, self.c_sky, self.d_sky = self.io.read(config, verbose=verbose, return_config=True) # skylists of formatted config dict and data dict
        self.nsky = len(self.c['sky'])
        self.set_model_cache()
        self.set_data()
        self.set_config(verbose=verbose)
        self.set_class_settings()
        self.correlator_sky = [Correlator(self.c_sky[i]) for i in range(self.nsky)] # skylist of PyBird correlator engine
        self.set_eft_parameters()
        self.first_eval = False

    def set_data(self):
        """Masks, data vectors and whitened precisions (precision = p^T p) per sky, and the joint ones."""
        self.m_sky = [self.d_sky[i]['mask'] for i in range(self.nsky)] # mask for theory model
        self.y_sky = [self.d_sky[i]['y'] for i in range(self.nsky)]    # data to fit per sky
        self.p_sky = [array(get_whitening(self.d_sky[i]['p'])) for i in range(self.nsky)] # whitened precision matrix per sky (precision = p^T p)
        self.y_all = concatenate(self.y_sky)
        self.p_all = block_diag(*self.p_sky) 
        self.out = [{} for i in range(self.nsky)]

    def set_covariance_correction(self, n_parameters, verbose=True):
        """Hartlap and Percival corrections of each sky's precision from its nsims mocks, with n_parameters (scalar or one per sky) the number of
        analysis parameters; recomputes the whitened precisions."""
        if np.isscalar(n_parameters):
            n_parameters = [int(n_parameters)] * self.nsky
        if len(n_parameters) != self.nsky:
            raise ValueError('n_parameters must be scalar or provide one value per sky')
        self.p_sky = []
        for sky, data, nparam in zip(self.c['sky'], self.d_sky, n_parameters):
            precision = data.get('p_uncorrected', data['p']).copy()
            nsims = data.get('nsims')
            hartlap = hartlap_factor(nsims, len(data['y']))
            percival = percival_factor(nsims, len(data['y']), nparam)
            if hartlap is not None:
                precision *= hartlap
            if percival is not None:
                precision /= percival
                if verbose:
                    print('%s: Hartlap+Percival correction from %s mocks, %s bins, %s parameters' % (
                        sky, nsims, len(data['y']), nparam))
            data['p'] = precision
            data['hartlap_factor'] = hartlap
            data['percival_factor'] = percival
            self.p_sky.append(array(get_whitening(precision)))
        self.p_all = block_diag(*self.p_sky)

    def set_config(self, verbose=True):
        """Default False for get_maxlkl, with_pt, drop_logdet, cache, with_fnl, with_svd_mode; fNL defaults (with_bfnl_from_collapse, fnl_shape ['eq']);
        with with_bao_rec, the alphas slots and the Symbolic BAO distances used when the engine provides none."""
        options = ['get_maxlkl', 'with_pt', 'drop_logdet', 'cache', 'with_fnl', 'with_svd_mode']
        if verbose: print ('-----------------------')
        for keys in options:
            if not keys in self.c: self.c[keys] = False
            if verbose and self.c[keys]: print (keys, ': on')
        if verbose: print ('-----------------------')

        if self.c["with_fnl"]:
            if not "with_bfnl_from_collapse" in self.c: self.c["with_bfnl_from_collapse"] = True 
            if not "fnl_shape" in self.c: self.c["fnl_shape"] = ["eq"] # default

        if self.c["with_bao_rec"]: 
            self.alpha_sky = [None] * self.nsky # skylist of bao recon alpha 
            self.S = Symbolic() # used when BAO distances are requested from a cosmology dict
            def get_bao_distance(cosmo_dict, z):
                self.S.set(cosmo_dict)
                return self.S.get_bao_distance(z)
            self.get_bao_distance = get_bao_distance
        
        # if self.c['with_svd_mode']:
        #     if not 'svd_path' in self.c: 
        #         from pybird.utils import get_data_path
        #         from pybird.io_pb import get_dict_from_hdf5
        #         self.c['svd_path'] = str((get_data_path(directory="cache_data") + "svd_data_default.h5").resolve())
        #     with h5py.File(self.c['svd_path'], 'r') as hf: self.c['svd_data'] = get_dict_from_hdf5(hf)
        #     if not 'n_svd' in self.c: self.c['n_svd'] = 200. # default
        
    def set_class_settings(self):
        """Settings of the CLASS call: mPk (and mTk with fNL), z_max_pk the largest sky redshift, k up to 10 h/Mpc."""
        log10kmax = 1
        class_output = 'mPk,mTk' if self.c['with_fnl'] else 'mPk'
        self.class_settings = {'output': class_output, 'z_max_pk': max(array([self.d_sky[i]["z"] for i in range(self.nsky)])), 'P_k_max_h/Mpc': 10.**log10kmax}
        self.kin = logspace(-5, log10kmax, 500) 
        return

    def set_eft_parameters(self):
        """EFT parameter names and priors by type (marg_gauss, gauss, lognormal; mean and range per sky), and the least-squares prior rows of the marginalised ones."""
        self.b_name = [param for param in self.c["eft_prior"]]
        self.fixed_nuisance = {} # fixed (non-sampled) EFT values, set by Inference from a user-provided fiducial_nuisance
        self.bg_name = [param for param, prior in self.c["eft_prior"].items() if prior["type"] == 'marg_gauss']
        self.bg_prior_mean = array([self.c["eft_prior"][param]["mean"] for param in self.bg_name])[...,:self.nsky] 
        self.bg_prior_sigma = array([self.c["eft_prior"][param]["range"] for param in self.bg_name])[...,:self.nsky] 
        self.bng_name = [param for param, prior in self.c["eft_prior"].items() if prior["type"] == 'gauss']
        self.bng_prior_mean = array([self.c["eft_prior"][param]["mean"] for param in self.bng_name])[...,:self.nsky]
        self.bng_prior_sigma = array([self.c["eft_prior"][param]["range"] for param in self.bng_name])[...,:self.nsky]
        self.bnlog_name = [param for param, prior in self.c["eft_prior"].items() if prior["type"] == 'lognormal']
        self.bnlog_prior_mean = array([self.c["eft_prior"][param]["mean"] for param in self.bnlog_name])[...,:self.nsky]
        self.bnlog_prior_sigma = array([self.c["eft_prior"][param]["range"] for param in self.bnlog_name])[...,:self.nsky]

        # if self.c["read_gauss_prior_mean_from_file"]: 
        #     self.bg_centers = []
        #     for i in range(self.nsky):
        #         with open(filename) as f: data_file = f.read()
        #         eft_params_str = data_file.split(', \n')[1].replace("# ", "")
        #         eft_truth = {key: float(value) for key, value in (pair.split(': ') for pair in eft_params_str.split(', '))}
        #     self.bg_prior_mean = array(self.bg_centers).T

        # if self.c["fix_to_truth"]: self.bg_prior_sigma *= 1.e-6

        self.Ng = len(self.bg_name)
        if self.Ng > 0:
            self.marg_lkl = True
        else: self.marg_lkl = False

        if self.marg_lkl:
            self.prior_inv_corr_matrix = eye(self.nsky)
            bg_prior_sigma, bg_prior_mean = concatenate(self.bg_prior_sigma.T), concatenate(self.bg_prior_mean.T)
            self.P_bg_prior, self.z_bg_prior = diag(1. / bg_prior_sigma), - bg_prior_mean / bg_prior_sigma # Gaussian prior as least-squares rows: |P b + z|^2
        else:
            self.prior_inv_corr_matrix = eye(self.nsky)

        return

    def get_chi2_marg(self, Tng_k, Tg_bk, P, prior=None): 
        """chi2 marginalised over the linear parameters b, and their best fit: min_b norm(z + A b)^2 (+ log det A^T A unless drop_logdet or get_maxlkl)
        with A = [P Tg^T; prior], z = [P Tng; prior], solved by QR of the column-scaled A. Tng_k, Tg_bk, P: lists of blocks, residuals (model - data),
        marginalised templates (Ng, Nd) and whitened precisions. Forming F2 = A^T A and F0 - F1 F2^-1 F1 instead squares the condition number (~1e5)
        and cancels ~3 digits: wrong in float32, ~1e-3 noisy in float64. prior: (P_bg_prior, z_bg_prior) rows, default the full ones.
        Non-finite templates (invalid trial cosmologies) give a non-finite chi2, rejected by Inference._safe."""
        P_prior, z_prior = (self.P_bg_prior, self.z_bg_prior) if prior is None else prior
        A = concatenate([P_i @ Tg_i.T for P_i, Tg_i in zip(P, Tg_bk)] + [P_prior])
        z = concatenate([P_i @ Tng_i for P_i, Tng_i in zip(P, Tng_k)] + [z_prior])
        sc = sqrt(sum(A**2, axis=0)); q, r = linalg.qr(A / sc); qz = q.T @ z; res = z - q @ qz
        chi2 = res @ res
        if not self.c['drop_logdet'] and not self.c['get_maxlkl']: chi2 += 2. * sum(log(abs(diag(r)))) + 2. * sum(log(sc))
        bg = - linalg.solve(r, qz) / sc
        return chi2, bg

    def get_chi2_non_marg(self, T_k, P, T_k_2=None):
        """chi2 norm(P T_k)^2 with P a whitened precision, or the cross term (P T_k).(P T_k_2)."""
        PT_k = P @ T_k # P: whitened precision
        chi2 = PT_k @ PT_k if T_k_2 is None else PT_k @ (P @ T_k_2)
        return chi2

    def get_chi2_for_hessian(self, T_k, P, T_k_2=None, hessian_type='H'):
        """chi2 of the model T_k whose JAX Hessian is the measure matrix: 'F' the Fisher matrix, 'H' the Hessian of the chi2 against the cached
        mode model T_k_2 (the Fisher matrix at the mode; 'F' when T_k_2 is None), 'FH' their mean."""
        if not is_jax: raise Exception('No support for hessian without jax')
        chi2 = 0.
        if 'F' in hessian_type: chi2 += self.get_chi2_non_marg(T_k, P) - 2.*self.get_chi2_non_marg(T_k, P, stop_gradient(T_k))  # taking the Hessian gives purely F = Fisher, with F^{-1}.grad(logdetF) on the best fit being the Jeffreys bias correction
        if 'H' in hessian_type: 
            if T_k_2 is None: T_k_2 = T_k # T_k_2 is supposed to be the posterior mode, previously found and saved; if not, 'H' will be equal to 'F'
            chi2 += self.get_chi2_non_marg(T_k-stop_gradient(T_k_2), P)  # = 0, but taking the Hessian gives H = Fisher on the best fit, with H^{-1}.grad(logdetH) being the H bias correction
        if hessian_type == 'FH': chi2 /= 2. # that's the relevant measure for noiseless synthetic data
        return chi2 

    def get_prior(self, b_sky):
        """Log-prior of the EFT parameters b_sky: Gaussian ('gauss'), lognormal (Gaussian in log b, plus the Jacobian -log b; -inf for b <= 0),
        and the 'marg_gauss' ones when they are profiled (get_maxlkl)."""
        def _get_prior(bs, prior_mean, prior_sigma, prior_inv_corr_mat=None, prior_type='gauss'):
            if prior_type == 'gauss':
                standardized = (bs - prior_mean) / prior_sigma
                prior = - 0.5 * einsum('n,nm,m->', standardized, prior_inv_corr_mat, standardized)
            elif prior_type == 'lognormal':
                log_bs = log(bs)
                standardized = (log_bs - prior_mean) / prior_sigma
                prior =  -0.5 * einsum('n,nm,m->', standardized, prior_inv_corr_mat, standardized) - sum(log_bs, axis=0)
                prior = nan_to_num(prior, nan=-inf, posinf=-inf, neginf=-inf)
            elif prior_type == 'single_gauss': 
                prior = - 0.5 * (bs - prior_mean)**2 * prior_sigma**-2
            return prior
        prior = 0.
        for i, param in enumerate(self.bng_name): prior += _get_prior(array([b_sky[j][param] for j in range(self.nsky)]), self.bng_prior_mean[i], self.bng_prior_sigma[i], self.prior_inv_corr_matrix, prior_type='gauss')
        for i, param in enumerate(self.bnlog_name): prior += _get_prior(array([b_sky[j][param] for j in range(self.nsky)]), self.bnlog_prior_mean[i], self.bnlog_prior_sigma[i], self.prior_inv_corr_matrix, prior_type='lognormal')
        if self.marg_lkl and self.c["get_maxlkl"]: 
            for i, param in enumerate(self.bg_name): 
                prior += _get_prior(array([b_sky[j][param] for j in range(self.nsky)]), self.bg_prior_mean[i], self.bg_prior_sigma[i], self.prior_inv_corr_matrix, prior_type='gauss')
        return prior

    def get_alpha_bao_rec(self, cosmo_dict=None, cosmo_engine=None, cosmo_module='class', i_sky=0):
        """BAO-reconstruction alphas (D_H/r_d, D_M/r_d over their fiducials) of sky i_sky at its zeff, or alpha_par^(1/3) alpha_perp^(2/3) if 'iso';
        distances from cosmo_dict (cosmo_module None: keys DH, DM, rd), the engine (classy, bonici) or Symbolic."""
        if isinstance(cosmo_engine, (int, np.integer)) and cosmo_dict is not None:
            i_sky, cosmo_engine = int(cosmo_engine), None

        fid = self.d_sky[i_sky]['bao_rec_fid']
        z = fid.get('zeff', self.d_sky[i_sky]['z'])

        if 'DH_over_rd_fid' in fid and 'DM_over_rd_fid' in fid:
            def get_alpha_par(DH, rd): return DH / rd / fid['DH_over_rd_fid']
            def get_alpha_per(DM, rd): return DM / rd / fid['DM_over_rd_fid']
        else:
            DH_over_rd_fid = c_light * 1e-3 / fid['H'] / fid['rd']
            DM_over_rd_fid = (1. + z) * fid['D'] / fid['rd']
            def get_alpha_par(DH, rd): return DH / rd / DH_over_rd_fid
            def get_alpha_per(DM, rd): return DM / rd / DM_over_rd_fid

        if cosmo_module is None:
            DH, DM, rd = cosmo_dict['DH'], cosmo_dict['DM'], cosmo_dict['rd']
        elif cosmo_module in ('class', 'camb', 'camb2017_PTsettings', 'hi_class'):
            engine = cosmo_engine if cosmo_engine is not None else cosmo_dict
            DH = 1. / engine.Hubble(z)
            DM = (1. + z) * engine.angular_distance(z)
            rd = engine.rs_drag()
        elif cosmo_module == 'bonici': DH, DM, rd = cosmo_engine.bao(z) # emulated CLASS distances (ACE)
        else:
            if cosmo_module == 'Symbolic': c = cosmo_engine.c
            elif cosmo_module in ['CPJ', 'CPJ_custom']: c = cosmo_engine.cosmo
            else: c = cosmo_dict
            DH, DM, rd = self.get_bao_distance(c, z)

        alpha_par, alpha_per = get_alpha_par(DH, rd), get_alpha_per(DM, rd)
        if fid.get('iso', False): return array([alpha_par**(1/3.) * alpha_per**(2/3.)]).reshape(-1)
        else: return array([alpha_par, alpha_per]).reshape(-1)

    def set_bao_rec(self, alphas, Tng_k, Tg_bk=None):
        """Model vector with the alphas appended (and zero columns appended to the marginalised templates)."""
        Tng_k = concatenate((Tng_k, alphas))
        if Tg_bk is not None: Tg_bk = pad(Tg_bk, [(0, 0), (0, alphas.shape[0])], mode='constant', constant_values=0)
        return Tng_k, Tg_bk
    
    def get_loop(self, b_sky, i_sky=0, marg=False): 
        """One-loop part of the masked model of sky i_sky (perturbativity prior), and with marg its marginalised templates."""
        Tng1_k = self.correlator_sky[i_sky].get(b_sky[i_sky], concatenated=True, what="1loop")[self.m_sky[i_sky]] 
        # Tng0_k = self.correlator_sky[i_sky].get(b_sky[i_sky], concatenated=True, what="linear")[self.m_sky[i_sky]] 
        if marg: 
            Tg1_bk = self.correlator_sky[i_sky].getmarg(b_sky[i_sky], self.bg_name)[:, self.m_sky[i_sky]] # so for now, all marg parameters can only multiply one-loop term, so we don't need to ask anything special with respect to the standard case
            return Tng1_k, Tg1_bk
        else: return Tng1_k
    
    def get_nuisance(self, free_b, free_b_name):
        """EFT parameter dicts per sky from the free values (named bn for a single sky, bn_<sky> or bn_<i+1>) and fixed_nuisance, 0 otherwise; fNL parameters are shared by the skies."""
        nuisance = {**getattr(self, "fixed_nuisance", {}), **dict(zip(free_b_name, free_b))} # by name: fnl_<shape>, db1fnl_<shape>, db2fnl_<shape> may sit anywhere in the list

        b_sky = [] # skylist of EFT parameters dict
        for i, sky in enumerate(self.c["sky"]):
            b_sky.append({})
            for bn in self.b_name:
                candidates = [f"{bn}_{sky}", f"{bn}_{i + 1}"]
                if self.nsky == 1: candidates.insert(0, bn)
                matches = [name for name in candidates if name in nuisance]
                if len(matches) > 1:
                    raise ValueError(f"Multiple nuisance values provided for '{bn}' in sky '{sky}': {matches}")
                b_sky[i][bn] = nuisance[matches[0]] if matches else 0.
            if self.c["with_fnl"]: 
                for j, fnl_shape in enumerate(self.c["fnl_shape"]):
                    b_sky[i].update({"fnl_%s"%fnl_shape: nuisance["fnl_%s"%fnl_shape]})
                    if not self.c["with_bfnl_from_collapse"]: b_sky[i].update({"db1fnl_%s"%fnl_shape: nuisance["db1fnl_%s"%fnl_shape], "db2fnl_%s"%fnl_shape: nuisance["db2fnl_%s"%fnl_shape]}) # deviations on values of nonlocal biases from spherical collapse
        return b_sky
    
    def set_pt(self, tol_frac=1.):
        """Perturbativity prior (with_pt): whitened precision of the expected one-loop size, scaled so that the two-loop terms would shift the chi2 by tol_frac x 2 dof (the chi2 variance)."""
        delta_chi2_2loop, p1loop_scaling = 0., []
        for i in range(self.nsky):
            p1loop_scaling_i, p2loop_scaling_i = self.correlator_sky[i].get_loop_scaling()
            delta_chi2_2loop += self.get_chi2_non_marg(p2loop_scaling_i, self.p_sky[i])
            p1loop_scaling.append(p1loop_scaling_i)
        p1loop_scaling = np.array(p1loop_scaling).reshape(-1)
        ndata = len(self.y_all) 
        dof = 1*ndata # number of degrees of freedom, approximated to ~ ndata
        norm_factor = (tol_frac * 2 * dof / delta_chi2_2loop)**.5 # since A^2 \Delta \chi^2 ~ X * Var(\chi^2) with Var(\chi^2) = 2 dof
        p1loop_size = norm_factor * p1loop_scaling * ndata**.5 # we put ndata^0.5 so that the chi2 penalisation is 1 overall when the loop saturates this expectation: prior ~ \sum_{data} (loop/expectation)^2 / ndata
        self.p_all_p1loop_size = np.diag(p1loop_size**-1) # perturbativity prior whitened precision matrix for all sky  
        self.p_sky_p1loop_size = np.diag(p1loop_size.reshape(self.nsky,-1)**-1) # ... and per sky
        return 
    
    def get_model(self, free_b=None, free_b_name=None, b_sky=None, 
                  cosmo_engine=None, cosmo_module="Symbolic", cosmo_dict=None, 
                  need_cosmo_update=True, marg_lkl=True):
        """Masked model vector of each sky and, with marg_lkl, its marginalised templates (Ng, Nd) (BAO alphas appended); the cosmology-dependent pieces
        are recomputed when need_cosmo_update (cosmo_module 'taylor': cosmo_engine, the surrogate, fills the birds). Self-contained (cosmology and nuisances
        in, model out), so that JAX can differentiate it."""
        if b_sky is None: b_sky = self.get_nuisance(free_b, free_b_name)
        if need_cosmo_update:
            if cosmo_module == 'taylor' and cosmo_engine is not None: 
                cosmo_engine.set(self) # here cosmo_module is the Taylor expansion of the cosmology-dependent pieces in PyBird
            else:
                for i in range(self.nsky):
                    cosmo_dict_i = cosmo_dict[i] if cosmo_dict is not None else None
                    self.correlator_sky[i].compute(cosmo_dict=cosmo_dict_i, cosmo_engine=cosmo_engine, cosmo_module=cosmo_module) 
                    if self.c["with_bao_rec"]: self.alpha_sky[i] = self.get_alpha_bao_rec(cosmo_dict=cosmo_dict_i, cosmo_engine=cosmo_engine, cosmo_module=cosmo_module, i_sky=i)
            ### PZ: I need to change this because JAX will complain; let's call Symbolic on Planck instead at instantiation 
            if self.first_eval and self.c.get('with_pt'): self.set_pt()
            self.first_eval = False

        Tng_k_sky, Tg_bk_sky = [], []
        for i in range(self.nsky):
            Tng = self.correlator_sky[i].get(b_sky[i], concatenated=True)[self.m_sky[i]]
            if marg_lkl: Tg = self.correlator_sky[i].getmarg(b_sky[i], self.bg_name)[:, self.m_sky[i]]
            else: Tg = None
            if self.c["with_bao_rec"]: Tng, Tg = self.set_bao_rec(self.alpha_sky[i], Tng, Tg)
            Tng_k_sky.append(Tng)
            if marg_lkl: Tg_bk_sky.append(Tg)

        return Tng_k_sky, Tg_bk_sky
    
    def loglkl(self, free_b, free_b_name, cosmo_engine=None, cosmo_module='class', need_cosmo_update=True, cosmo_dict=None, hessian_type=None):
        """Log-likelihood plus the log-prior of the EFT parameters, at the free nuisances free_b (names free_b_name) and the cosmology of cosmo_engine
        (cosmo_module: its type, 'taylor' for the surrogate) or cosmo_dict (one dict per sky, cosmo_module None).

        The marg_gauss parameters are marginalised (one QR per sky; jointly with with_pt), or profiled with get_maxlkl: their best fit is then written
        into b_sky and the chi2 recomputed with them. need_cosmo_update False reuses the cosmology-dependent pieces. hessian_type: the chi2 of
        get_chi2_for_hessian (measure, debiasing; unmarginalised or profiled likelihood). The outputs are stored for writing (set_out) when the cache
        or a write flag is on.
        """
        # # format nuisances (EFT parameters, fnl) into dictionary per sky
        self.b_sky = self.get_nuisance(free_b, free_b_name)
        
        # marginalised likelihood
        if self.marg_lkl:
            Tng_k, Tg_bk = self.get_model(b_sky=self.b_sky, cosmo_engine=cosmo_engine, cosmo_module=cosmo_module, cosmo_dict=cosmo_dict, need_cosmo_update=need_cosmo_update, marg_lkl=True)
            if not self.c["with_pt"]: # the skies decouple (block-diagonal precision, per-sky marginalised parameters and diagonal prior): one small QR per sky instead of the dense joint problem
                g = self.Ng; chi2_bg = [self.get_chi2_marg([Tng_k[i] - self.y_sky[i]], [Tg_bk[i]], [self.p_sky[i]], prior=(self.P_bg_prior[i*g:(i+1)*g, i*g:(i+1)*g], self.z_bg_prior[i*g:(i+1)*g])) for i in range(self.nsky)]
                chi2, bg = sum(array([c for c, _ in chi2_bg])), concatenate([b for _, b in chi2_bg])
            else:
                _Tng_k, _Tg_bk, _p = [concatenate(Tng_k)-self.y_all], [block_diag(*Tg_bk)], [self.p_all]
                Tng1_k, Tg1_bk = [], []
                for i in range(self.nsky):
                    Tng1_k_i, Tg1_bk_i = self.get_loop(self.b_sky, i_sky=i, marg=True) 
                    Tng1_k.append(Tng1_k_i); Tg1_bk.append(Tg1_bk_i)
                _Tng_k.append(concatenate(Tng1_k)); _Tg_bk.append(block_diag(*Tg1_bk)); _p.append(self.p_all_p1loop_size)
                chi2, bg = self.get_chi2_marg(_Tng_k, _Tg_bk, _p) 
            if self.c["get_maxlkl"]:
                bg_resh = bg.reshape(self.nsky,-1)
                for i in range(self.nsky): 
                    self.b_sky[i].update({p: b for p, b in zip(self.bg_name, bg_resh[i])})

        # unmarginalised likelihood
        if not self.marg_lkl or self.c["get_maxlkl"]:
            Tng_k_sky, _ = self.get_model(b_sky=self.b_sky, cosmo_engine=cosmo_engine, cosmo_module=cosmo_module, cosmo_dict=cosmo_dict, need_cosmo_update=(not self.marg_lkl) and need_cosmo_update, marg_lkl=False) # update cosmo only if self.marg_lkl is false. If self.marg_lkl is True, the cosmology has already being updated above in this likelihood call
            Tng_k = concatenate(Tng_k_sky)
            if hessian_type is not None: chi2 = self.get_chi2_for_hessian(Tng_k, self.p_all, T_k_2=self.Tng_k_cache, hessian_type=hessian_type)
            else: chi2 = self.get_chi2_non_marg(Tng_k-self.y_all, self.p_all)
            if self.c["with_pt"]: pass # TODO
        
        # caching best fit: done here in the loglkl, since we need the bestfit values of Gaussian parameters from get_maxlkl
        cache_output = self.c["cache"] or self.c["write"]["fake"] or self.c["write"]["save"] or self.c['write']['plot']
        if cache_output and (not self.marg_lkl or self.c["get_maxlkl"]): # TODO: pass the cache flag as an argument of the loglkl instead, but for that I'd need to modify the io_pb
            for i in range(self.nsky): 
                chi2_i = self.get_chi2_non_marg(Tng_k_sky[i]-self.y_sky[i], self.p_sky[i])
                Tng_k_i = self.correlator_sky[i].get(self.b_sky[i], concatenated=False) 
                self.set_out(Tng_k_i, chi2_i, self.b_sky[i], i_sky=i)
        
        prior = self.get_prior(self.b_sky) 
        lkl = - 0.5 * chi2 + prior
        return lkl

    def get_eft_parameters(self, in_eft_prior_format=False): # all values eft parameters including the marginalised ones (such that the likelihood is maximised)
        """EFT parameters per sky of the last evaluation (marginalised ones at their best fit with get_maxlkl), or as {name: [value per sky]}."""
        if in_eft_prior_format: 
            eft_param_key = list(self.b_sky[0].keys())
            eft_param_val = array([list(b_sky.values()) for b_sky in self.b_sky]).T.tolist()
            eft_param_dict = {key: val for key, val in zip(eft_param_key, eft_param_val)}
            return eft_param_dict
        else: return self.b_sky

    def set_model_cache(self):
        """Cache the stored masked model (out[i]['y'], the mode after a cached evaluation) for the 'H' measure: Tng_k_sky_cache, Tng_k_cache (None before)."""
        self.Tng_k_sky_cache = [self.out[i]['y'] for i in range(self.nsky)] if hasattr(self, 'out') else self.nsky * [None]
        self.Tng_k_cache = concatenate(self.Tng_k_sky_cache) if not any(x is None for x in self.Tng_k_sky_cache) else None
        return

    def write(self):
        """Write the stored outputs (fake data, best fit, plots, as the write flags say) with `ReadWrite.write`."""
        self.io.write(self.c, self.d_sky, self.out)
    
    def set_out(self, y_arr, chi2, eft_parameters, M=None, i_sky=0):
        """Store the outputs of sky i_sky for `write`: masked model vector 'y' (Pk or Cf [+ Bk] [+ alphas]), per-multipole arrays for the plots,
        chi2, EFT parameters and, with a classy engine M, the cosmology. y_arr: ``correlator.get(..., concatenated=False)``, the Pk (or Cf)
        array (Nl, Nk), the Bk array, or [Pk, Bk]."""

        # make sure we have an out slot
        if not hasattr(self, 'out') or self.out is None:
            self.out = [{} for _ in range(self.nsky)]

        outputs = {o.strip() for o in self.c['output'].split(',')}

        # --------------------------------------------------
        # 1) split Pk / Bk from y_arr
        # --------------------------------------------------
        if 'bPk' in outputs and 'bBk' in outputs: pk_block, bk_block = y_arr[0], y_arr[1]
        elif 'bPk' in outputs: pk_block = y_arr
        elif 'bCf' in outputs: pk_block = y_arr
        elif 'bBk' in outputs: bk_block = y_arr

        # --------------------------------------------------
        # 2) build the joint masked vector Pk [+Bk][+alpha]
        # --------------------------------------------------

        pieces = []

        # Pk first (or Cf), if present
        if 'bPk' in outputs or 'bCf' in outputs:
            pk_flat = np.asarray(pk_block).reshape(-1)
            pieces.append(pk_flat)

        # then Bk, if present
        if 'bBk' in outputs and bk_block is not None:
            bk_flat = np.asarray(bk_block).reshape(-1)
            pieces.append(bk_flat)

        # then BAO α, if present
        if self.c.get("with_bao_rec", False) and self.alpha_sky[i_sky] is not None:
            alpha_flat = np.asarray(self.alpha_sky[i_sky]).reshape(-1)
            pieces.append(alpha_flat)

        model_concat = np.concatenate(pieces)
        self.out[i_sky]['y'] = model_concat[self.m_sky[i_sky]] # apply the precomputed mask from the data

        # --------------------------------------------------
        # 3) P(k) part for plotting / ASCII 
        # --------------------------------------------------
        if 'bPk' in outputs or 'bCf' in outputs:
            xmask = self.d_sky[i_sky]['mask_arr']   # list of per-ℓ masks
            self.out[i_sky]['y_arr'] = [pk_block[i, xmask_i] for i, xmask_i in enumerate(xmask)]
            self.out[i_sky]['x_unmasked'] = self.d_sky[i_sky]['x']
            self.out[i_sky]['y_arr_unmasked'] = pk_block

        # --------------------------------------------------
        # 4) B(k) part for plotting
        # --------------------------------------------------
        if 'bBk' in outputs and bk_block is not None:
            fd = self.d_sky[i_sky]
            xmask_arr = fd.get('bk_model_mask_arr', fd.get('bk_mask_arr'))
            if xmask_arr is not None:
                self.out[i_sky]['bk_arr'] = [bk_block[i, xmask_i] for i, xmask_i in enumerate(xmask_arr)]
            else:
                xmask = self.d_sky[i_sky]['bk_mask']   # shared mask for all multipoles
                self.out[i_sky]['bk_arr'] = bk_block[:, xmask]
            from pybird._io_bk_trim import expand_bk_output
            expanded = expand_bk_output(fd, bk_block)
            self.out[i_sky]['bk_unmasked'] = expanded # (nmult, M0): the fake writer needs the multipole axis
            self.out[i_sky]['bk_arr_unmasked'] = expanded

        # --------------------------------------------------
        # 5) BAO α for writer
        # --------------------------------------------------
        if self.c.get("with_bao_rec", False):
            self.out[i_sky]['alpha'] = self.alpha_sky[i_sky]

        # --------------------------------------------------
        # 6) chi2, EFT parameters, optional cosmology
        # --------------------------------------------------
        self.out[i_sky]['chi2'] = chi2
        self.out[i_sky]['eft_parameters'] = eft_parameters

        if M is not None:
            self.out[i_sky]['cosmo'] = {
                'omega_b': M.omega_b(),
                'omega_cdm': M.Omega0_cdm() * M.h() ** 2,
                'Omega_k': M.Omega0_k(),
                'Omega_nu': M.Omega_nu,
            }
            self.out[i_sky]['cosmo'].update(
                M.get_current_derived_parameters(["Omega_m", "h", "A_s", "n_s", "sigma8"])
            )
