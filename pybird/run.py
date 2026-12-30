"""Run: cosmological inference from a run config and a likelihood config (YAML files or dicts)."""
import os, sys, json
from copy import deepcopy
import numpy as np
from numpy import savetxt, printoptions, ndarray
from time import perf_counter as tic
from scipy import stats
import h5py
import yaml
from pybird.io_pb import save_dict_to_hdf5
from pybird._sampler_diagnostics import efficiency
def pvalue(minchi2, dof): return 1. - stats.chi2.cdf(minchi2, dof)

def summary_dict(d, max_size=1000):
    """JSON-ready copy of a Run output dict: arrays up to max_size entries as lists, larger ones (samples, chains, weights) left to the h5 file"""
    if isinstance(d, dict): return {str(k): v for k, v in ((k, summary_dict(v, max_size)) for k, v in d.items()) if v is not None or d[k] is None}
    if isinstance(d, (list, tuple)): return [summary_dict(v, max_size) for v in d]
    if hasattr(d, 'shape') and hasattr(d, 'dtype'): return np.asarray(d).tolist() if np.size(d) <= max_size and np.asarray(d).dtype.kind in 'biuf' else None
    if isinstance(d, (bool, int, float, str)) or d is None: return d
    if isinstance(d, np.generic): return d.item()
    return None # objects (sampler instances, functions)

def sampler_list(samplers, options=None):
    """Samplers as a list, and one options dict per sampler: a single dict (or None) applies to every sampler."""
    samplers = [samplers] if isinstance(samplers, str) else list(samplers)
    options = len(samplers) * [options or {}] if options is None or isinstance(options, dict) else list(options)
    if len(options) != len(samplers): raise ValueError(f'samplers_options: {len(options)} entries for {len(samplers)} samplers')
    return samplers, options

class Run():
    """Cosmological inference with PyBird from a run config and a likelihood config: minimisers, samplers, surrogates, outputs.

    ``Run(run_config, likelihood_config, output_folder)``, the configs as YAML paths or dicts. With vectorize, taylor or measure, jax_jit is
    switched on; with jax_jit, JAX is switched on and every write flag of the likelihood config off.

    Run config keys (defaults in brackets):

    * free_cosmo_name [omega_cdm, h, ln10^{10}A_s]: sampled cosmological parameters; a name 'p1+p2' samples the sum, with p1 free or fixed in
      fiducial_cosmo and p2 derived (e.g. 'w0_fld+wa_fld': Chebyshev grids in (w0, w0 + wa) avoid w0 + wa > 0).
    * fiducial_cosmo: fiducial cosmology (fixed values, starting point).
    * boltzmann ['class'], free_nuisance_name, fiducial_nuisance, flat_prior, cmb: passed to `Inference`. flat_prior {name: [low, high]}: -inf
      outside, and the minimiser bounds; a key 'p1+p2' bounds the sum, e.g. {'w0_fld+wa_fld': [-inf, 0.]}. cmb: CMB likelihoods evaluated with
      the cosmology (`pybird.cmb`; preset 'p_act' (default), 'pr4', 'pr4_act', or use: [pieces]; free, fiducial, gauss_prior, data_path), with
      boltzmann 'bonici' (Capse spectra), or 'class' / 'hi_class' on the exact path.
    * cosmo_prior [False], cosmo_prior_config: Gaussian prior on cosmological parameters ({name: [...], mean: [...], inv_mat: [[...]]}).
    * ext_probe [False], ext_loglkl: an external log-likelihood of the parameter vector, added to the posterior.
    * measure, taylor_measure, debiasing [False], hessian_type ('H', 'F' or 'FH'): log-measure 0.5 log det H added to the posterior (taylor_measure:
      Taylor-expanded), or debiasing shift of the samples.
    * vectorize [False]: vectorised log-posterior (emcee, zeus); jax_jit [False]; emulate [None]: switch the PyBird emulator on or off (None: the
      likelihood config's with_emu).
    * taylor [False] (alias surrogate): sample on the fast surrogate: Taylor expansion of order taylor_order [3] (taylor_ad_mode 'jacfwd' or
      'serial_jvp'), or Chebyshev nodes for the parameters in chebyshev.
    * chebyshev [[]]: free cosmological parameters interpolated on Chebyshev nodes (list or 'all'; with taylor).
    * chebyshev_nodes [None]: nodes per parameter (int or dict; default inference.CHEBYSHEV_NODES: 7 in omega_cdm and h, 5 in ln10^{10}A_s, 3 in
      omega_b and n_s, 5 otherwise). The boxes reuse the Fisher sigma of the last staged-minimisation stage, with the Gaussian cosmological prior.
    * chebyshev_nsigma [3]: the boxes span +-nsigma Fisher errors around the best fit, within the flat prior; without a JAX-differentiable Boltzmann
      code, the Fisher matrix is that of a coarse surrogate (chebyshev_coarse_nodes [5] per parameter) on inference.CHEBYSHEV_BOUNDS, and the
      boxes stay within them.
    * chebyshev_minimizer_stages [[['fixed', 3], [1.5, 3], [0.5, 3]]]: minimisation on a sequence of Chebyshev surrogates, [box, nodes(, shrink)]:
      box 'fixed' (chebyshev_bounds, else inference.CHEBYSHEV_BOUNDS), or around the previous best fit with width min(2 nsigma sigma, shrink x
      previous box width), shrink default 1/3; [] to minimise on the sampler's surrogate.
    * chebyshev_bounds [{}]: explicit Chebyshev boxes {name: [low, high]}; minimizer_bounds [{}]: minuit bounds {name: [low, high]}.
    * x64 [None]: JAX precision when JAX is switched on (False: float32; None keeps the current choice).
    * bestfit_check [False]: with the surrogate, also the exact chi2 at each best fit ('min chi2 exact' in the minimiser output).
    * pte [False]: goodness of fit at each best fit (`Inference.get_pte`: effective number of parameters and probability to exceed).
    * reweight [False]: importance reweighting of each sampler's chain to the exact posterior (`pybird.reweight`; True or a dict of its options
      boltzmann, n, thin, batch, n_workers, chunk, settings, out_dir, seed): boltzmann 'same' evaluates the run's own (JAX) engine without the
      surrogate in this process, jitted and vmapped over batch samples; thin: every thin-th draw of each chain (NUTS: of the (draws, chains)
      chain; otherwise of the flat samples) instead of n random samples.

    Attributes:
        c: run options (the keys above, defaults filled in); kwargs: the options passed to `Inference`.
        run_config, likelihood_config_input: the configs as given (`reweight` rebuilds the exact posterior from them); likelihood_config: as used.
        path_to_output: output folder.
        I: the `Inference`.

    Example::

        R = Run('run.yaml', 'likelihood.yaml', 'output')
        out = R.run(minimizers='minuit', samplers='emcee')
    """
    def __init__(self, *args, verbose=True):

        if isinstance(args[0], (str, os.PathLike)): # if providing paths to config yaml file
            path_to_run_config, path_to_likelihood_config, self.path_to_output = map(os.fspath, args[:3])

            if not os.path.exists(self.path_to_output): raise Exception("path to output directory: %s not found" % self.path_to_output)

            def read_config(path_to_config):
                if not os.path.isfile(path_to_config): raise Exception("path to config file: %s not found" % path_to_config)
                with open(path_to_config, 'r') as stream: return yaml.safe_load(stream)
            run_config, self.likelihood_config = read_config(path_to_run_config), read_config(path_to_likelihood_config)

        elif isinstance(args[0], dict): # if providing directly the config dicts
            run_config, self.likelihood_config, self.path_to_output = args[:3]

        self.run_config, self.likelihood_config_input = deepcopy(run_config), deepcopy(self.likelihood_config) # as given: the exact posterior of `reweight` is rebuilt from them
        self.c = {}
        def set_args(option, default):
            if option not in run_config: self.c[option] = default
            else: self.c[option] = run_config[option]
            if verbose: print ('%s: %s' % (option, self.c[option]))

        set_args('free_cosmo_name', ['omega_cdm', 'h', 'ln10^{10}A_s'])
        set_args('fiducial_cosmo', {'omega_b': 0.02235, 'omega_cdm': 0.120, 'h': 0.675, 'ln10^{10}A_s': 3.044, 'n_s': 0.965})
        set_args('cosmo_prior', False)
        set_args('ext_probe', False)
        set_args('ext_loglkl', None)
        set_args('measure', False)
        set_args('taylor_measure', False)
        set_args('debiasing', False)
        set_args('hessian_type', None)
        set_args('vectorize', False)
        set_args('emulate', None)
        if 'surrogate' in run_config: # alias: sample on the fast surrogate (Taylor and/or Chebyshev, see 'chebyshev')
            if 'taylor' in run_config and run_config['taylor'] != run_config['surrogate']: raise ValueError("Run config: 'surrogate' is an alias of 'taylor'; give one of them, or the same value.")
            run_config = {**run_config, 'taylor': run_config['surrogate']}
        set_args('taylor', False)
        set_args('jax_jit', False)
        set_args('taylor_order', 3)
        set_args('taylor_ad_mode', 'jacfwd')
        set_args('chebyshev', [])
        set_args('chebyshev_nodes', None)
        set_args('chebyshev_nsigma', 3.)
        set_args('chebyshev_coarse_nodes', 5)
        set_args('chebyshev_minimizer_stages', [['fixed', 3], [1.5, 3], [0.5, 3]])
        set_args('chebyshev_bounds', {})
        set_args('minimizer_bounds', {})
        set_args('reweight', False) # importance reweighting of each sampler's chain to the exact posterior (pybird.reweight; True or a dict of its options: boltzmann ('same': in process), n, thin, batch, n_workers, chunk, settings, out_dir, seed)
        set_args('x64', None) # JAX precision: False = float32, None = keep the current choice
        set_args('bestfit_check', False) # exact chi2 at the surrogate best fit
        set_args('pte', False) # goodness of fit at each best fit: Inference.get_pte (N_eff, PTE), added to the minimiser output
        if self.c['taylor_ad_mode'] not in ['jacfwd', 'serial_jvp']:
            raise ValueError("taylor_ad_mode must be 'jacfwd' or 'serial_jvp'")

        self.kwargs = {}
        for option in ['boltzmann', 'free_nuisance_name', 'fiducial_nuisance', 'flat_prior', 'cmb']:
            if option in run_config:
                self.kwargs[option] = run_config[option]
                if verbose: print ('%s: %s' % (option, self.kwargs[option]))

        if self.c['cosmo_prior']: 
            if 'cosmo_prior_config' not in run_config: 
                raise Exception('cosmo_prior: provide a dict \'cosmo_prior_config\'')
            else: 
                print ('cosmo_prior: ', run_config['cosmo_prior_config'])
                self.kwargs['cosmo_prior_config'] = run_config['cosmo_prior_config']

        # setting jax?
        if self.c['vectorize'] or self.c['taylor'] or self.c['measure']: 
            print ('\'vectorize\', \'taylor\', or \'measure\' is True, setting \'jax_jit\' to True')
            self.c['jax_jit'] = True
        if self.c['jax_jit']:
            self.likelihood_config['write'] = {k: False if isinstance(v, bool) else v for k, v in self.likelihood_config['write'].items()} # avoiding jax leak side effects from writing to non-returned dict
            from pybird.config import set_jax_enabled
            set_jax_enabled(True, **({'x64': self.c['x64']} if self.c['x64'] is not None else {}))
        
        from pybird.inference import Inference
        self.I = Inference(self.c['free_cosmo_name'], self.c['fiducial_cosmo'], self.likelihood_config, **self.kwargs, verbose=verbose)
        self.I.taylor_ad_mode, self.I.chebyshev, self.I.chebyshev_nodes, self.I.chebyshev_nsigma, self.I.chebyshev_bounds, self.I.chebyshev_coarse_nodes = self.c['taylor_ad_mode'], self.c['chebyshev'], self.c['chebyshev_nodes'], self.c['chebyshev_nsigma'], self.c['chebyshev_bounds'], self.c['chebyshev_coarse_nodes']

    def run(self, minimizers=None, samplers=None, initial_pos=None, samplers_options=None, return_extras=False, plot_bestfit=False, set_fake=False, sample_fake=False, output=True, save_to_file=False, hash_file='runs_output', verbose=True):
        """Run each minimiser, then each sampler (from the last best fit, or initial_pos), and return {name: results} (if output).

        Minimisers ('minuit', 'minuit_jax', 'adam', 'scipy.optimize', 'onestep'): 'min chi2', 'ndata', 'dof' (data points minus free and marginalised
        parameters), 'p-value', 'bestfit', 'free parameters', 'elapse time (sec.)', and 'stages', 'min chi2 exact', 'pte' when asked. Samplers
        (a name or a list; samplers_options: one dict for all or one per sampler): 'samples', 'free parameters', 'elapse time (sec.)' (set_sampler,
        surrogate build and get_p), 'surrogate time (sec.)', 'reweight'; with return_extras, 'extras' (Inference's setup/production/total timings,
        ESS kind and reliability, native diagnostics), 'ess_min' and 'ess_per_sec' (over that walltime). The Fisher samplers leave their internal
        timings and ESS undefined, as does Nautilus its production time. plot_bestfit: write the best-fit plot; set_fake: write noiseless fake data
        from the best fit (sample_fake: fit them next). save_to_file: <hash_file>.h5 and <hash_file>_summary.json in the output folder.
        """
        outdict = {}
        self.I.taylor_ad_mode, self.I.chebyshev, self.I.chebyshev_nodes, self.I.chebyshev_nsigma, self.I.chebyshev_bounds, self.I.chebyshev_coarse_nodes = self.c['taylor_ad_mode'], self.c['chebyshev'], self.c['chebyshev_nodes'], self.c['chebyshev_nsigma'], self.c['chebyshev_bounds'], self.c['chebyshev_coarse_nodes']
        if minimizers is not None: 
            if type(minimizers) == str: minimizers = [minimizers]
            for minimizer in minimizers: 
                set_minimizer = lambda: self.I.set_minimizer(minimizer=minimizer, cosmo_prior=self.c['cosmo_prior'], ext_probe=self.c['ext_probe'], ext_loglkl=self.c['ext_loglkl'], jax_jit=self.c['jax_jit'], emulate=self.c['emulate'], taylor=self.c['taylor'], taylor_order=self.c['taylor_order'], parameter_bounds=self.c['minimizer_bounds'], verbose=verbose)
                staged = self.c['taylor'] and self.I.need_cosmo_update and self.c['chebyshev_minimizer_stages'] and self.I._chebyshev_names()
                toc = tic()                 # timing starts (staged: includes the surrogate builds)
                if staged: chi2, bestfit, free_param_name = self.I.get_maxp_staged(self.c['chebyshev_minimizer_stages'], set_minimizer, initial_pos=initial_pos, verbose=verbose)
                else:
                    set_minimizer(); toc = tic()
                    if verbose: print('minimisation starts...')
                    chi2, bestfit, free_param_name = self.I.get_maxp(initial_pos=initial_pos)
                elapse_time = tic() - toc   # ... timing ends
                if verbose: print ('minimisation done in %.3f sec.' % elapse_time)
                ndata = self.I.L.y_all.shape[0]
                dof = ndata - len(free_param_name) - self.I.L.Ng # number of data points - free parameters (cosmo + non-marg nuisance) - marg nuisance
                pval = pvalue(chi2, dof)
                if verbose: 
                    print ('min chi2: %.3f, ndata: %.0f, dof: %.0f, p-value: %.3f' % (chi2, ndata, dof, pval))
                    with printoptions(precision=3): print ('bestfit %s: %s' % (free_param_name, bestfit))
                # if save_to_file:
                #     filename = os.path.join(self.path_to_output, 'bestfit_from-%s_%s.txt') % (minimizer, hash_file)
                #     header = "min chi2: %.3f, ndata: %.0f, dof: %.0f, p-value: %.3f \n" % (chi2, ndata, dof, pval)
                #     for key in free_param_name: header += "%s, " % key
                #     savetxt(filename, bestfit, header=header, fmt='%.5e')
                #     if verbose: print ("best-fit saved at %s" % filename)
                outdict[minimizer] = {'min chi2': chi2, 'ndata': ndata, 'dof': dof, 'p-value': pval, 'bestfit': bestfit, 'free parameters': free_param_name, 'elapse time (sec.)': elapse_time}
                if staged and getattr(self.I, 'staged_log', None) is not None: outdict[minimizer]['stages'] = deepcopy(self.I.staged_log)
                if self.c.get('bestfit_check') and self.c['taylor'] and self.I.need_cosmo_update: outdict[minimizer].update(self.bestfit_check(bestfit, verbose=verbose))
                if self.c['pte']: outdict[minimizer]['pte'] = self.I.get_pte(bestfit, taylor=self.c['taylor'], verbose=verbose)
                initial_pos = bestfit # useful to start the sampling at a good place (although in principle also done internally in Inference())
            if plot_bestfit: self.I.plot_bestfit(verbose=verbose)
            if set_fake: outdict[minimizer]['eft parameters'] = self.I.set_fake(sample_fake=sample_fake, verbose=verbose)
        if samplers is not None: 
            samplers, samplers_options = sampler_list(samplers, samplers_options)
            for sampler, options in zip(samplers, samplers_options):
                toc = tic()  # include configuration/compilation (and the surrogate build) in sampler walltime
                surrogate_time = None
                if self.c['taylor'] and self.I.need_cosmo_update and not self.c['taylor_measure']: # the sampler's surrogate, built here to time it apart (set_sampler then reuses it)
                    self.I.set_taylor(self.I._get_bird_correlator, bird_correlator=True, taylor_order=self.c['taylor_order'], verbose=verbose); surrogate_time = tic() - toc
                extras_on = return_extras or bool(self.c.get('reweight')) # the reweighting thins each chain and reuses the sampled log p
                self.I.set_sampler(sampler=sampler, cosmo_prior=self.c['cosmo_prior'], ext_probe=self.c['ext_probe'], ext_loglkl=self.c['ext_loglkl'], measure=self.c['measure'], taylor_measure=self.c['taylor_measure'], debiasing=self.c['debiasing'], hessian_type=self.c['hessian_type'], jax_jit=self.c['jax_jit'], vectorize=self.c['vectorize'], emulate=self.c['emulate'], taylor=self.c['taylor'], taylor_order=self.c['taylor_order'], return_extras=extras_on, options=options, verbose=verbose)
                if verbose: print('sampling starts...')
                if extras_on: samples, free_param_name, extras = self.I.get_p(initial_pos=initial_pos, verbose=verbose)
                else: samples, free_param_name = self.I.get_p(initial_pos=initial_pos, verbose=verbose)
                elapse_time = tic() - toc   # ... timing ends
                if verbose: print ('sampling done in %.3f sec.' % elapse_time)
                # if save_to_file: 
                #     filename = os.path.join(self.path_to_output, 'samples_from-%s_%s.txt') % (sampler, hash_file)
                #     header = self.set_header(free_param_name, elapse_time)
                #     savetxt(filename, samples, header=header)
                #     if verbose: print ("samples saved at %s" % filename)
                outdict[sampler] = {'samples': samples, 'free parameters': free_param_name, 'elapse time (sec.)': elapse_time}
                if surrogate_time is not None: outdict[sampler]['surrogate time (sec.)'] = surrogate_time
                if return_extras:
                    outdict[sampler]['extras'] = extras
                    outdict[sampler]['ess_min'] = extras['ess_min']
                    outdict[sampler]['ess_per_sec'] = efficiency(extras['ess_min'], elapse_time)
                if self.c.get('reweight'): outdict[sampler]['reweight'] = self.reweight(sampler, samples, free_param_name, extras=extras, verbose=verbose)
        if save_to_file: 
            with h5py.File(os.path.join(self.path_to_output, '%s.h5') % hash_file, 'w') as hf: save_dict_to_hdf5(hf, outdict)
            with open(os.path.join(self.path_to_output, '%s_summary.json') % hash_file, 'w') as f: json.dump(summary_dict(outdict), f, indent=1)
        if verbose: print ('-' * 32)
        if output: return outdict
        else: return

    def reweight(self, sampler, samples, free_param_name, extras=None, verbose=True):
        """Importance weights of a sampler's chain against the exact posterior (pybird.reweight). The chain's log p is the sampled one: that of the NUTS
        extras ('logp', aligned with 'chain'), else re-evaluated at the thinned samples. boltzmann 'same': the exact posterior is the run's own engine
        without the surrogate, evaluated here (JAX engine: jitted, vmapped over batches); otherwise rebuilt in worker processes"""
        from pybird.reweight import reweight, DEFAULTS, exact_run_config
        from pybird.inference import JAX_ENGINES
        if sampler in ('fisher', 'fisher_hessian', 'nautilus'): raise ValueError(f'reweight: {sampler} samples are not unweighted draws of the sampled log p')
        o = {**DEFAULTS, **(self.c['reweight'] if isinstance(self.c['reweight'], dict) else {})}
        chain = extras.get('chain') if extras else None
        if chain is not None and extras.get('logp') is not None and np.shape(extras['logp']) == np.shape(chain)[:-1]: samples, logp = chain, extras['logp'] # (draws, chains): thin each chain
        else: logp = self.I.set_logp(cosmo_prior=self.c['cosmo_prior'], ext_probe=self.c['ext_probe'], ext_loglkl=self.c['ext_loglkl'], jax_jit=self.c['jax_jit'], taylor=self.c['taylor'], verbose=False)
        if o['boltzmann'] == 'same':
            if self.I.l['boltzmann'] not in JAX_ENGINES: raise ValueError(f"reweight: boltzmann 'same' evaluates the run's engine in process, which needs a JAX engine {JAX_ENGINES}, not {self.I.l['boltzmann']}")
            exact_run_config(self.run_config) # raises with measure or debiasing (defined on the surrogate only)
            o['boltzmann'], o['exact'] = self.I.l['boltzmann'], self.I.init(cosmo_prior=self.c['cosmo_prior'], ext_probe=self.c['ext_probe'], ext_loglkl=self.c['ext_loglkl'], jax_jit=False, taylor=False, verbose=False)[0] # marginal (or flat-measure) posterior, as sampled; covariance correction as in the chain
        return reweight(self.run_config, self.likelihood_config_input, samples, logp, names=free_param_name, verbose=verbose, **o)

    def bestfit_check(self, bestfit, verbose=True):
        """Exact chi2 (no surrogate; profiled marginalised parameters, priors included, as the minimiser's) at a surrogate best fit"""
        from pybird.inference import JAX_ENGINES
        from pybird import module # the backend's array (after the JAX switch)
        toc = tic(); jit_ok = self.c['jax_jit'] and self.I.l['boltzmann'] in JAX_ENGINES
        chi2 = float(-2. * self.I.init(minimize=True, cosmo_prior=self.c['cosmo_prior'], ext_probe=self.c['ext_probe'], ext_loglkl=self.c['ext_loglkl'], jax_jit=jit_ok, taylor=False, warmup=False, verbose=False)[0](module.array(np.asarray(bestfit, dtype=float))))
        out = {'min chi2 exact': chi2, 'bestfit check time (sec.)': tic() - toc}
        if verbose: print('best-fit check: exact chi2 %.3f (%.0f s)' % (chi2, out['bestfit check time (sec.)']))
        return out

    def set_header(self, free_param_name, elapse_time): 
        """Header of a sample file: data file, run options, fixed cosmology and varying parameters."""
        header = "Samples from %s, generated with PyBird (jax_jit: %s, Boltzmann: %s, vectorize: %s), in %.2f sec.\n" % (
            self.likelihood_config['data_file'], self.c['jax_jit'], self.kwargs.get('boltzmann', 'class'), self.c['vectorize'], elapse_time)
        header += 'fixed cosmology: '
        for key, value in self.c['fiducial_cosmo'].items(): 
            if key not in self.c['free_cosmo_name']: header += "%s: %.5e, " % (key, value)
        header += "\n"
        # header = 'fixed nuisance: '
        # for key, value in self.c['fiducial_nuisance'].items(): 
        #     if key not in self.L.l['free_nuisance_name']: header += "%s: %.4e, " % (key, value)
        # header += "\n"
        header += 'varying parameters: '
        for key in free_param_name: header += '%s, ' % key
        return header
