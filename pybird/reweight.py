"""Importance reweighting of a chain sampled on a fast posterior (Taylor/Chebyshev surrogate, emulators) to the exact one:
a thinned set of samples x_i gets log w_i = log p_exact(x_i) - log p_chain(x_i), where p_exact comes from the same run and likelihood configs
with the surrogate switched off and the Boltzmann engine replaced (default CLASS at its default precision; with a `cmb:` block one CLASS call
gives both P(k) and the lensed C_ell). The exact posteriors are evaluated in spawned worker processes (one thread each), in chunks that can be
saved and resumed; or, with boltzmann 'same' and a JAX engine, in the sampling process (Run.reweight: the run's own engine without the surrogate,
jitted and vmapped over batches of samples). Thinning: n random samples, or every `thin`-th draw of each chain. Called by Run (run config `reweight:`) or directly.
"""
import os, time, tempfile, json, hashlib
from copy import deepcopy
import numpy as np

SURROGATE_KEYS = ('taylor', 'surrogate', 'chebyshev', 'jax_jit', 'vectorize', 'emulate', 'reweight') # dropped from the run config of the exact posterior
DEFAULTS = {'boltzmann': 'class', 'n': 2000, 'thin': None, 'batch': 8, 'n_workers': None, 'chunk': 10, 'settings': {}, 'out_dir': None, 'seed': 0}

def exact_run_config(run_config, boltzmann='class'):
    """The run config of the exact posterior: surrogate and JAX switches removed, Boltzmann engine replaced"""
    if run_config.get('measure') or run_config.get('debiasing'): raise NotImplementedError('reweight: the measure and debiasing are defined on the surrogate only')
    return {**{k: v for k, v in run_config.items() if k not in SURROGATE_KEYS}, 'boltzmann': boltzmann}

def thin(samples, n, seed=0, step=None):
    """n samples drawn without replacement from the flattened chain (..., ndim), or (step) every step-th draw along the first axis, i.e. of each chain
    for a (draws, chains, ndim) chain: (samples, flat indices)"""
    samples = np.asarray(samples); flat = samples.reshape(-1, samples.shape[-1])
    if step: idx = np.arange(len(flat)).reshape(samples.shape[:-1])[::step].reshape(-1)
    else: idx = np.sort(np.random.default_rng(seed).choice(len(flat), min(n, len(flat)), replace=False))
    return flat[idx], idx

### workers (module level: spawned processes import this module)
_W = {}
def _init(run_config, likelihood_config, settings):
    from pybird.run import Run
    lc = deepcopy(likelihood_config); lc['write'] = {k: False if isinstance(v, bool) else v for k, v in lc.get('write', {}).items()}
    R = Run(run_config, lc, tempfile.gettempdir(), verbose=False)
    if settings: R.I.M.set(settings) # Boltzmann precision settings (classy keys)
    _W['logp'] = R.I.init(cosmo_prior=R.c['cosmo_prior'], ext_probe=R.c['ext_probe'], ext_loglkl=R.c['ext_loglkl'], jax_jit=False, taylor=False, verbose=False)[0] # init: covariance (Hartlap, Percival) correction as in the chain

def _logp(x):
    try: v = float(_W['logp'](x))
    except Exception: return -np.inf # Boltzmann failure: zero weight (counted in the diagnostics)
    return v if np.isfinite(v) and v > -1e25 else -np.inf # Inference._safe: -1e30 for a failed model: zero weight, as in exact_logp_vmapped

def fingerprint(run_config, likelihood_config, settings=None):
    """Identity of the exact posterior (configs and Boltzmann settings): a saved chunk is reused only for the same target"""
    return hashlib.sha256(json.dumps([run_config, likelihood_config, settings or {}], sort_keys=True, default=repr).encode()).hexdigest()

def _work(job):
    j, X, path, fp = job; t0 = time.time(); lp = np.array([_logp(x) for x in X])
    if path: tmp = path + '.tmp.npz'; np.savez(tmp, x=X, logp=lp, fingerprint=fp); os.replace(tmp, path)
    return j, lp, time.time() - t0

def saved_chunks(x, chunk, out_dir, fp):
    """log p of the chunks of x saved in out_dir for the same points and target fingerprint (NaN elsewhere), and the jobs left"""
    lp, jobs = np.full(len(x), np.nan), []
    for j in range(0, len(x), chunk):
        path = os.path.join(out_dir, f'reweight_{j // chunk:05d}.npz') if out_dir else None
        if path and os.path.exists(path):
            c = np.load(path)
            if 'fingerprint' in c.files and str(c['fingerprint']) == fp and np.array_equal(c['x'], x[j:j + chunk]): lp[j:j + chunk] = c['logp']; continue # chunks without a fingerprint: misses
        jobs.append((j, x[j:j + chunk], path, fp))
    return lp, jobs

def exact_logp(run_config, likelihood_config, x, settings=None, n_workers=None, chunk=10, out_dir=None, verbose=True):
    """log p_exact at the rows of x (run_config already the exact one), on n_workers spawned processes; chunks saved in out_dir are reused
    when both their points and the fingerprint of the target (configs, settings) match"""
    from multiprocessing import get_context
    x = np.asarray(x, dtype=float); lp, jobs = saved_chunks(x, chunk, out_dir, fingerprint(run_config, likelihood_config, settings))
    if out_dir: os.makedirs(out_dir, exist_ok=True)
    if not jobs: return lp
    nw = min(n_workers or os.cpu_count(), max(len(jobs), 1)); t0 = time.time()
    if verbose: print(f'reweight: {len(x)} points, {len(jobs)} chunks to evaluate on {nw} workers', flush=True)
    omp = os.environ.get('OMP_NUM_THREADS'); os.environ['OMP_NUM_THREADS'] = '1' # inherited by the spawned workers
    try:
        with get_context('spawn').Pool(nw, initializer=_init, initargs=(run_config, likelihood_config, settings or {})) as pool:
            for k, (j, l, t) in enumerate(pool.imap_unordered(_work, jobs)):
                lp[j:j + len(l)] = l
                if verbose: print(f'reweight: chunk {k + 1}/{len(jobs)} in {t:.0f} s ({time.time() - t0:.0f} s elapsed)', flush=True)
    finally:
        if omp is None: os.environ.pop('OMP_NUM_THREADS')
        else: os.environ['OMP_NUM_THREADS'] = omp
    return lp

def exact_logp_vmapped(logp, x, batch=8, verbose=True):
    """log p at the rows of x in this process: logp (one point, JAX-traceable) jitted and vmapped over batches of `batch` rows (the last one padded: one compilation)"""
    import jax
    x = np.asarray(x); f, pad = jax.jit(jax.vmap(logp)), -len(x) % batch; xp = np.vstack([x, np.repeat(x[-1:], pad, 0)]); t0, out = time.time(), []
    for i in range(0, len(xp), batch):
        out.append(np.asarray(f(jax.numpy.asarray(xp[i:i + batch])), dtype=float))
        if verbose and i == 0: print(f'reweight: first batch of {batch} (with compilation) in {time.time() - t0:.0f} s', flush=True)
    lp = np.concatenate(out)[:len(x)]; lp[lp < -1e25] = -np.inf # Inference._safe: -1e30 for a failed model: zero weight
    return lp

def diagnostics(x, logp_chain, logp_exact, names=None):
    """Weights and their diagnostics: Kish ESS, per-parameter weighted vs unweighted means (shift in units of the unweighted std, with its
    Monte Carlo noise sqrt(1/ESS - 1/N) expected for independent samples) and std ratios, and the spread of log p_exact - log p_chain"""
    le = np.asarray(logp_exact, dtype=float); le = np.where(le > -1e25, le, -np.inf) # the -1e30 sentinel of Inference._safe is a failure
    dl = le - np.asarray(logp_chain); ok = np.isfinite(dl); n = int(ok.sum())
    if n == 0: raise ValueError(f'reweight: all {len(dl)} exact log posteriors failed (-inf or the -1e30 sentinel): no usable weight')
    lw = np.where(ok, dl, -np.inf); w = np.exp(lw - lw[ok].max()); w /= w.sum(); ess = 1. / np.sum(w**2)
    m, s = x[ok].mean(0), x[ok].std(0); mw = w @ x; sw = np.sqrt(w @ (x - mw)**2)
    names = list(names) if names is not None else [f'p{i}' for i in range(x.shape[1])]
    return {'samples': x, 'weights': w, 'logw': lw, 'logp_exact': le, 'logp_chain': np.asarray(logp_chain), 'free parameters': names,
            'n': len(x), 'n_failed': len(x) - n, 'ess': ess, 'ess_over_n': ess / n, 'mean': m, 'std': s, 'mean_w': mw, 'std_w': sw,
            'shift_sigma': (mw - m) / s, 'shift_noise_sigma': np.sqrt(max(1. / ess - 1. / n, 0.)), 'std_ratio': sw / s,
            'dlogp': {'mean': dl[ok].mean(), 'std': dl[ok].std(), 'min': dl[ok].min(), 'max': dl[ok].max()}}

def summary(r):
    """Printable summary of a diagnostics dict"""
    d = r['dlogp']; out = [f"reweight: {r['n']} points ({r['n_failed']} failed), ESS/N {r['ess_over_n']:.3f}, dlogp mean {d['mean']:.3f} std {d['std']:.3f} [{d['min']:.3f}, {d['max']:.3f}]; shift noise {r['shift_noise_sigma']:.3f} sigma"]
    out += [f"  {k:>16s}  {m: .5g} ± {s:.3g}  ->  {mw: .5g} ± {sw:.3g}   shift {z:+.3f} sigma, std ratio {q:.3f}" for k, m, s, mw, sw, z, q in zip(r['free parameters'], r['mean'], r['std'], r['mean_w'], r['std_w'], r['shift_sigma'], r['std_ratio'])]
    return '\n'.join(out)

def reweight(run_config, likelihood_config, samples, logp, names=None, boltzmann='class', n=2000, thin=None, batch=8, n_workers=None, chunk=10, settings=None, out_dir=None, seed=0, exact=None, verbose=True):
    """Thin the chain (..., ndim) to n random samples, or to every `thin`-th draw of each chain of a (draws, chains, ndim) chain, and reweight them to the
    exact posterior: of run_config with `boltzmann` (+ classy `settings`) in worker processes, or `exact` (log p of one point, JAX-traceable), evaluated
    here, jitted and vmapped over `batch` samples. logp: log p_chain of every sample (same shape as samples[..., 0]) or a callable evaluated at the
    thinned ones. Returns the diagnostics dict (thinned samples, weights, ESS/N, mean shifts in sigma, std ratios, dlogp spread) with 'index' (flat
    indices of the thinned samples) and timing."""
    t0 = time.time(); x, idx = globals()['thin'](samples, n, seed, step=thin) # the module function (the argument shadows it)
    lc = np.asarray([float(logp(xi)) for xi in x]) if callable(logp) else np.asarray(logp).reshape(-1)[idx]
    if exact is not None: le = exact_logp_vmapped(exact, x, batch=batch, verbose=verbose)
    else: le = exact_logp(exact_run_config(run_config, boltzmann), likelihood_config, x, settings=settings, n_workers=n_workers, chunk=chunk, out_dir=out_dir, verbose=verbose)
    r = {**diagnostics(x, lc, le, names), 'index': idx, 'thin': thin, 'boltzmann': boltzmann, 'settings': dict(settings or {}), 'elapse time (sec.)': time.time() - t0}
    if verbose: print(summary(r), flush=True)
    return r
