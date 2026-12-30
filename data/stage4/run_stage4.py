"""Run the Stage IV forecast of inference/stage4.ipynb from the all-in-one configuration run_stage4.yaml.

    python data/stage4/run_stage4.py                          # seven bins: ~2.4 h on an Apple M4 Max, ~20 GB of memory
    python data/stage4/run_stage4.py --quick                  # one bin, fewer nodes and chains: a few minutes
    python data/stage4/run_stage4.py --skies z1 z2 --out runs/stage4_z12
    python data/stage4/run_stage4.py my_config.yaml           # another all-in-one file with the same sections

The file holds three sections: run_config and likelihood_config (those of pybird.run.Run), and run (the arguments of Run.run);
an optional quick section overrides them with --quick. The results go to <out>/stage4.h5 and <out>/stage4_summary.json.
"""
import argparse, time, warnings
from pathlib import Path
import numpy as np, yaml

def merge(a, b):
    """a updated recursively with b."""
    return {**a, **{k: merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()}}

def load(path, quick=False, skies=None):
    """(run_config, likelihood_config, run options) of an all-in-one YAML file: data_path relative to the file, EFT prior means and ranges
    given as numbers broadcast to every sky, lists of the file's skies restricted to those kept (skies, or those of the quick section)."""
    path = Path(path).resolve(); c = yaml.safe_load(open(path))
    if quick: q = c.get('quick', {}); c, skies = merge(c, {k: v for k, v in q.items() if k != 'skies'}), skies or q.get('skies')
    rc, lc, ro = c['run_config'], c['likelihood_config'], c.get('run', {})
    names = list(lc['sky']); skies = skies or names
    if unknown := set(skies) - set(names): raise ValueError(f'skies {sorted(unknown)} not in the configuration ({names})')
    idx = [names.index(s) for s in skies]
    lc['sky'] = {s: lc['sky'][s] for s in skies}
    for p in lc['eft_prior'].values():
        for k in ('mean', 'range'):
            if k in p: p[k] = [float(p[k][i]) for i in idx] if isinstance(p[k], list) else [float(p[k])] * len(skies)
    lc['data_path'] = str((path.parent / lc['data_path']).resolve())
    return rc, lc, ro

def summary(o, rc):
    """Print the best fits, the sampler diagnostics and the posterior against the fiducial cosmology."""
    for name, r in o.items():
        if 'min chi2' in r:
            print(f"{name}: chi2 {r['min chi2']:.3f}" + (f" (exact {r['min chi2 exact']:.3f})" if 'min chi2 exact' in r else '') + f", {r['ndata']} data points, {r['elapse time (sec.)'] / 60:.1f} min")
            for s in r.get('stages', []): print(f"  stage {s['stage']} ({s['nodes']} nodes per parameter): chi2 {s['min chi2']:.3f}, {s['elapse time (sec.)']:.0f} s")
        if 'samples' not in r: continue
        print(f"{name}: {r['elapse time (sec.)'] / 60:.1f} min" + (f" (surrogate {r['surrogate time (sec.)'] / 60:.1f} min)" if 'surrogate time (sec.)' in r else ''))
        if 'extras' in r and 'rhat' in r['extras']: e = r['extras']; print(f"  ESS min {np.min(e['ess_min']):.0f}, divergences {e['divergences']:.3f}, max R-hat - 1 {np.max(e['rhat']) - 1:.1e}")
        names, nc = list(r['free parameters']), len(rc['free_cosmo_name'])
        x, w = np.asarray(r['samples'])[:, :nc], None
        if 'reweight' in r:
            rw = r['reweight']; x, w = np.asarray(rw['samples'])[:, :nc], np.asarray(rw['weights'])
            print(f"  reweighting of {rw['n']} draws with the exact model: ESS/N {rw['ess_over_n']:.3f}, largest mean shift {np.max(np.abs(rw['shift_sigma'])):.3f} sigma (noise {rw['shift_noise_sigma']:.3f})")
        mean = np.average(x, axis=0, weights=w); std = np.sqrt(np.average((x - mean)**2, axis=0, weights=w))
        print(f"  {'':>14} {'fiducial':>9} {'mean':>9} {'std':>9} {'shift':>7}" + ('  (reweighted)' if w is not None else ''))
        for i, k in enumerate(names[:nc]):
            t = rc['fiducial_cosmo'][k]; print(f"  {k:>14} {t:9.5f} {mean[i]:9.5f} {std[i]:9.5f} {(mean[i] - t) / std[i]:+6.2f}σ")

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', nargs='?', default=Path(__file__).with_name('run_stage4.yaml'), help='all-in-one YAML file (default: run_stage4.yaml next to this script)')
    ap.add_argument('--quick', action='store_true', help='apply the quick section of the file')
    ap.add_argument('--skies', nargs='+', help='skies to keep (default: all, or those of the quick section)')
    ap.add_argument('--out', default='stage4_run', help='output folder (default: ./stage4_run)')
    ap.add_argument('--name', default='stage4', help='output file names: <name>.h5, <name>_summary.json')
    ap.add_argument('-v', '--verbose', action='store_true')
    a = ap.parse_args()

    rc, lc, ro = load(a.config, a.quick, a.skies)
    from pybird.config import set_jax_enabled
    set_jax_enabled(True, x64=rc.get('x64')) # before any PyBird object is created
    warnings.filterwarnings('ignore', message='Closed-over constant') # the large data matrices are baked into the jitted program
    from pybird.run import Run

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f"skies {list(lc['sky'])}, output {out.resolve()}")
    t0 = time.time()
    R = Run(rc, lc, str(out), verbose=a.verbose)
    print(f"set-up {time.time() - t0:.0f} s: {R.I.L.y_all.shape[0]} data points, {R.I.L.Ng} marginalised EFT parameters")
    o = R.run(**ro, save_to_file=True, hash_file=a.name, verbose=a.verbose)
    print(f"total {(time.time() - t0) / 60:.0f} min")
    summary(o, rc)
