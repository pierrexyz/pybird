"""CMB likelihoods in the backend array namespace (JAX-differentiable), written from their definitions and checked against the official
likelihood codes, combined by `CMB` into the presets PR4, PR4+ACT and P-ACT (Louis et al. 2025;
DR6-ACT-lite `p_act_lite.yaml` + `act_dr6_lenslike` `actplanck_baseline`; `PACT`):
Planck 2018 low-ell TT (Gibbs, Gjerlow's Python translation in cobaya), Sroll2 or SimAll low-ell EE (table; exact floor or cubic spline),
Planck PR4 CamSpec TT/TE/EE (NPIPE 12.6, power-law foreground residuals; Lewis's Python CamSpec in cobaya),
Planck plik_lite cut at ell 1000/600/600 (PlanckActCut, H. Jense), ACT DR6 CMB-only (ACT-lite, H. Jense), ACT DR6 + Planck PR4 lensing
(Madhavacheril, Qu et al.) with its normalisation and N1 corrections.

Spectra: dict 'tt', 'te', 'ee', 'bb' -> D_ell = l(l+1)C_l/2pi in muK^2, 'pp' -> [l(l+1)]^2 C_l^phiphi / 2pi, indexed by ell from 0
(`spectra_from_capse`). Data: the cobaya packages' data folder (`data_path`, or $PYBIRD_CMB_DATA, or $COBAYA_PACKAGES_PATH/data), and the
ACT-lite SACC file converted to .npz (pybird cache, cmb/) by `prepare_act_lite` on first use (needs `sacc`).
"""
from pybird.module import *
import numpy as np
import os, builtins
from pathlib import Path
def cache_root():
    """PyBird cache directory (platformdirs user cache)."""
    import platformdirs; return platformdirs.user_cache_dir('pybird', 'pybird')

def data_folder(data_path=None):
    """CMB data folder: data_path, else $PYBIRD_CMB_DATA, else $COBAYA_PACKAGES_PATH/data."""
    p = data_path or os.environ.get('PYBIRD_CMB_DATA') or (os.path.join(os.environ['COBAYA_PACKAGES_PATH'], 'data') if 'COBAYA_PACKAGES_PATH' in os.environ else None)
    p = os.path.expanduser(p) if p else p
    if p is None or not os.path.isdir(p): raise FileNotFoundError(f'CMB data folder not found ({p}): pass data_path or set PYBIRD_CMB_DATA to <cobaya packages>/data')
    return Path(p)

def spectra_from_capse(dl, ell):
    """Capse output (dict 'TT'.. 'PP' at integer ell from ell[0]) -> dict 'tt'.. 'pp' indexed from ell = 0 (zeros below ell[0])."""
    pad = int(ell[0]); return {k.lower(): concatenate([zeros(pad), v]) for k, v in dl.items()}

def spectra_from_class(M, lmax):
    """Lensed spectra of a computed classy Class (output tCl,pCl,lCl, lensing yes) -> dict 'tt'.. 'pp' as spectra_from_capse: D_ell in muK^2, PP = [l(l+1)]^2 C_l^phiphi / 2pi."""
    c = M.lensed_cl(lmax); l = np.arange(lmax + 1.); dl = l * (l + 1) / (2 * np.pi) * (M.T_cmb() * 1e6)**2
    return {'tt': c['tt'] * dl, 'te': c['te'] * dl, 'ee': c['ee'] * dl, 'bb': c['bb'] * dl, 'pp': c['pp'] * (l * (l + 1))**2 / (2 * np.pi)}

def _check_lmax(cl, keys, lmax, name):
    for k in keys:
        if cl[k].shape[-1] <= lmax: raise ValueError(f'{name}: {k} needed up to ell = {lmax}, given to {cl[k].shape[-1] - 1}')

### Planck 2018 low-ell TT
class LowlTT:
    """Planck 2018 low-ell TT, ell = 2-29: per-ell Gaussianisation x(C) (cubic interpolating splines of the tabulated cl2x), Gaussian in x, plus
    the Jacobian log dx/dC; -inf outside the tabulated range or where dx/dC < 0; normalised to 0 at mu_sigma (as cobaya)."""
    lmin, lmax = 2, 29
    def __init__(self, data_path=None):
        from scipy.interpolate import InterpolatedUnivariateSpline, PPoly
        d, s = data_folder(data_path) / 'planck_2018_lowT_native', slice(self.lmin - 2, self.lmax - 1)
        cov = np.loadtxt(d / 'cov.txt')[s, s]; self.icov, self.mu = array(np.linalg.inv(cov)), array(np.loadtxt(d / 'mu.txt')[s])
        xcl, xval = np.loadtxt(d / 'cl2x_1.txt')[:, s], np.loadtxt(d / 'cl2x_2.txt')[:, s]; n, nl = xcl.shape
        bounds, B, C = np.zeros((nl, 2)), [], []
        for i in range(nl):  # prior bounds as cobaya: 2 nodes inside the first/last node off the +-5 plateaus
            j = 0
            while abs(xval[j, i] + 5) < 1e-4: j += 1
            k = n - 1
            while abs(xval[k, i] - 5) < 1e-4: k -= 1
            bounds[i] = xcl[j + 2, i], xcl[k - 2, i]
            pp = PPoly.from_spline(InterpolatedUnivariateSpline(xcl[:, i], xval[:, i])._eval_args); B.append(pp.x); C.append(pp.c)
        m = max(len(b) for b in B)  # pad the breakpoints (repeated last one never selected) to stack the ells
        self.breaks = array(np.stack([np.concatenate([b, np.full(m - len(b), b[-1])]) for b in B]))
        self.coef = array(np.stack([np.concatenate([c, np.zeros((4, m - 1 - c.shape[1]))], axis=1) for c in C]))  # (nl, 4, m-1)
        self.nint, self.bounds, self.offset = np.array([len(b) - 1 for b in B]), array(bounds), 0.
        self.offset = self.loglkl({'tt': array(np.concatenate([np.zeros(self.lmin), np.loadtxt(d / 'mu_sigma.txt')[s]]))})

    def loglkl(self, cl, calib=1.):
        """ln L of the spectra dict cl, the model being cl['tt'] / calib^2."""
        _check_lmax(cl, ['tt'], self.lmax, 'LowlTT')
        c, nl = cl['tt'][self.lmin:self.lmax + 1] / calib**2, self.lmax - self.lmin + 1
        i = arange(nl)
        j = clip(vmap_search(self.breaks, c) - 1, 0, array(self.nint) - 1); dx = c - self.breaks[i, j]
        a, b, cc, dd = (self.coef[i, k, j] for k in range(4))
        x, dxdc = ((a * dx + b) * dx + cc) * dx + dd, (3 * a * dx + 2 * b) * dx + cc
        bad = any_(c < self.bounds[:, 0]) | any_(c > self.bounds[:, 1]) | any_(dxdc < 0)
        delta = x - self.mu
        logl = sum(log(where(dxdc > 0, dxdc, 1.))) - 0.5 * delta @ self.icov @ delta - self.offset
        return where(bad, -inf, logl)

def vmap_search(breaks, c):
    """Row-wise searchsorted(breaks[i], c[i], side='right')."""
    return sum(breaks <= c[:, None], axis=1)

def any_(x): return sum(where(x, 1, 0)) > 0

### Planck Sroll2 low-ell EE
class LowlEE:
    """Low-ell EE, ell = 2-29, Sroll2 (table='sroll2', default) or Planck 2018 SimAll (table='simall'): tabulated log-likelihood per ell in steps
    of 1e-4 muK^2 of D_ell. smooth=False: cobaya's floor lookup
    (piecewise constant: zero gradient); smooth=True: cubic spline through the cell centres (C2: gradient and curvature for NUTS and the Fisher;
    linear interpolation would have zero curvature). -inf beyond the table."""
    lmin, lmax, step = 2, 29, 1e-4
    TABLES = {'sroll2': ('planck_sroll2_lowE_native', 'sroll2_prob_table.txt'), 'simall': ('planck_2018_lowE_native', 'prob_table.txt')}
    def __init__(self, data_path=None, smooth=True, table='sroll2'):
        t = np.loadtxt(data_folder(data_path).joinpath(*self.TABLES[table])); self.table, self.smooth, self.n = array(t), smooth, t.shape[0]
        if smooth:
            from scipy.interpolate import CubicSpline
            self.coef = array(CubicSpline(np.arange(self.n) + 0.5, t, axis=0).c)  # (4, n-1, nl), in units of steps

    def loglkl(self, cl, calib=1.):
        """ln L of the spectra dict cl, the model being cl['ee'] / calib^2."""
        _check_lmax(cl, ['ee'], self.lmax, 'LowlEE')
        u, n, l = cl['ee'][self.lmin:self.lmax + 1] / (calib**2 * self.step), self.n, arange(self.lmax - self.lmin + 1)
        if self.smooth:
            v = u - 0.5; i = clip(floor(v), 0, n - 2).astype(int); dx = v - i; c = self.coef
            logl = sum(((c[0, i, l] * dx + c[1, i, l]) * dx + c[2, i, l]) * dx + c[3, i, l])
        else: logl = sum(self.table[clip(floor(u), 0, n - 1).astype(int), l])
        return where(any_(u >= n) | any_(u < 0), -inf, logl)

### Gaussian band powers: plik_lite (PlanckActCut), ACT-lite, ACT + Planck lensing
class Gaussian:
    """-chi^2/2 of band powers d against the model sum_s G_s @ cl_s (+ const), with the inverse covariance icov."""
    def loglkl_model(self, model):
        delta = self.data - model; return -0.5 * delta @ self.icov @ delta

class PlanckActCut(Gaussian):
    """Planck 2018 plik_lite (TT, TE, EE binned D_ell), bins with blmax above lmax_cuts (default 1000, 600, 600: P-ACT) or below lmin_cuts
    removed by an inflated variance (1e10), as in H. Jense's PlanckActCut; model / A_planck^2."""
    def __init__(self, data_path=None, lmin_cuts=(0, 0, 0), lmax_cuts=(1000, 600, 600)):
        d = data_folder(data_path) / 'planck_2018_pliklite_native'; nb, off = (215, 199, 199), 30
        data = np.loadtxt(d / 'cl_cmb_plik_v22.dat')[:, 1]; blmin, blmax = (np.loadtxt(d / f) .astype(int) + off for f in ('blmin.dat', 'blmax.dat'))
        w = np.loadtxt(d / 'bweight.dat'); ls = np.arange(len(w)) + off; w = np.concatenate([np.zeros(off), w * 2 * np.pi / ls / (ls + 1)])
        from scipy.io import FortranFile
        cov = FortranFile(str(d / 'c_matrix_plik_v22.dat'), 'r').read_reals(dtype=float).reshape(int(np.sum(nb)), int(np.sum(nb))); cov = np.tril(cov) + np.tril(cov, -1).T
        self.lmax = int(blmax[:max(nb)].max()); self.G, start = {}, 0
        for k, n, lo, hi in zip(('tt', 'te', 'ee'), nb, lmin_cuts, lmax_cuts):
            G = np.zeros((int(np.sum(nb)), self.lmax + 1))
            for i in range(n): G[start + i, blmin[i]:blmax[i] + 1] = w[blmin[i]:blmax[i] + 1]
            cut = start + np.arange(n)[(blmin[:n] < lo) | (blmax[:n] > hi)]
            cov[cut, :], cov[:, cut] = 0., 0.; cov[cut, cut] = 1e10
            self.G[k] = array(G); start += n
        self.data, self.icov = array(data), array(np.linalg.inv(cov))

    def loglkl(self, cl, A_planck=1.):
        """ln L of the spectra dict cl."""
        _check_lmax(cl, ['tt', 'te', 'ee'], self.lmax, 'PlanckActCut')
        return self.loglkl_model(sum(stack([self.G[k] @ cl[k][:self.lmax + 1] for k in ('tt', 'te', 'ee')]), axis=0) / A_planck**2)

def prepare_act_lite(src=None, out=None, data_path=None):
    """ACT DR6 CMB-only (ACT-lite) SACC file -> .npz readable without sacc (ACTLite): per spectrum (TT/TE/EE x tracer pair) the band-power indices,
    multipoles, data and window (all bins, uncut: ACTLite applies the ell cuts), and the full covariance; the SHA-256 of the input is stored. Returns out."""
    import hashlib, sacc
    src = Path(src or data_folder(data_path) / 'ACTDR6CMBonly' / 'v1.0' / 'dr6_data_cmbonly.fits'); out = Path(out or Path(cache_root()) / 'cmb' / 'act_dr6_cmbonly_v1.0.npz')
    out.parent.mkdir(parents=True, exist_ok=True)
    s = sacc.Sacc.load_fits(str(src)); d = {'source': src.name, 'sha256': hashlib.sha256(src.read_bytes()).hexdigest(), 'cov': np.asarray(s.covariance.covmat)}; n = 0
    for pol in ['TT', 'TE', 'EE']:
        dt = 'cl_' + {'T': '0', 'E': 'e'}[pol[0]] + {'T': '0', 'E': 'e'}[pol[1]]
        for t1, t2 in s.get_tracer_combinations(dt):
            ls, mu, ind = s.get_ell_cl(dt, t1, t2, return_ind=True); w = s.get_bandpower_windows(ind); g = f'spec{n:02d}_'; n += 1
            d.update({g + 'pol': pol.lower(), g + 'tracers': f'{t1} {t2}', g + 'ell': ls, g + 'data': mu, g + 'idx': ind, g + 'window_ell': np.asarray(w.values), g + 'window': np.asarray(w.weight).T}) # window (nbin, nell)
    d['nspec'] = n; tmp = out.with_suffix('.tmp.npz'); np.savez(tmp, **d); os.replace(tmp, out); return out

class ACTLite(Gaussian):
    """ACT DR6 CMB-only band powers (TT, TE, EE; ell cuts 600-6500), model D_ell / (A_act^2 P_act^(number of E)); culled bins as ACT-lite
    (zero data and model, variance 1e10)."""
    def __init__(self, file=None, ell_cuts={'tt': (600, 6500), 'te': (600, 6500), 'ee': (600, 6500)}, data_path=None):
        file = Path(file or Path(cache_root()) / 'cmb' / 'act_dr6_cmbonly_v1.0.npz')
        if not file.is_file(): prepare_act_lite(out=file, data_path=data_path)
        f = np.load(file, allow_pickle=False); cov = f['cov'].copy()
        specs = [{k: f[f'spec{i:02d}_{k}'] for k in ('pol', 'ell', 'data', 'idx', 'window_ell', 'window')} for i in range(int(f['nspec']))]
        n, self.lmax = max(int(s['idx'].max()) for s in specs) + 1, max(int(s['window_ell'].max()) for s in specs) + 1
        data, G = np.zeros(n), {k: np.zeros((n, self.lmax + 1)) for k in ('tt', 'te', 'ee')}
        for s in specs:
            pol, lo, hi = str(s['pol']), *ell_cuts[str(s['pol'])]; m = (s['ell'] >= lo) & (s['ell'] <= hi); cull = s['idx'][~m]
            if cull.size: cov[cull, :], cov[:, cull] = 0., 0.; cov[cull, cull] = 1e10
            data[s['idx'][m]] = s['data'][m]; G[pol][np.ix_(s['idx'][m], s['window_ell'])] = s['window'][m]
        self.data, self.icov, self.G = array(data), array(np.linalg.inv(cov)), {k: array(v) for k, v in G.items()}

    def loglkl(self, cl, A_act=1., P_act=1.):
        """ln L of the spectra dict cl."""
        _check_lmax(cl, ['tt', 'te', 'ee'], self.lmax, 'ACTLite')
        fac = {'tt': 1., 'te': 1. / P_act, 'ee': 1. / P_act**2}
        return self.loglkl_model(sum(stack([fac[k] * (self.G[k] @ cl[k][:self.lmax + 1]) for k in ('tt', 'te', 'ee')]), axis=0) / A_act**2)

class Lensing(Gaussian):
    """ACT DR6 lensing, variant actplanck_baseline with the likelihood corrections (lens_only False): ACT bins 2:-6 and the Planck PR4 bins,
    Hartlap with min(nsims), C_L^kk = pp 2pi/4 (pp = [L(L+1)]^2 C_L/2pi), corrected linearly in (kk, tt, ee, bb, te) about the fiducial:
    normalisation (dAL/dC), N1 (dN1/dC); all folded with the binning at set-up, so the model is const + sum_s G_s @ C_s, C in muK^2 without
    ell factors (L <= trim_lmax = 2998, ell buffer 2)."""
    def __init__(self, data_path=None, version='v1.2', nsims_act=792., nsims_planck=400., trim_lmax=2998):
        d = data_folder(data_path) / 'ACT_dr6_likelihood' / version; c = d / 'like_corrs'; n = trim_lmax + 2; self.n = n
        def std(ls, a):  # cobaya-act standardize: from ell = ls[0] onto 0..n-1 along the trailing (and leading square) axes
            s, a = int(ls[0]), np.asarray(a)
            if a.ndim == 1: o = np.zeros(n); o[s:] = a[:n - s]
            elif a.ndim == 2 and a.shape[0] == a.shape[1]: o = np.zeros((n, n)); o[s:, s:] = a[:n - s, :n - s]
            elif a.ndim == 2: o = np.zeros((a.shape[0], n)); o[:, s:] = a[:, :n - s]
            else: o = np.zeros((a.shape[0], n, n)); o[:, s:, s:] = a[:, :n - s, :n - s]
            return o
        fl, ftt, fee, fbb, fte = np.loadtxt(c / 'cosmo2017_10K_acc3_lensedCls.dat', unpack=True); fc = 2 * np.pi / (fl * (fl + 1))
        fd_l, fdd = np.loadtxt(c / 'cosmo2017_10K_acc3_lenspotentialCls.dat', unpack=True, usecols=[0, 5])
        fid = {'tt': std(fl, ftt * fc), 'ee': std(fl, fee * fc), 'bb': std(fl, fbb * fc), 'te': std(fl, fte * fc), 'kk': std(fd_l, fdd * 2 * np.pi / 4)}
        y, start, end = np.loadtxt(d / 'clkk_bandpowers_act.txt'), 2, -6; nact = y.size
        B = {'': std(np.arange(9999), np.loadtxt(d / 'binning_matrix_act.txt')[start:end]), '_planck': std(np.arange(9999), np.loadtxt(d / 'binning_matrix_planck.txt'))}
        data = np.append(y[start:end], np.loadtxt(d / 'clkk_bandpowers_planck.txt'))
        fcov = np.loadtxt(d / 'covmat_actplanck.txt'); keep = np.r_[start:nact + end, nact:fcov.shape[0]]; cov = fcov[np.ix_(keep, keep)]
        fA = {'': np.loadtxt(c / 'n0mv_fiducial_lmin600_lmax3000_Lmin0_Lmax4000.txt'), '_planck': np.loadtxt(c / 'PLANCK_n0mv_fiducial_lmin600_lmax3000_Lmin0_Lmax3000.txt')}
        fAL_ls = fA['_planck'][0]  # cobaya-act standardises every N1 matrix with the last loaded fAL multipoles (Planck's)
        dAL = {'': np.load(c / 'norm_correction_matrix_Lmin0_Lmax4000.npy'), '_planck': np.load(c / 'P18_norm_correction_matrix_Lmin0_Lmax3000.npy')}
        n1 = {'': 'N1der_{}_lmin600_lmax3000_full.txt', '_planck': 'N1_planck_der_{}_lmin100_lmax2048.txt'}
        G, const = {s: [] for s in ('kk', 'tt', 'ee', 'bb', 'te')}, []
        for sfx in ('', '_planck'):  # dkk = N1_kk dC_kk + sum_s [N1_s - 2 diag(fid_kk m) dAL_s] dC_s, m = 1/fAL at L >= 2 (1 below)
            Bm, fAL, dA = B[sfx], std(fA[sfx][0], fA[sfx][1]), std(np.arange(dAL[sfx].shape[1]), dAL[sfx])
            D = fid['kk'] * np.where(np.arange(n) >= 2, 1. / np.where(fAL != 0, fAL, np.inf), 1.)
            g = {'kk': Bm @ (np.eye(n) + std(fAL_ls, np.loadtxt(c / n1[sfx].format('KK'))))}
            for i, s in enumerate(('tt', 'ee', 'bb', 'te')): g[s] = Bm @ (std(fAL_ls, np.loadtxt(c / n1[sfx].format(s.upper()))) - 2 * D[:, None] * dA[i])
            for s in g: G[s].append(g[s])
            k0 = Bm @ fid['kk']
            for s in g: k0 = k0 - g[s] @ fid[s]
            const.append(k0)
        hart = (min(nsims_act, nsims_planck) - data.size - 2.) / (min(nsims_act, nsims_planck) - 1.)
        self.G, self.const, self.data, self.icov = {s: array(np.vstack(v)) for s, v in G.items()}, array(np.concatenate(const)), array(data), array(np.linalg.inv(cov) * hart)
        self.lmax = trim_lmax

    def loglkl(self, cl):
        """ln L of the spectra dict cl (lensed tt, te, ee, bb for the corrections, and pp)."""
        _check_lmax(cl, ['tt', 'te', 'ee', 'bb', 'pp'], self.lmax, 'Lensing')
        L = arange(self.n); f = where(L >= 2, 2 * pi / where(L >= 2, L * (L + 1.), 1.), 0.)
        C = {s: cl[s][:self.n] * f for s in ('tt', 'ee', 'bb', 'te')}; C['kk'] = cl['pp'][:self.n] * 2 * pi / 4
        return self.loglkl_model(self.const + sum(stack([self.G[s] @ C[s] for s in self.G]), axis=0))

### Planck PR4 CamSpec
class CamSpec:
    """Planck PR4 (NPIPE 12.6) high-ell CamSpec TT/TE/EE (Rosenberg, Gratton & Efstathiou 2022; cobaya planck_NPIPE_highl_CamSpec, Lewis's
    Python CamSpec with use_fg_residual_model 0): spectra 143x143, 217x217, 143x217 (TT), TE, EE at the ell of the data ranges (30-2000;
    217 pairs 500-2500), restricted by lmax/lmin (dicts per spectrum, inclusive). Model (D_ell^TT + amp_s (l/1500)^n_s) / (A_planck^2 c_s),
    c = 1 (TT), calTE, calEE; Gaussian with the float64 inverse of the selected float32 covariance (Jacobi-scaled, cached in the pybird cache;
    symmetrised from its lower triangle, as cobaya), or cobaya's float32 inverse cache (covinv='cobaya', default ranges only: the reproduction check)."""
    SPECTRA, TT = ('100x100', '143x143', '217x217', '143x217', 'TE', 'EE'), ('100x100', '143x143', '217x217', '143x217')
    USE, PIVOT = ('143x143', '217x217', '143x217', 'TE', 'EE'), 1500.
    def __init__(self, data_path=None, use=USE, lmin={}, lmax={}, covinv='float64'):
        import hashlib
        d = data_folder(data_path) / 'planck_NPIPE_CamSpec' / 'CamSpec_NPIPE'; spectra = np.loadtxt(d / 'like_NPIPE_12.6_unified_spectra.txt')
        rng = [l.split() for l in open(d / 'like_NPIPE_12.6_unified_data_ranges.txt', encoding='utf-8-sig') if l.strip()]
        assert tuple(r[0] for r in rng) == self.SPECTRA, rng
        idx, data, self.ells, nX = [], [], {}, 0
        for (name, lo, hi), i in zip(rng, range(len(rng))):
            lo, hi = int(lo), int(hi)
            if name in use:
                l = np.arange(builtins.max(lo, lmin.get(name, lo)), builtins.min(hi, lmax.get(name, hi)) + 1); self.ells[name] = l
                idx.append(nX + l - lo); data.append(spectra[l, i])
            nX += hi - lo + 1
        idx = np.concatenate(idx); self.n, self.lmax = idx.size, int(np.max(np.concatenate(list(self.ells.values()))))
        if covinv == 'cobaya':
            f = list(d.glob('CamSpec_NPIPE_12_6_cl_covinv_*.npy')); icov = np.load(f[0]).astype(np.float64)
            if icov.shape[0] != idx.size: raise ValueError(f'CamSpec: cobaya inverse has {icov.shape[0]} rows, the selection {idx.size}')
        else:
            f = Path(cache_root()) / 'cmb' / f'camspec_npipe_covinv_{hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest()[:16]}.npy'
            if f.is_file(): icov = np.load(f)
            else:
                cov = np.memmap(d / 'like_NPIPE_12.6_unified_cov.bin', dtype=np.float32, mode='r', shape=(nX, nX))[np.ix_(idx, idx)].astype(np.float64)
                s = 1 / np.sqrt(np.diag(cov)); icov = s[:, None] * np.linalg.inv(s[:, None] * cov * s) * s  # Jacobi-scaled inversion
                f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix('.tmp.npy'); np.save(tmp, icov); os.replace(tmp, f)
        icov = np.tril(icov) + np.tril(icov, -1).T  # the stored covariance is asymmetric at 4e-8 (float32; TE block), 2e-6 in the inverse: its lower triangle, as cobaya's dsymv
        self.data, self.icov = array(np.concatenate(data)), array(icov)

    def loglkl(self, cl, A_planck=1., calTE=1., calEE=1., amp_143=0., amp_217=0., amp_143x217=0., n_143=1., n_217=1., n_143x217=1.):
        """ln L of the spectra dict cl, with the calibrations and the foreground-residual amplitudes and tilts."""
        _check_lmax(cl, [k for k, s in (('tt', self.TT), ('te', ('TE',)), ('ee', ('EE',))) if set(s) & set(self.ells)], self.lmax, 'CamSpec')
        amp, tilt, cal = {'143x143': amp_143, '217x217': amp_217, '143x217': amp_143x217}, {'143x143': n_143, '217x217': n_217, '143x217': n_143x217}, {'TE': calTE, 'EE': calEE}
        model = []
        for s, l in self.ells.items():
            if s in self.TT: model.append((cl['tt'][l] + amp.get(s, 0.) * (array(l) / self.PIVOT)**tilt.get(s, 1.)) / A_planck**2)
            else: model.append(cl[s.lower()][l] / (A_planck**2 * cal[s]))
        delta = self.data - concatenate(model); return -0.5 * delta @ self.icov @ delta

### Combinations: PR4, PR4+ACT, P-ACT
PRESETS = {  # pieces and their options; ell cuts of the 5th_DESI draft (App. A b), Garcia-Quintero et al. 2025 for PR4+ACT (ell < 2000 TT, < 1000 TE/EE)
    'pr4': {'lowl_tt': {}, 'lowl_ee': {}, 'camspec': {}, 'lensing': {}},
    'pr4_act': {'lowl_tt': {}, 'lowl_ee': {}, 'camspec': {'lmax': {'143x143': 1999, '217x217': 1999, '143x217': 1999, 'TE': 999, 'EE': 999}},
                'act_lite': {'ell_cuts': {'tt': (2000, 6500), 'te': (1000, 6500), 'ee': (1000, 6500)}}, 'lensing': {}},
    'p_act': {'lowl_tt': {}, 'lowl_ee': {}, 'planck_act_cut': {}, 'act_lite': {}, 'lensing': {}}}
CAMSPEC_NUISANCE = ('calTE', 'calEE', 'amp_143', 'amp_217', 'amp_143x217', 'n_143', 'n_217', 'n_143x217')

class CMB:
    """Sum of CMB pieces (preset 'pr4', 'pr4_act', 'p_act', or `use` with per-piece options `options`); with ACT-lite in, A_planck = A_act
    (p_act_lite.yaml; footnote 3 of Garcia-Quintero et al. for PR4+ACT), otherwise A_planck is its own parameter; it calibrates every Planck
    piece (low-ell TT and EE, plik_lite, CamSpec: cobaya passes it to every likelihood that accepts it). ``loglkl(cl, **nuisance)`` per piece or
    summed; `nuisance` names the free parameters of the pieces used (with tau_reio, which only the spectra see)."""
    def __init__(self, preset='p_act', use=None, data_path=None, act_lite_file=None, smooth_ee=True, lowl_ee_table='sroll2', options={}):
        opts = {k: dict(v) for k, v in PRESETS[preset].items()} if use is None else {k: dict(PRESETS.get(preset, {}).get(k, {})) for k in use}
        for k, v in options.items(): opts.setdefault(k, {}).update(v)
        mk = {'lowl_tt': lambda o: LowlTT(data_path, **o), 'lowl_ee': lambda o: LowlEE(data_path, **{'smooth': smooth_ee, 'table': lowl_ee_table, **o}),
              'planck_act_cut': lambda o: PlanckActCut(data_path, **o), 'act_lite': lambda o: ACTLite(act_lite_file, data_path=data_path, **o),
              'camspec': lambda o: CamSpec(data_path, **o), 'lensing': lambda o: Lensing(data_path, **o)}
        self.preset, self.lowl_ee_table, self.pieces = preset, lowl_ee_table, {k: mk[k](o) for k, o in opts.items()}; self.lmax = builtins.max(p.lmax for p in self.pieces.values())
        self.tied = 'act_lite' in self.pieces
        self.nuisance = ['tau_reio'] + (['A_act', 'P_act'] if self.tied else ['A_planck'] if set(self.pieces) & {'lowl_tt', 'lowl_ee', 'planck_act_cut', 'camspec'} else []) + (list(CAMSPEC_NUISANCE) if 'camspec' in self.pieces else [])

    def loglkl(self, cl, per_piece=False, **nuis):
        """Summed ln L of the pieces (per_piece: a dict per piece) of the spectra dict cl; nuisances missing from nuis take their defaults (calibrations 1, CamSpec foreground amplitudes 0)."""
        A = nuis.get('A_act', 1.) if self.tied else nuis.get('A_planck', 1.); out = {}
        for k, p in self.pieces.items():
            if k in ('lowl_tt', 'lowl_ee'): out[k] = p.loglkl(cl, calib=A)
            elif k == 'planck_act_cut': out[k] = p.loglkl(cl, A_planck=A)
            elif k == 'camspec': out[k] = p.loglkl(cl, A_planck=A, **{n: nuis[n] for n in CAMSPEC_NUISANCE if n in nuis})
            elif k == 'act_lite': out[k] = p.loglkl(cl, A_act=nuis.get('A_act', 1.), P_act=nuis.get('P_act', 1.))
            else: out[k] = p.loglkl(cl)
        return out if per_piece else sum(stack(list(out.values())))

class PACT(CMB):
    """P-ACT (Louis et al. 2025): the 'p_act' preset, A_planck = A_act."""
    PIECES = tuple(PRESETS['p_act'])
    def __init__(self, use=PIECES, data_path=None, act_lite_file=None, smooth_ee=True):
        super().__init__('p_act', use=use, data_path=data_path, act_lite_file=act_lite_file, smooth_ee=smooth_ee)
