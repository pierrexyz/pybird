"""Bonici et al. emulators read from their published archives: jaxcapse ``camb_mnuw0wacdm`` (CMB D_ell), jaxace ``ACE_mnuw0wacdm_ln10As_basis``
(background, growth, sigma8) and jaxmapse ``mnuw0wacdm_class`` (linear P_cb, P_mm). Tanh MLPs with min-max normalisation; the pre/postprocessing
named in each ``nn_setup.json`` is transcribed here (the archives' Python files are never executed, unknown names are refused).
"""
from pybird.module import *
import numpy as np
import hashlib, json, os, tarfile, tempfile, time
from pathlib import Path
from urllib.request import urlopen
from pybird.cmb import cache_root

ARCHIVES = {  # SHA-256 of the archives as registered by the packages (jaxcapse EMULATOR_CONFIGS, jaxace/jaxmapse Artifacts.toml)
    'capse': dict(url='https://zenodo.org/records/22921165/files/camb_mnuw0wacdm_500000_width96_runtime_v1.tar.xz?download=1',
                  sha256='8f4ae21a0214bdf83ee5557b6d8369ed3db729b91f933e4550d6e2c6eb0b5af8'),
    'ace': dict(url='https://zenodo.org/api/records/20564773/files/trained_ace_mnuw0wacdm_ln10As_basis_300303.tar.xz/content',
                sha256='aded6b5807b428c1930f1897d77ed2273e9bbade36c9384067d6dae15681e905'),
    'mapse': dict(url='https://zenodo.org/records/20646263/files/trained_mapse_mnuw0wacdm_sym_ratio_pca_1em6_250000.tar.xz?download=1',
                  sha256='1624999b2ae943a8820927cac1eafede033f6b77b3c166ce88a6cf109361c594')}
C_KMS = 299792.458

def fetch(name, cache_dir=None, retries=3):
    """Download an archive (SHA-256 checked, atomic), extract its .npy/.json members; return the folder: cache_dir/<name>, cache_dir defaulting to
    $PYBIRD_EMULATOR_DIR, else <pybird cache>/emulators. A folder whose recorded SHA-256 matches is reused without download."""
    e, root = ARCHIVES[name], Path(cache_dir or os.environ.get('PYBIRD_EMULATOR_DIR') or Path(cache_root()) / 'emulators')
    out = root / name
    if (out / '.sha256').is_file() and (out / '.sha256').read_text() == e['sha256']: return out
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tar = Path(tmp) / 'archive.tar.xz'
        for attempt in range(retries):
            try:
                with urlopen(e['url'], timeout=120) as r, open(tar, 'wb') as f:
                    while b := r.read(1 << 20): f.write(b)
                with open(tar, 'rb') as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
                if digest == e['sha256']: break
                print(f'bonici.fetch: SHA-256 mismatch for {name} ({digest})')
            except OSError as err: print(f'bonici.fetch: {name}, attempt {attempt + 1}: {err}')
            time.sleep(2 ** attempt)
        else: raise RuntimeError(f'could not download a verified copy of {name} from {e["url"]}')
        stage = Path(tmp) / name
        with tarfile.open(tar, 'r:xz') as t:
            for m in t.getmembers():
                parts = [p for p in Path(m.name).parts if p != '.']
                if parts and parts[0].startswith('trained_'): parts = parts[1:]
                if not m.isfile() or not parts or Path(m.name).suffix not in ('.npy', '.json'): continue
                dest = stage.joinpath(*parts); dest.parent.mkdir(parents=True, exist_ok=True)
                if (src := t.extractfile(m)) is not None: dest.write_bytes(src.read())
        (stage / '.sha256').write_text(e['sha256'])
        if out.exists():
            import shutil; shutil.rmtree(out)
        os.replace(stage, out)
    return out

def natural_spline_operator(t):
    """(n, n) float64 operator from values on the knots t to the second derivatives of their natural cubic spline."""
    t = np.asarray(t, dtype=float); n, h = len(t), np.diff(t)
    A, B = np.zeros((n - 2, n - 2)), np.zeros((n - 2, n))
    for i in range(1, n - 1):
        A[i - 1, i - 1] = 2 * (h[i - 1] + h[i])
        if i > 1: A[i - 1, i - 2] = h[i - 1]
        if i < n - 2: A[i - 1, i] = h[i]
        B[i - 1, i - 1:i + 2] = 6 / h[i - 1], -6 / h[i - 1] - 6 / h[i], 6 / h[i]
    return np.vstack([np.zeros(n), np.linalg.solve(A, B), np.zeros(n)])

def spline_weights(t, tq):
    """Interval indices and the 4 weights (u_i, u_i+1, M_i, M_i+1) of the cubic spline on knots t at the queries tq (backend arrays, tq may be traced)."""
    t = asarray(t); i = clip(searchsorted(t, tq, side='right') - 1, 0, len(t) - 2)
    h = t[i + 1] - t[i]; dt, dn = tq - t[i], t[i + 1] - tq
    return i, (dn / h, dt / h, dn**3 / (6 * h) - h * dn / 6, dt**3 / (6 * h) - h * dt / 6)

def spline_eval(u, M, i, w):
    """Cubic spline from its knot values u and second derivatives M (along the last axis) at the queries of spline_weights."""
    return w[0] * u[..., i] + w[1] * u[..., i + 1] + w[2] * M[..., i] + w[3] * M[..., i + 1]

class MLP:
    """Dense tanh network of an emulator folder; __call__ maps physical inputs (..., n_in) to denormalised outputs (..., n_out)."""
    def __init__(self, folder):
        folder = Path(folder); self.setup = s = json.loads((folder / 'nn_setup.json').read_text())
        w = np.load(folder / 'weights.npy', allow_pickle=False).astype(float); n = s['n_hidden_layers']
        hidden = [s['layers'][f'layer_{i}'] for i in range(1, n + 1)]
        if any(l['activation_function'] != 'tanh' for l in hidden): raise ValueError(f'{folder}: only tanh layers are supported')
        sizes, self.layers, i = [s['n_input_features']] + [l['n_neurons'] for l in hidden] + [s['n_output_features']], [], 0
        for nin, nout in zip(sizes[:-1], sizes[1:]):  # row-major (n_in, n_out) kernel, then bias (jaxace _get_weight_bias)
            self.layers.append((array(w[i:i + nin * nout].reshape(nin, nout)), array(w[i + nin * nout:i + nin * nout + nout]))); i += nin * nout + nout
        if i != len(w): raise ValueError(f'{folder}: {len(w)} weights for {i} parameters')
        inmm, outmm = (np.load(folder / f, allow_pickle=False).astype(float) for f in ('inminmax.npy', 'outminmax.npy'))
        self.in_lo, self.in_d, self.out_lo, self.out_d = array(inmm[:, 0]), array(inmm[:, 1] - inmm[:, 0]), array(outmm[:, 0]), array(outmm[:, 1] - outmm[:, 0])
        self.in_min, self.in_max = inmm[:, 0], inmm[:, 1]

    def __call__(self, x):
        h = (x - self.in_lo) / self.in_d
        for W, b in self.layers[:-1]: h = tanh(h @ W + b)
        return (h @ self.layers[-1][0] + self.layers[-1][1]) * self.out_d + self.out_lo

### CMB: jaxcapse
CAPSE_PARAMS = ('ln10As', 'ns', 'tau', 'H0', 'omega_b', 'omega_c', 'Mnu', 'w0', 'wa')
CAPSE_POST = {'as_tau_log': (True, True), 'as_tau_linear': (False, True), 'as_log': (True, False)}  # (exp of the output, times exp(-2 tau))
CAPSE_EDGE = Path(__file__).parent / 'data' / 'capse_edge.npz' # Capse below M0 = 0.01 eV: CAMB + CosmoRec (Capse's training settings) change C(m) - C(M0) at a P-ACT LCDM point ('centre'), per ell sum_k c_k (m^k - M0^k), k = 1..4

class Capse:
    """CMB D_ell = l(l+1) C_ell / 2 pi in muK^2 (PP: [l(l+1)]^2 C_ell^phiphi / 2 pi) at integer ell = 2..9500 (CAMB 2.0.4 + CosmoRec);
    x = (ln10As, ns, tau, H0, omega_b, omega_c, Mnu, w0, wa), with w0 + wa < -0.5. The network predicts values on Chebyshev-Lobatto ell nodes,
    splined in ell (natural cubic, jaxace CubicSplinePlan). edge=True: below Mnu = 0.01 eV, Capse at 0.01 plus the CAMB change (CAPSE_EDGE): the network
    overshoots the P-ACT chi2 by 3.5 at Mnu = 0 (2.4 at 0.001, 0.7 at 0.005, < 0.2 from 0.01), while CAMB is continuous down to massless neutrinos."""
    def __init__(self, folder=None, spectra=('TT', 'TE', 'EE', 'BB', 'PP'), ell_max=None, edge=True):
        folder = Path(folder or fetch('capse')); self.spectra, self.net, self.plan = spectra, {}, {}
        for s in spectra:
            self.net[s] = net = MLP(folder / s); post = net.setup.get('postprocessing_name')
            if post not in CAPSE_POST: raise ValueError(f'{s}: unknown postprocessing {post!r}')
            l = np.load(folder / s / 'l.npy', allow_pickle=False).astype(float)
            if np.all(np.diff(l) < 0): raise ValueError(f'{s}: descending ell grid not supported')
            lmin, lmax = int(round(l[0])), int(round(l[-1])) if ell_max is None else min(int(round(l[-1])), ell_max)
            self.ell = np.arange(lmin, lmax + 1); i, w = spline_weights(array(l), array(self.ell.astype(float)))
            self.plan[s] = (post, array(natural_spline_operator(l)), i, w)
        self.edge = None
        if edge:
            d = np.load(CAPSE_EDGE, allow_pickle=False); i0 = int(self.ell[0]) - int(d['ell'][0])
            self.edge = (float(d['m0']), {s: array(d[s][:, i0:i0 + len(self.ell)]) for s in spectra})

    def __call__(self, x):
        """dict spectrum -> D_ell (muK^2) at self.ell, for one point x (9,)."""
        out, x = {}, asarray(x)
        if self.edge is not None: # Python integer powers: finite Hessians at Mnu = 0
            m0, coef = self.edge; m = x[6]; x = concatenate([x[:6], atleast_1d(maximum(m, m0)), x[7:]])
            basis = where(m < m0, stack([m**k - m0**k for k in range(1, len(coef[self.spectra[0]]) + 1)]), 0.)
        for s in self.spectra:
            post, S, i, w = self.plan[s]; lg, tau = CAPSE_POST[post]
            u = self.net[s](x); u = exp(u) if lg else u
            u = u * (exp(x[0]) * 1e-10 * (exp(-2 * x[2]) if tau else 1.))
            out[s] = spline_eval(u, S @ u, i, w) + (basis @ coef[s] if self.edge is not None else 0.)
        return out

### Background, growth, sigma8: jaxace
ACE_OUTPUTS = ('sigma8', 'sigma8_z', 'rdrag', 'H', 'r', 'D', 'f')

class Ace:
    """CLASS background at redshifts z: sigma8, sigma8(z) (total matter), r_drag [Mpc], H(z) [km/s/Mpc], r(z) comoving [Mpc], D(z) (Mapse's
    normalisation), f(z); x = (ln10As, ns, H0, omega_b, omega_c, Mnu, w0, wa)."""
    def __init__(self, folder=None):
        self.net = MLP(folder or fetch('ace'))
        if self.net.setup.get('postprocessing_name') != 'identity': raise ValueError('ACE: unknown postprocessing')

    def __call__(self, x, z):
        z = atleast_1d(asarray(z, dtype=float)); X = concatenate([z[:, None], broadcast_to(x, (len(z), len(x)))], axis=1)
        out = self.net(X); return {k: out[:, j] for j, k in enumerate(ACE_OUTPUTS)}

### Linear power spectrum: jaxmapse
class Mapse:
    """Linear P_cb ('Pk_lin_cb') or P_mm ('Pk_lin_mm') of CLASS in Mpc^3 on 300 log nodes k = 5e-6..100 Mpc^-1, for x = (ln10As, ns, H0, omega_b,
    omega_c, Mnu, w0, wa), redshifts z and the growth D(z) of Ace (the one used in training)."""
    def __init__(self, folder=None, component='Pk_lin_cb'):
        folder = Path(folder or fetch('mapse')) / component; self.net = MLP(folder)
        names = (self.net.setup.get('preprocessing_name'), self.net.setup.get('postprocessing_name'))
        if names != ('linear_pk_mnuw0wacdm', 'linear_pk_mnuw0wacdm_sym_ratio'): raise ValueError(f'Mapse {component}: unknown processing {names}')
        self.k = np.load(folder / 'k.npy', allow_pickle=False).astype(float)
        self.pca_mean, self.pca_T = (array(np.load(folder / f, allow_pickle=False).astype(float)) for f in ('pca_mean.npy', 'pca_projection.npy'))
        self.pca_T, self.log10_k, self.kb = self.pca_T.T, array(np.log10(self.k)), array(self.k)

    def ratio(self, x):
        """Closed-form broadband (DIFF^2) of the 'sym_ratio' preset (jaxmapse Pk_lin_cb/postprocessing.py, transcribed)."""
        lk, wn = self.log10_k, x[5] / 93.14; dw, wm = x[4] + wn - x[3], x[3] + x[4] + wn
        D = exp(0.4971733969600907 + (-24.849067935704547 - log((((((0.731102574104348 ** lk) + dw) / 0.17522861267519874) ** lk)
                + ((63.65597287231169 ** (lk + 0.0472474783701488)) * ((0.9899093975978591 ** (lk / (cos(lk / ((1.1964213875807956 ** -2.3661897652294015)
                / cos(lk / -1.8173117588773222))) / 0.20037856443385513))) / (dw ** 0.7767030041348179)))) + (0.14823981687164764 * wm))))
        return D**2

    def __call__(self, x, z, D):
        """P (Nz, 300) in Mpc^3 at self.k."""
        z = atleast_1d(asarray(z, dtype=float)); X = concatenate([z[:, None], broadcast_to(x[2:8], (len(z), 6))], axis=1)
        out = self.pca_mean + self.net(X) @ self.pca_T
        c0, k = 2.99792458e8, self.kb
        Pprim = exp(x[0]) * (1e-10 * c0**4) * k * (k / 0.05)**(x[1] - 1) # = A_s (k/0.05)^(n_s-1) / k^3 (k^2 c0^2)^2, grouped so that float32 does not overflow ((k c0)^4 ~ 1e42 at k = 100)
        return out * self.ratio(x) * atleast_1d(D)[:, None]**2 * Pprim

### PyBird cosmology engine
PYBIRD_NAMES = ['ln10^{10}A_s', 'n_s', 'h', 'omega_b', 'omega_cdm', 'm_ncdm', 'w0_fld', 'wa_fld'] # the inputs x of ACE and Mapse (h for H0)

def training_box(names=None, folder=None):
    """{PyBird name: [low, high]}: intersection of the ACE and Mapse training boxes (both H0 and h; mnu_eff in [-m_max, m_max]), the flat priors to sample with
    (the networks extrapolate silently outside; the condition w0 + wa < 0 is not included); names selects entries."""
    f = lambda n: Path(folder) / n if folder else None
    a, m = Ace(f('ace')).net, Mapse(f('mapse')).net
    lo, hi = np.array(a.in_min[1:], dtype=float), np.array(a.in_max[1:], dtype=float)
    lo[2:], hi[2:] = np.maximum(lo[2:], np.asarray(m.in_min[1:], dtype=float)), np.minimum(hi[2:], np.asarray(m.in_max[1:], dtype=float))
    box = {k: [float(l), float(h)] for k, l, h in zip(PYBIRD_NAMES[:2] + ['H0'] + PYBIRD_NAMES[3:], lo, hi)}; box['h'] = [v / 100. for v in box['H0']]; box['mnu_eff'] = [-box['m_ncdm'][1], box['m_ncdm'][1]]
    return {k: v for k, v in box.items() if names is None or k in names}

class Bonici:
    """PyBird cosmology engine ``boltzmann: bonici``: ACE background and growth, Mapse linear P_cb (CLASS, N_ur 2.0328 + one massive neutrino), and
    Capse CMB spectra (CAMB + CosmoRec) with cmb=True. Parameters in CLASS names: ln10^{10}A_s (or A_s), n_s, h (or H0), omega_b, omega_cdm,
    m_ncdm (default 0.06 eV), w0_fld (-1), wa_fld (0), tau_reio (CMB only); fixed CLASS settings (N_ur, N_ncdm, ...) are not read.
    Signed effective neutrino mass: mnu_eff (eV, in place of m_ncdm) may be negative, through the mirror O(-m) = 2 O(0) - O(abs(m)) of every output (P_cb, f, D,
    H, D_A, BAO distances, CMB spectra) at fixed (omega_b, omega_cdm, H0, A_s, n_s, tau). DESI's definition (Elbers et al. 2024, arXiv:2407.10965) flips the
    sign of the neutrino energy, which gives rho_nu(-m) = 2 rho_nu(0) - rho_nu(abs(m)) exactly; the mirror of the observables departs from it at second order
    in m: <= 1 % of the effect of the mass on theta_*, distances and f, 3 % on the small-scale growth at m = -0.1 eV (9 % at -0.3)."""
    def __init__(self, cmb=False, folder=None):
        f = lambda n: Path(folder) / n if folder else None
        self.ace, self.mapse, self.capse = Ace(f('ace')), Mapse(f('mapse')), Capse(f('capse')) if cmb else None
        self.lnk = array(np.log(self.mapse.k)); self.S_lnk = array(natural_spline_operator(np.log(self.mapse.k)))  # P(k) splined as ln P(ln k)

    def set(self, cosmo):
        """Store the parameters (CLASS names); refuses more than one massive species, curvature, and mnu_eff together with m_ncdm."""
        if cosmo.get('N_ncdm', 1) not in (0, 1) or cosmo.get('Omega_k', 0.) != 0.: raise ValueError('bonici: one massive neutrino and flat geometry only')
        if 'mnu_eff' in cosmo and ('m_ncdm' in cosmo or cosmo.get('N_ncdm', 1) == 0): raise ValueError('bonici: mnu_eff replaces m_ncdm (one massive species)')
        self.c = dict(cosmo)

    def _signed(self, run, c):
        """run(c); with mnu_eff in c, the mirror 2 run(m = 0) - run(m = abs(mnu_eff)) for mnu_eff < 0 (both evaluated: mnu_eff may be traced)"""
        if 'mnu_eff' not in c: return run(c)
        m, c = c['mnu_eff'], {k: v for k, v in c.items() if k != 'mnu_eff'}; a, b = run({**c, 'm_ncdm': abs(m)}), run({**c, 'm_ncdm': 0.})
        mirror = lambda u, v: where(m < 0, 2 * v - u, u)
        return {k: mirror(a[k], b[k]) for k in a} if isinstance(a, dict) else tuple(mirror(u, v) for u, v in zip(a, b))

    def x8(self, c=None):
        """(ln10As, ns, H0, omega_b, omega_c, Mnu, w0, wa), the ACE/Mapse inputs, from the current (or given) parameters."""
        c = self.c if c is None else c; mnu = 0. if c.get('N_ncdm', 1) == 0 else c['m_ncdm'] if 'm_ncdm' in c else abs(c['mnu_eff']) if 'mnu_eff' in c else 0.06
        return array([c['ln10^{10}A_s'] if 'ln10^{10}A_s' in c else log(1e10 * c['A_s']), c['n_s'], c['H0'] if 'H0' in c else 100. * c['h'],
                      c['omega_b'], c['omega_cdm'], mnu, c.get('w0_fld', -1.), c.get('wa_fld', 0.)], dtype=float)

    def in_box(self):
        """Whether the current parameters lie in the ACE training box with w0 + wa < 0 (the networks extrapolate silently outside); Mapse's box is not checked: see training_box."""
        x = np.asarray(self.x8()); return bool(np.all((x >= self.ace.net.in_min[1:]) & (x <= self.ace.net.in_max[1:])) and x[6] + x[7] < 0.)

    def pybird(self, z, kk):
        """Inputs of a PyBird sky at redshift z: P_cb (Mpc/h)^3 at kk (h/Mpc), f, D (D(0) = 1), H = H(z)/H0, DA = D_A H0 / c, h, Omega0_m, f_nu."""
        return self._signed(lambda c: self._pybird(c, z, kk), self.c)

    def _pybird(self, c, z, kk):
        x = self.x8(c); h = x[2] / 100.; a = self.ace(x, array([0., z]))
        lnP = log(self.mapse(x, z, a['D'][1:])[0]); i, w = spline_weights(self.lnk, log(kk * h))
        on, om = x[5] / 93.14, x[3] + x[4] + x[5] / 93.14
        return {'kk': kk, 'pk_lin': exp(spline_eval(lnP, self.S_lnk @ lnP, i, w)) * h**3, 'f': a['f'][1], 'D': a['D'][1] / a['D'][0],
                'H': a['H'][1] / x[2], 'DA': a['r'][1] / (1. + z) * x[2] / C_KMS, 'h': h, 'Omega0_m': om / h**2, 'f_nu': on / om}

    def bao(self, z):
        """(D_H = c / H(z), D_M = r(z), r_drag), in Mpc."""
        return self._signed(lambda c: self._bao(c, z), self.c)

    def _bao(self, c, z):
        a = self.ace(self.x8(c), array([z])); return C_KMS / a['H'][0], a['r'][0], a['rdrag'][0]

    def cmb(self, cosmo=None):
        """dict TT, TE, EE, BB, PP -> D_ell (muK^2) at self.capse.ell, for the current (or given) parameters, tau_reio included."""
        return self._signed(self._cmb, self.c if cosmo is None else cosmo)

    def _cmb(self, c):
        x = self.x8(c)
        return self.capse(concatenate([x[:2], array([c['tau_reio']], dtype=float), x[2:]]))
