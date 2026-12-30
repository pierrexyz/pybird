"""Output binning of the power spectrum: specification (data or config) and operators in the survey-window layout (arr_p, mat_kp).

A binning dict holds the measurement keys 'binsize' (bins of that width centred on the output x) or 'edges' ((N+1,) contiguous or (2, N) lo, hi), 'boxsize'
(periodic box [Mpc/h]: the estimator averages over its discrete Fourier modes; L, or (Lx, Ly, Lz) with Lx = Ly and the line of sight along z, e.g. a cubic box
measured in fiducial coordinates (L/qperp, L/qperp, L/qpar)) and 'scheme': 'smooth' (continuous shells), 'radial' (the distinct abs(q) of the box
modes with their multiplicities, directions averaged) or 'modes' (the box modes themselves, mu = q_z / abs(q) included, which leaks P_4 into P_0, P_2); default 'modes'
with a boxsize, else 'smooth'. Config-only keys: 'method' ('quadrature': Gauss-Legendre on the internal k, the default for 'smooth'; 'window': a matrix on arr_p,
forced by 'radial' and 'modes') and 'dp' (arr_p spacing). A mode belongs to the bin lo <= abs(q) < hi (jaxpower, fmeft).
"""
import warnings

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.special import eval_legendre

from pybird.utils import gauss_legendre_interval

DATA_KEYS, CONFIG_KEYS = ('binsize', 'edges', 'boxsize', 'scheme'), ('method', 'dp')
SCHEMES, METHODS = ('smooth', 'radial', 'modes'), ('quadrature', 'window')
DP = 0.005 # default arr_p spacing, that of the internal k grid


def binning_spec(binning, x=None):
    """Normalised binning dict: 'edges' (2, N) of the bins of the output x, 'boxsize', 'scheme', 'method', 'dp'.

    With 'binsize', the bins are contiguous, ending at x[-1] + binsize/2 (x may hold effective rather than central values)."""
    b = {k: v for k, v in dict(binning or {}).items() if v is not None}
    if set(b) - set(DATA_KEYS + CONFIG_KEYS): raise ValueError(f"Unknown binning keys {sorted(set(b) - set(DATA_KEYS + CONFIG_KEYS))}; expected {DATA_KEYS + CONFIG_KEYS}.")
    if 'edges' in b:
        e = np.asarray(b['edges'], dtype=float)
        lo, hi = (e[:-1], e[1:]) if e.ndim == 1 else e
    elif 'binsize' in b:
        if x is None: raise ValueError("Binning with 'binsize' needs the output bin centres 'xdata'.")
        dk, x = float(b['binsize']), np.asarray(x, dtype=float)
        centres = (x[-1] - dk * np.arange(len(x)))[::-1] # the provided x may be effective, not central
        lo, hi = centres - dk / 2., centres + dk / 2.
    else: raise ValueError("Binning needs 'binsize' or 'edges'.")
    lo, hi = np.maximum(np.asarray(lo, dtype=float), 0.), np.asarray(hi, dtype=float)
    if lo.shape != hi.shape or lo.ndim != 1 or np.any(hi <= lo): raise ValueError('Binning edges must be (N+1,) increasing or (2, N) with lo < hi.')
    if x is not None and len(lo) != len(x): raise ValueError(f'Binning has {len(lo)} bins, but xdata has {len(x)} points.')
    if x is not None and np.any((np.asarray(x, dtype=float) < lo - 1e-9 * hi) | (np.asarray(x, dtype=float) > hi + 1e-9 * hi)): # 'binsize' places contiguous bins back from x[-1]
        raise ValueError("Binning: some xdata points lie outside their bins (xdata with gaps or uneven spacing): give the bin 'edges'.")
    box = box_size(b['boxsize']) if 'boxsize' in b else None
    scheme = b.get('scheme', 'smooth' if box is None else 'modes')
    scheme = scheme.decode() if isinstance(scheme, bytes) else str(scheme)
    if scheme not in SCHEMES: raise ValueError(f"Binning 'scheme' must be one of {SCHEMES}, not {scheme!r}.")
    if scheme != 'smooth' and box is None: raise ValueError(f"Binning scheme {scheme!r} needs the 'boxsize' of the periodic box.")
    method = b.get('method', 'quadrature' if scheme == 'smooth' else 'window')
    if method not in METHODS: raise ValueError(f"Binning 'method' must be one of {METHODS}, not {method!r}.")
    if scheme != 'smooth' and method == 'quadrature': raise ValueError(f"Binning scheme {scheme!r} is applied as a window: 'method' must be 'window'.")
    return {'edges': np.array([lo, hi]), 'boxsize': box, 'scheme': scheme, 'method': method, 'dp': float(b.get('dp', DP))}


def resolve_binning(data=None, config=None, name='binning'):
    """The binning of the data if they store one, else that of the config; the config keeps the choice of 'method' and 'dp'."""
    if data is None: return config
    config = dict(config or {})
    if any(config.get(k) is not None for k in DATA_KEYS):
        warnings.warn(f"'{name}' is given in both the data and the config: the data's {dict(data)} is used, the config's {config} is ignored (except 'method', 'dp').")
    return {**dict(data), **{k: config[k] for k in CONFIG_KEYS if config.get(k) is not None}}


def box_size(boxsize):
    """A box size L (float) or (Lx, Ly, Lz) (tuple, Lx = Ly: the line of sight is z; a cubic one is returned as L)."""
    L = np.asarray(boxsize, dtype=float).ravel()
    if L.size == 3 and L[0] == L[1] and np.all(L > 0): return float(L[0]) if L[2] == L[0] else tuple(L.tolist())
    if L.size != 1 or not L[0] > 0: raise ValueError(f"'boxsize' must be L or (Lx, Ly, Lz) with Lx = Ly (line of sight z), not {boxsize}.")
    return float(L[0])


def box_kf(boxsize):
    """Smallest fundamental frequency 2 pi / max(L) of the box (scale of the round-off tolerances)."""
    return 2. * np.pi / max(np.atleast_1d(boxsize))


def box_modes(boxsize, qmax, with_mu=True):
    """Distinct norms q (0 < q <= qmax) of the modes q = 2 pi (n_x / L_perp, n_y / L_perp, n_z / L_z) of a box L or (L_perp, L_perp, L_z), n integer, with their
    multiplicities c, and mu = q_z / q if with_mu (the classes (n_x^2 + n_y^2, n_z^2)): returns q, mu (or None), c."""
    Lp, Lz = (boxsize, boxsize) if np.ndim(boxsize) == 0 else (boxsize[0], boxsize[2]); kp, a = 2. * np.pi / Lp, Lp / Lz # a = k_f,z / k_f,perp
    mp, mz = int(qmax / kp) + 1, int(qmax / (a * kp)) + 1; i = np.arange(-mp, mp + 1)
    r2 = np.bincount((i[:, None]**2 + i[None, :]**2).ravel()) # multiplicities of n_x^2 + n_y^2
    R2, NZ = np.meshgrid(np.arange(len(r2)), np.arange(mz + 1), indexing='ij')
    N2, C = R2 + (a * NZ)**2 if a != 1. else R2 + NZ**2, r2[:, None] * np.where(NZ == 0, 1, 2) # (q / k_f,perp)^2 (integer for a cubic box); n_z and -n_z
    keep = (C > 0) & (N2 > 0) & (N2 <= (qmax / kp)**2 * (1. + 1e-12))
    N2, NZ, C = N2[keep], NZ[keep], C[keep].astype(float)
    if not with_mu:
        n2, inv = np.unique(N2, return_inverse=True)
        return kp * np.sqrt(n2), None, np.bincount(inv, weights=C)
    return kp * np.sqrt(N2), a * NZ / np.sqrt(N2), C


def gl_panels(lo, hi, breaks, n=3):
    """Gauss-Legendre nodes and weights on [lo, hi], n per panel between the breaks inside (n = 3 integrates a cubic spline times k^2 exactly)."""
    b = np.unique(np.concatenate([[lo, hi], np.asarray(breaks)[(breaks > lo) & (breaks < hi)]]))
    q, w = zip(*[gauss_legendre_interval(n, a, c) for a, c in zip(b[:-1], b[1:])])
    return np.concatenate(q), np.concatenate(w)


def quadrature_matrix(edges, knots, n=3):
    """Gauss-Legendre bin average with weight k^2: nodes q (Nq,) and matrix W (Nk, Nq), panels split at the knots of the interpolated integrand (exact for its
    cubic spline); nodes below knots[0] are dropped (the interpolation is zero there), the normalisation keeps the whole bin."""
    lo, hi = edges; knots = np.asarray(knots, dtype=float)
    parts = [gl_panels(max(a, knots[0]), b, knots, n) if b > knots[0] else (np.zeros(0), np.zeros(0)) for a, b in zip(lo, hi)]
    q = np.concatenate([p[0] for p in parts]); W = np.zeros((len(lo), len(q))); start = 0
    for i, ((qi, wi), a, b) in enumerate(zip(parts, lo, hi)): W[i, start:start + len(qi)] = wi * qi**2 / ((b**3 - a**3) / 3.); start += len(qi)
    return q, W


def pk_window(spec, ells, kmin=0., arr_p=None):
    """Binning operator (arr_p, mat_kp (Nl, Nl, Nk, Np)) of the multipoles ells, on a uniform arr_p of spacing <= spec['dp'] spanning the modes (or the bins above
    kmin), unless given: B_l(k_i) = sum_{l', p} mat_kp[l, l', i, p] P_l'(arr_p[p]), exact for P_l' the cubic (not-a-knot) spline through arr_p."""
    (lo, hi), ells, scheme = spec['edges'], np.asarray(ells), spec['scheme']
    if scheme == 'smooth': a, b = max(lo.min(), kmin), hi.max()
    else:
        kf = box_kf(spec['boxsize'])
        q, mu, c = box_modes(spec['boxsize'], hi.max(), with_mu=scheme == 'modes')
        bins = np.searchsorted(hi - 1e-8 * kf, q, side='right') # lo <= q < hi (edges shifted by 1e-8 k_f against round-off)
        inside = (bins < len(lo)) & (q >= lo[np.minimum(bins, len(lo) - 1)] - 1e-8 * kf)
        q, c, bins, mu = q[inside], c[inside], bins[inside], mu[inside] if mu is not None else None
        if np.any(np.bincount(bins, minlength=len(lo)) == 0): raise ValueError(f"Binning: bins {np.flatnonzero(np.bincount(bins, minlength=len(lo)) == 0)} hold no mode of the box.")
        a, b = q.min(), q.max()
    if arr_p is None: arr_p = np.linspace(a, b, max(int(np.ceil((b - a) / spec['dp'] - 1e-9)), 3) + 1)
    S = lambda x: make_interp_spline(arr_p, np.eye(len(arr_p)), k=3)(x) # (Nx, Np): the spline through arr_p evaluated at x
    mat_kp = np.zeros((len(ells), len(ells), len(lo), len(arr_p)))
    if scheme == 'smooth':
        x, W = quadrature_matrix(spec['edges'], arr_p)
        for i in range(len(ells)): mat_kp[i, i] = W @ S(x)
        return arr_p, mat_kp
    uq, iq = np.unique(q, return_inverse=True); N = np.bincount(bins, weights=c, minlength=len(lo))
    L = np.ones((len(ells), len(q))) if mu is None else np.array([eval_legendre(l, mu) for l in ells])
    for i, l in enumerate(ells):
        for j in range(len(ells)):
            if mu is None and i != j: continue
            T = np.zeros((len(lo), len(uq))); np.add.at(T, (bins, iq), c * (2 * l + 1) * L[i] * L[j] if mu is not None else c)
            mat_kp[i, j] = (T / N[:, None]) @ S(uq)
    return arr_p, mat_kp


def mode_keff(spec):
    """Mode-averaged abs(q) of each bin of a box (or the k^2-weighted mean of the continuous shell)."""
    (lo, hi), box = spec['edges'], spec['boxsize']
    if box is None: return 0.75 * (hi**4 - lo**4) / (hi**3 - lo**3)
    q, _, c = box_modes(box, hi.max(), with_mu=False); kf = box_kf(box)
    return np.array([np.sum((c * q)[m]) / np.sum(c[m]) for m in ((q >= a - 1e-8 * kf) & (q < b - 1e-8 * kf) for a, b in zip(lo, hi))])


def data_binning(group):
    """The binning stored with the data (bPk, bCf, bBk group): its 'binning' dict, or the legacy 'binsize'."""
    if group.get('binning') is not None: return dict(group['binning'])
    return {'binsize': float(group['binsize'])} if group.get('binsize') is not None else None


def config_binning(config, prefix=''):
    """The binning of a config: its '<prefix>binning' dict and the shorthand '<prefix>binsize' (None if neither)."""
    b = {k: v for k, v in {'binsize': config.get(prefix + 'binsize'), **dict(config.get(prefix + 'binning') or {})}.items() if v is not None}
    return b or None


### Bispectrum (Legendre triangle bins): 'smooth' (continuous shells) or 'radial' (legs 1, 2 on the distinct |q| of the box modes; 'modes' falls back to it)

BK_KEYS = ('binsize', 'edges', 'boxsize', 'scheme')


def bk_binning_spec(binning, k123):
    """Normalised Bk binning of the triangle bins k123 (3, Nt) (centres): per-leg edges 'lo', 'hi' (3, Nt) from 'binsize' (inferred from k123 if absent) or the shell
    'edges' (Nshell+1,), 'boxsize', 'scheme' ('smooth' without boxsize, else 'radial')."""
    b = {k: v for k, v in dict(binning or {}).items() if v is not None}
    if set(b) - set(BK_KEYS): raise ValueError(f"Unknown Bk binning keys {sorted(set(b) - set(BK_KEYS))}; expected {BK_KEYS}.")
    k123 = np.asarray(k123, dtype=float)
    if 'edges' in b:
        e = np.asarray(b['edges'], dtype=float); i = np.searchsorted(e, k123, side='right') - 1
        if e.ndim != 1 or np.any(np.diff(e) <= 0) or np.any(i < 0) or np.any(i >= len(e) - 1): raise ValueError('Bk binning edges must be increasing shell edges (Nshell+1,) around every side of k123.')
        lo, hi = e[i], e[i + 1]
    else:
        dk = float(b['binsize']) if 'binsize' in b else k123[0][-1] - k123[0][-2]
        if not dk > 0: raise ValueError("Specify the Bk 'binsize': it cannot be inferred from k123.")
        lo, hi = np.maximum(k123 - dk / 2., 0.), k123 + dk / 2.
    box = float(b['boxsize']) if 'boxsize' in b else None
    scheme = b.get('scheme', 'smooth' if box is None else 'radial'); scheme = scheme.decode() if isinstance(scheme, bytes) else str(scheme)
    if scheme not in SCHEMES: raise ValueError(f"Bk binning 'scheme' must be one of {SCHEMES}, not {scheme!r}.")
    if scheme != 'smooth' and box is None: raise ValueError(f"Bk binning scheme {scheme!r} needs the 'boxsize' of the periodic box.")
    return {'lo': lo, 'hi': hi, 'boxsize': box, 'scheme': 'smooth' if scheme == 'smooth' else 'radial'}


def discrete_gauss(x, c, n):
    """n-point Gauss rule of the discrete measure sum_i c_i delta(q - x_i) (Golub-Welsch on the Jacobi matrix from Lanczos with full reorthogonalisation; fftwin):
    exact for polynomials of degree <= 2n - 1; the points themselves when there are at most 4n of them."""
    if x.size <= 4 * n: return x, c
    a, b = x.min(), x.max(); t = (2. * x - a - b) / (b - a)
    V, v, alpha, beta = np.zeros((x.size, n)), np.sqrt(c / c.sum()), np.zeros(n), np.zeros(n - 1)
    for j in range(n):
        V[:, j] = v; u = t * v; alpha[j] = v @ u
        for _ in range(2): u = u - V[:, :j + 1] @ (V[:, :j + 1].T @ u)
        if j < n - 1:
            beta[j] = np.linalg.norm(u)
            if beta[j] < 1e-12: alpha, beta = alpha[:j + 1], beta[:j]; break # the rule with j + 1 nodes is exact
            v = u / beta[j]
    ev, vec = np.linalg.eigh(np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1))
    return 0.5 * (b - a) * ev + 0.5 * (b + a), c.sum() * vec[0]**2


def mode_panel(modes, lo, hi, n):
    """Gauss rule of the box modes (q, c) with lo <= q < hi (or None for the continuous measure q^2 dq)."""
    if modes is None: q, w = gauss_legendre_interval(n, lo, hi); return q, w * q**2
    q, c, eps = modes; m = (q >= lo - eps) & (q < hi - eps)
    return discrete_gauss(q[m], c[m], n) if m.any() else (np.zeros(0), np.zeros(0))


def resample_window(arr_p, mat_kp, dp=DP):
    """A window (arr_p, mat_kp (..., Np)) on a uniform arr_p of spacing <= dp with the same ends, by the spline adjoint: mat_kp S, S the cubic spline through the new
    arr_p evaluated at the old one (exact for models that are such splines). Unchanged if arr_p is not denser than dp."""
    arr_p, mat_kp = np.asarray(arr_p, dtype=float), np.asarray(mat_kp)
    if not dp or len(arr_p) < 4 or (arr_p[-1] - arr_p[0]) / (len(arr_p) - 1) >= dp * (1. - 1e-9): return arr_p, mat_kp
    p = np.linspace(arr_p[0], arr_p[-1], int(np.ceil((arr_p[-1] - arr_p[0]) / dp - 1e-9)) + 1)
    return p, mat_kp @ make_interp_spline(p, np.eye(len(p)), k=3)(arr_p)


### Bispectrum box-mode window: the exact estimator over the discrete Fourier triangles of a periodic box (no survey geometry, only the binning)

def _bk_mode_fields(boxsize, nmesh, shells, nsub, eps):
    """Shell fields on the octant n_i = 0..N/2 (M = N/2 + 1), by DCT-I (the DFT of the even extension): F[s] (nsub[s], 4, M^3) = sum_{q in sub-shell} w(q) e^{-i q.x},
    w in (1, abs(q), L2(mu), L2(mu)^2), shell s = [lo, hi) split into nsub[s] equal sub-shells; and the octant multiplicities (1 on the planes 0, N/2, else 2 per axis)."""
    from scipy.fft import dctn
    Lp, Lz = (boxsize, boxsize) if np.ndim(boxsize) == 0 else (boxsize[0], boxsize[2]); kp, kz = 2. * np.pi / Lp, 2. * np.pi / Lz
    M = nmesh // 2 + 1; n = np.arange(M); nx, ny, nz = np.meshgrid(n, n, n, indexing='ij')
    q = np.sqrt(kp**2 * (nx**2 + ny**2) + kz**2 * nz**2); mu = np.where(q > 0, kz * nz / np.where(q > 0, q, 1.), 0.)
    W = (np.ones_like(q), q, 1.5 * mu**2 - 0.5, (1.5 * mu**2 - 0.5)**2); F = []
    for (lo, hi), ns in zip(shells, nsub):
        m = (q > 0) & (q >= lo - eps) & (q < hi - eps); a = np.clip(np.floor((q - lo + eps) / (hi - lo) * ns).astype(int), 0, ns - 1)
        Fs = np.zeros((ns, 4, M**3))
        for j in range(ns):
            mj = m & (a == j)
            if mj.any():
                for w in range(4): Fs[j, w] = dctn(np.where(mj, W[w], 0.), type=1).ravel()
        F.append(Fs)
    w1 = np.where((n == 0) | (n == M - 1), 1., 2.)
    return F, (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).ravel()


def _bk_mode_moments(F1, F2, F3, mult, nmesh, chunk=1 << 19):
    """Triangle sums over the cells (a, b, c) of sub-shells of three shells: n, S_i = sum abs(q_i), m_i = sum L2(mu_i), m_3j = sum L2(mu_3) L2(mu_j), each (n1, n2, n3)."""
    n1, n2, n3, N3 = F1.shape[0], F2.shape[0], F3.shape[0], F1.shape[-1]
    plan = {(0, 0): [0, 1, 2, 3], (1, 0): [0], (0, 1): [0], (2, 0): [0, 2], (0, 2): [0, 2]} # (w1, w2): [w3]
    R = {k: np.zeros((n1 * n2, n3 * len(v))) for k, v in plan.items()}
    for c0 in range(0, N3, chunk):
        c = slice(c0, min(c0 + chunk, N3))
        for (w1, w2), w3 in plan.items():
            H = (F1[:, w1, c][:, None, :] * (F2[:, w2, c] * mult[c])[None, :, :]).reshape(n1 * n2, -1)
            with np.errstate(all='ignore'): R[(w1, w2)] += H @ F3[:, w3, c].transpose(1, 0, 2).reshape(n3 * len(w3), -1).T # macOS Accelerate: spurious FP flags
    if not all(np.isfinite(r).all() for r in R.values()): raise FloatingPointError('non-finite triangle sums')
    g = lambda k, j: R[k].reshape(n1, n2, len(plan[k]), n3)[:, :, plan[k].index(j), :] / nmesh**3
    return dict(n=g((0, 0), 0), S3=g((0, 0), 1), m3=g((0, 0), 2), m33=g((0, 0), 3), S1=g((1, 0), 0), S2=g((0, 1), 0),
                m1=g((2, 0), 0), m31=g((2, 0), 2), m2=g((0, 2), 0), m32=g((0, 2), 2))


def _bk_gram(p):
    """G_ij = L2(eta_ij) (N, 3, 3) of labelled triangles p (3, N), eta_ij the cosine between legs i and j (q1 + q2 + q3 = 0)."""
    p1, p2, p3 = p; c = lambda a, b, o: np.clip((o**2 - a**2 - b**2) / (2 * a * b), -1, 1); L2 = lambda x: 1.5 * x**2 - 0.5
    e12, e23, e31 = L2(c(p1, p2, p3)), L2(c(p2, p3, p1)), L2(c(p3, p1, p2)); one = np.ones_like(p1)
    return np.moveaxis(np.array([[one, e12, e31], [e12, one, e23], [e31, e23, one]]), -1, 0)


def bk_mode_window(k_edges, boxsize, dsub=0.001, lam=1e-3, nmesh=None, verbose=False):
    """Exact binning of a periodic-box bispectrum (B_0, B_2) over its discrete Fourier triangles, as a Legendre Bk window.

    The box estimator (Scoccimarro basis, line of sight z, Legendre on leg 3) is B_l(bin) = (2l+1)/N_T sum_{q1+q2+q3=0, q_i in shell i} L_l(mu_3) B(q1, q2, q3).
    The model enters as pybird's (B0, Q1, Q2, Q3), B = B0 + sum_j a_j L2(mu_j) with Q = G a, a = (G + lam)^-1 Q (lam regularises the collinear triangles).
    Each shell is split into sub-shells of width ~dsub; per cell of sub-shells the shape is frozen at its mean triangle p (a slightly open one is put on the
    flattened face) and the orientations are summed exactly by FFT triangle sums (octant DCTs: the shells are even in each axis):
        B0(bin) <- [n B0(p) + m.a(p)] / N_T,      B2(bin) <- [n Q3(p) + 5 m_3 B0(p) + 5 (m_3. - n G_3./5).a(p)] / N_T.

    k_edges: (Nt, 3, 2) per-leg shell edges [lo, hi) of the triangle bins (a mode belongs to lo <= abs(q) < hi, as in jaxpower), leg 3 the quadrupole leg;
    boxsize: L or (L, L, Lz) (line of sight z); nmesh: even FFT size, by default the smallest one that does not alias the triangle sums.
    Returns dict(arr_p (3, Np) labelled cell triangles, mat_kp (2, 4, Nt, Np), ntriangles (Nt,) (jaxpower's nmodes), k_eff (3, Nt) triangle-weighted mean sides)."""
    import time
    k_edges = np.asarray(k_edges, dtype=float); box = box_size(boxsize); kf = box_kf(box); eps = 1e-8 * kf
    if k_edges.ndim != 3 or k_edges.shape[1:] != (3, 2) or np.any(k_edges[..., 1] <= k_edges[..., 0]): raise ValueError('k_edges must be (Nt, 3, 2) increasing [lo, hi).')
    shells, idx = np.unique(k_edges.reshape(-1, 2), axis=0, return_inverse=True); idx = idx.reshape(-1, 3)
    nsub = np.maximum(1, np.rint((shells[:, 1] - shells[:, 0]) / dsub).astype(int))
    qmax = shells[:, 1].max(); nmin = 3. * qmax / kf # |q1 + q2 + q3| < 3 qmax must stay below the mesh period N kf
    nmesh = int(nmesh) if nmesh is not None else 2 * int(np.floor(nmin / 2.)) + 2
    if nmesh % 2 or nmesh <= nmin: raise ValueError(f'nmesh must be even and > {nmin:.1f} (3 k_max / k_f), not {nmesh}: the triangle sums would alias.')
    t0 = time.time(); F, mult = _bk_mode_fields(box, nmesh, shells, nsub, eps)
    if verbose: print(f'bk_mode_window: {len(shells)} shells, nmesh {nmesh}, fields {time.time() - t0:.0f} s', flush=True)
    rows, cells, nt, keff = [], [], np.zeros(len(idx)), np.zeros((3, len(idx)))
    for ib, (i1, i2, i3) in enumerate(idx):
        M = _bk_mode_moments(F[i1], F[i2], F[i3], mult, nmesh)
        sel = M['n'] > 0.5; n = M['n'][sel]; NT = n.sum(); nt[ib] = NT
        if not NT > 0: raise ValueError(f'triangle bin {ib} {k_edges[ib].tolist()} holds no grid triangle.')
        S = np.array([M[f'S{i}'][sel] for i in (1, 2, 3)]); p = S / n; keff[:, ib] = S.sum(1) / NT
        s = np.sort(p, axis=0); bad = s[2] > s[0] + s[1]
        if bad.any(): j = np.argmax(p[:, bad], axis=0); p[j, np.where(bad)[0]] = (s[0] + s[1])[bad]
        G = _bk_gram(p); A = np.linalg.inv(G + lam * np.eye(3)) # a = A Q
        m, m3j = np.array([M[f'm{i}'][sel] for i in (1, 2, 3)]).T, np.array([M[f'm3{j}'][sel] for j in (1, 2, 3)]).T
        Wb = np.zeros((2, 4, len(n)))
        Wb[0, 0] = n; Wb[0, 1:] = np.einsum('cj,cji->ic', m, A)
        Wb[1, 0] = 5 * M['m3'][sel]; Wb[1, 3] = n; Wb[1, 1:] += np.einsum('cj,cji->ic', 5 * m3j - n[:, None] * G[:, 2, :], A)
        rows.append(Wb / NT); cells.append(p)
        if verbose and ib % 50 == 0: print(f'  bin {ib}/{len(idx)}: {len(n)} cells, {NT:.6e} triangles; {time.time() - t0:.0f} s', flush=True)
    offs = np.cumsum([0] + [c.shape[1] for c in cells]); mat = np.zeros((2, 4, len(idx), offs[-1]))
    for ib, Wb in enumerate(rows): mat[:, :, ib, offs[ib]:offs[ib + 1]] = Wb
    return dict(arr_p=np.concatenate(cells, axis=1), mat_kp=mat, ntriangles=nt, k_eff=keff)
