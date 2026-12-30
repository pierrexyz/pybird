from pybird.module import *


def tabulate_pdf_damping(dv, pdf, aH_fid, qmax, nq=1024):
    """Single-field damping D_PDF(q) of a line-of-sight velocity-error PDF: returns (q, D), nq points on [0, qmax] h/Mpc, D(0) = 1.

    dv in km/s, aH_fid = 100 E_fid(z) / (1 + z) in km/s per Mpc/h (so q dv / aH_fid is dimensionless).
    Cosine transform (symmetric, zero-centred errors), with trapezoidal weights on the possibly non-uniform dv grid, normalised to unit sum.
    """
    dv, pdf = np.asarray(dv, dtype=float), np.asarray(pdf, dtype=float)
    order = np.argsort(dv); dv, pdf = dv[order], pdf[order]
    widths = np.diff(dv); weights = pdf * np.r_[widths[0], widths[:-1] + widths[1:], widths[-1]] / 2.; weights /= weights.sum()
    q = np.linspace(0., qmax, nq)
    D = np.concatenate([np.cos(np.outer(qi / aH_fid, dv)) @ weights for qi in np.array_split(q, max(1, nq // 128))]) # batched: dv has many points
    D[0] = 1.
    return q, D


class RedshiftSmearing(object):
    """Redshift-error damping D(q) = D_PDF(q) exp(-q^2 vsmear^2 / 2) of one field, with q = k mu the (observed) line-of-sight wavenumber
    (functions of vsmear2 = vsmear^2, analytic in it: e.g. a Taylor expansion in vsmear2 is regular at vsmear = 0)

    A power spectrum is multiplied by D(k mu)^2, a bispectrum by D(k1 nu1) D(k2 nu2) D(k3 nu3), before multipole projection.
    """
    def __init__(self, pdf, aH_fid, qmax, nq=1024):
        """Tabulate D_PDF from ``pdf`` = {'dv' (km/s), 'pdf'} up to ``qmax`` (see `tabulate_pdf_damping`)."""
        self.q, self.D_pdf = (array(x) for x in tabulate_pdf_damping(pdf['dv'], pdf['pdf'], aH_fid, qmax, nq=nq))
        self.qmax = qmax

    def D(self, q, vsmear2):
        """Damping D(q) at line-of-sight wavenumbers ``q`` (h/Mpc); D_PDF is interpolated linearly in abs(q), held constant beyond qmax."""
        return interp(abs(q), self.q, self.D_pdf) * exp(-0.5 * q**2 * vsmear2)


def l2_orientations(k123, n_mu=6, n_phi=9, rcond=None):
    """Orientations of the triangles k123 (3, Ntri) for 4x4 operators on their L <= 2 components (B0, Q1, Q2, Q3): B(n) = c0 + sum_i ci L2(k_i.n) is reconstructed from the
    components (G^-1), multiplied by a function of the leg cosines nu_i = k_i.n and re-measured. nu1 in [0, 1], azimuth in [-pi/2, pi/2] (a quarter of the sphere, by symmetry),
    as the tree-level AP integral: (k (3, Ntri, 1, 1), nu (3, Ntri, n_mu, n_phi), weight, basis (4, Ntri, n_mu, n_phi), Ginv (Ntri, 4, 4)), NumPy.
    ``rcond`` of the pseudo-inverse of G: default 1e-10, 1e-4 under JAX in float32 (flattened triangles make G singular)."""
    from pybird.utils import gauss_legendre_interval
    mu, wmu = gauss_legendre_interval(n_mu, 0., 1.); phi, wphi = gauss_legendre_interval(n_phi, -0.5*np.pi, 0.5*np.pi)
    W = np.outer(wmu, wphi) / np.pi # orientation average over the quarter domain
    k1, k2, k3 = (np.asarray(k)[:, None, None] for k in k123)
    cos12 = np.clip(-(k1**2 + k2**2 - k3**2) / (2. * k1 * k2), -1., 1.)
    nu1 = np.broadcast_to(mu[None, :, None], (k1.shape[0], mu.size, phi.size))
    nu2 = nu1 * cos12 + np.sqrt(1. - nu1**2) * np.sqrt(1. - cos12**2) * np.sin(phi)[None, None, :]
    nu3 = np.clip(-(k1 * nu1 + k2 * nu2) / k3, -1., 1.)
    L2 = lambda nu: 0.5 * (3. * nu**2 - 1.)
    basis = np.stack([np.ones_like(nu2), L2(nu1), L2(nu2), L2(nu3)]) # B(n) on the L <= 2 subspace
    weight = np.stack([np.ones_like(nu2), 5. * L2(nu1), 5. * L2(nu2), 5. * L2(nu3)]) * W # B0 = <B>, Qi = 5 <L2(nu_i) B>
    G = np.einsum('atmp,btmp->tab', weight, basis)
    # flat triangles (k1 + k2 = k3): collinear legs, L2(nu1) = L2(nu2) = L2(nu3), G of rank 2 with round-off singular values (1e-64 to 5e-15 against 3, 1); the default cutoff
    # (~3e-15) can keep and invert one, amplifying round-off by ~1e15 (backend-dependent operators); 1e-10 drops them, and keeps nearly flat ones (smallest ~1e-8 at (k1 + k2 - k3)/k3 ~ 1e-2).
    # float32 runs: 1e-4, as the float32 rounding of the components along those directions would be amplified by up to 1e8 (in float64, 1e-4 instead of 1e-10 moves the PT and
    # Stage IV models by <= 1.5e-4 sigma)
    if rcond is None: from pybird.config import get_jax_enabled, get_jax_x64; rcond = 1e-4 if get_jax_enabled() and not get_jax_x64() else 1e-10
    return np.stack([k1, k2, k3]), np.stack([nu1, nu2, nu3]), weight, basis, np.linalg.pinv(G, rcond=rcond)


class BispectrumSmearing(object):
    """Redshift smearing of bispectrum templates kept as their L <= 2 components (B0, Q1, Q2, Q3), on fixed triangle grids

    Per triangle: the 4x4 operator (l2_orientations) of D(k1 nu1) D(k2 nu2) D(k3 nu3); input L >= 4 is neglected, as in the linear AP.
    Acts on the templates ``co.bk_diagrams_linear``; the orientations are precomputed per grid in ``grids``, keyed by their number of triangles.
    """
    def __init__(self, smearing, grids, co, n_mu=6, n_phi=9): # acts on co.bk_diagrams_linear; QSO1 Pk + Bk chi2 within ~0.02 of a 16x24 sum for vsmear2 <~ 50
        from pybird.bk_common import AP_MULTIPOLES
        self.smearing, self.co = smearing, co
        self.canonical = [co.bk_multipole.index(m) for m in AP_MULTIPOLES] # B0, Q1, Q2, Q3 within the internal components
        self.internal = [AP_MULTIPOLES.index(m) for m in co.bk_multipole]
        self.grids = {}
        for k123 in grids:
            if np.asarray(k123).shape[-1] in self.grids: raise ValueError('Bispectrum smearing: two triangle grids have the same length.')
            k, nu, weight, basis, Ginv = l2_orientations(co.float64_grid(k123) if hasattr(co, 'float64_grid') else k123, n_mu, n_phi) # float64 grid (see bk_ResumAniso)
            self.grids[np.asarray(k123).shape[-1]] = dict(q=array(k * nu), weight=array(weight), basis=array(basis), Ginv=array(Ginv))

    def operator(self, n, vsmear2):
        """(Ntri, 4, 4) operator on (B0, Q1, Q2, Q3) for the grid of n triangles"""
        g = self.grids[n]
        D = self.smearing.D(g['q'], vsmear2)
        S = einsum('atmp,tmp,btmp->tab', g['weight'], D[0] * D[1] * D[2], g['basis'])
        return einsum('tab,tbc->tac', S, g['Ginv'])

    def apply(self, bird):
        """Smear the templates ``co.bk_diagrams_linear`` of ``bird`` in place, at ``bird.vsmear2``."""
        M = {}
        for name in self.co.bk_diagrams_linear:
            values = getattr(bird, name); n = values.shape[-1]
            if n not in M: M[n] = self.operator(n, bird.vsmear2)
            setattr(bird, name, einsum('tab,b...t->a...t', M[n], values[array(self.canonical)])[array(self.internal)])
