from pybird.module import *
from pybird.redshift_smearing import l2_orientations
from pybird.bk_bird import add_rows
from functools import reduce

total = lambda xs: reduce(lambda x, y: x + y, xs) # the star-imported sum is the array one

SUBSETS = ((), (0,), (1,), (2,), (0, 1), (1, 2), (2, 0)) # external legs carrying their BAO wiggles

class bk_ResumAniso(object):
    """Anisotropic IR damping of the bispectrum templates multiplying the external linear power spectra P_a (loops and their subtractions, counterterms, NNLO, k-dependent
    stochastic terms), kept as their L <= 2 components (B0, Q1, Q2, Q3)

    With P_a = P_nw,a + P_w,a, the templates are multilinear in the legs (at most products of two distinct legs): T = sum_S T_S, T_S carrying the wiggles of the legs S. The T_S
    follow by inclusion-exclusion from runs with the wiggles on S only, and are damped by prod_{a in S} exp(-k_a^2 Sigma_tot^2(mu_a)) through the per-triangle 4x4 operator of
    l2_orientations (input L >= 4 neglected, as in the linear AP and the redshift smearing); mu_a: true-frame cosines (before AP).
    """
    def __init__(self, grids, co, n_mu=3, n_phi=5): # quadrature below the L <= 2 truncation floor; the integrand is L2 x damping x L2
        from pybird.bk_common import AP_MULTIPOLES
        self.co = co
        self.canonical = array([co.bk_multipole.index(m) for m in AP_MULTIPOLES]) # B0, Q1, Q2, Q3 within the internal components
        self.internal = array([AP_MULTIPOLES.index(m) for m in co.bk_multipole])
        self.grids = {}
        for k123 in grids:
            k, nu, weight, basis, Ginv = l2_orientations(co.float64_grid(k123), n_mu, n_phi) # float64 grid: exactly flat triangles keep a rank-2 Gram matrix in float32 runs
            self.grids[np.asarray(k123).shape[-1]] = dict(k2=array(k**2), nu=array(nu), weight=array(weight), basis=array(basis), Ginv=array(Ginv))

    def damping(self, n, bird, lo=False):
        """{S: (4, 4, Ntri)} damping operators M_S of the leg subsets S (single legs and pairs) on the grid of n triangles: prod_{a in S} exp(-k_a^2 Sigma_tot^2(mu_a)) on (B0, Q1, Q2, Q3);
        lo: the one-loop tree factor (1 + k_a^2 Sigma_tot^2) exp(-k_a^2 Sigma_tot^2) per leg (tree-order templates next to resummed loops, e.g. the k^0 stochastic legs with Bstloop)"""
        g = self.grids[n]; K = g['k2'] * bird.Sigmat2(g['nu']); D = exp(-K) * (1. + K if lo else 1.) # (3, Ntri, n_mu, n_phi)
        op = lambda d: einsum('tab,tbc->act', einsum('atmp,tmp,btmp->tab', g['weight'], d, g['basis']), g['Ginv'])
        return {S: op(D[S[0]] if len(S) == 1 else D[S[0]] * D[S[1]]) for S in SUBSETS[1:]}

    def operators(self, n, bird, lo=False):
        """{S: (4, 4, Ntri)} operators acting on the runs T_S of the leg subsets S on the grid of n triangles: the damping operators M_S with the inclusion-exclusion folded in,
        N_ab = M_ab, N_a = M_a - sum_b M_ab, N_() = 1 - sum_a M_a + sum_ab M_ab, so that the damped template is sum_S N_S T_S"""
        M = self.damping(n, bird, lo)
        N = {S: M[S] - total(M[P] for P in SUBSETS[4:] if S[0] in P) for S in SUBSETS[1:4]}
        N = {(): eye(4)[:, :, None] - total(M[S] for S in SUBSETS[1:4]) + total(M[S] for S in SUBSETS[4:]), **N, **{S: M[S] for S in SUBSETS[4:]}}
        return N if is_jax else {S: np.ascontiguousarray(x) for S, x in N.items()} # numpy's einsum returns a strided (t, a, c) view: the damping is then ~2.5x slower

    def apply(self, bird, run, names, k123, lo=None):
        """run(bird) sets the templates names from the legs bird.P1, P2, P3 on the triangles k123; they are replaced by their anisotropically damped sum;
        lo: mask over the template rows (axis 1) that take the one-loop tree factor (damping(lo=True)) instead of the exponential"""
        P0, (Pnw, Pw) = (bird.P1, bird.P2, bird.P3) if hasattr(bird, 'P1') else None, bird.legs(k123)
        R = {}
        for S in SUBSETS: bird.set_legs(*(Pnw[a] + Pw[a] if a in S else Pnw[a] for a in range(3))); run(bird); R[S] = {name: getattr(bird, name) for name in names}
        N = self.operators(k123.shape[-1], bird)
        if lo is None:
            for name in names: setattr(bird, name, total(einsum('abt,b...t->a...t', N[S], R[S][name][self.canonical]) for S in SUBSETS)[self.internal]) # contiguous (a, b, t) operators: (t, a, b) is ~4x slower
        else:
            Nlo, m = self.operators(k123.shape[-1], bird, lo=True), array(lo)[:, None]
            for name in names: setattr(bird, name, total(einsum('abt,b...t->a...t', N[S], R[S][name][self.canonical] * (1. - m)) + einsum('abt,b...t->a...t', Nlo[S], R[S][name][self.canonical] * m) for S in SUBSETS)[self.internal])
        if P0 is not None: bird.set_legs(*P0)

    def apply_legs(self, bird, M_legs, k123, lo=None):
        """Damped template linear in the legs, sum_a M_legs[:, a] P_a (M_legs (Nl, 3, Nrow, Nt), e.g. Bstoch2), in the closed form of apply: the no-wiggle legs undamped,
        Pw_a damped by M_a (sum_S N_S = 1, sum_{S ni a} N_S = M_a), or for the rows of the mask lo by the one-loop tree factor. The 7 runs of apply separate the wiggles by
        differences of nearly equal runs, which cost ~3 digits in float32"""
        (Pnw, Pw), M = bird.legs(k123), self.damping(k123.shape[-1], bird)
        out = einsum('lp...t,pt->l...t', M_legs, array(Pnw))
        if lo is None:
            for a in range(3): out = out + einsum('abt,b...t->a...t', M[(a,)], (M_legs[:, a] * Pw[a])[self.canonical])[self.internal]
            return out
        Mlo, m = self.damping(k123.shape[-1], bird, lo=True), array(lo)[:, None]
        for a in range(3):
            X = (M_legs[:, a] * Pw[a])[self.canonical]
            out = out + (einsum('abt,b...t->a...t', M[(a,)], X * (1. - m)) + einsum('abt,b...t->a...t', Mlo[(a,)], X * m))[self.internal]
        return out

    def apply_merged(self, bird, combine, C, k123):
        """Damped Bloop from the leg classes C of bk_NonLinear.loops_merged (combine: bk_NonLinear.combine_merged), the closed form of apply: with P_a = Pnw_a + Pw_a,
        sum_S N_S T_S leaves the no-wiggle part undamped and damps Pw_a (C1_a + sum_b Pnw_b C2_ab) by M_a and Pw_a Pw_b C2_ab by M_ab (sum_S N_S = 1, sum_{S ni a} N_S = M_a, N_ab = M_ab)"""
        (Pnw, Pw), M, (C0, C1, C2) = bird.legs(k123), self.damping(k123.shape[-1], bird), C
        if not is_jax: M = {S: np.ascontiguousarray(x) for S, x in M.items()}
        damp = lambda S, X: einsum('abt,b...t->a...t', M[S], X[self.canonical])[self.internal]
        pairs = SUBSETS[4:]; out = combine(C, Pnw)
        for a in range(3):
            X = total(Pw[a] * Pnw[S[1] if S[0] == a else S[0]] * C2[j] for j, S in enumerate(pairs) if a in S)
            out = out + damp((a,), add_rows(X, self.co.bk_merge['legs'][1], Pw[a] * C1[a]))
        for j, (a, b) in enumerate(pairs): out = out + damp((a, b), Pw[a] * Pw[b] * C2[j])
        return out
