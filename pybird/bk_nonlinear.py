from pybird.module import *
from pybird.common import co
from pybird.io_pb import get_dict_from_hdf5
from pybird.utils import gauss_legendre_interval
from pybird.bk_uv import IR, UV222, UV321_I, UV_pairs, IR_legs, UV321_I_legs, UV_pairs_legs
from pybird.bk_bird import merge_rows, add_rows
from functools import reduce
from pybird.bk_functions import get_leg_coefficients, getMctr1_p123, getMctr2_p123, getMnnlo1_p123, getMnnlo2_p123, getBctr1_l2mu3, getBctr2_l2mu3, getBnnlo1_l2mu3, getBnnlo2_l2mu3, getBctr1_l2mu2, getBctr2_l2mu2, getBnnlo1_l2mu2, getBnnlo2_l2mu2, getBctr1_l2mu1, getBctr2_l2mu1, getBnnlo1_l2mu1, getBnnlo2_l2mu1 
from itertools import combinations_with_replacement

# ==================================================================
def kbins(Nmax, kmin, kmax):
    """Nmax log-spaced k from kmin to kmax"""
    dx = log(kmax / kmin) / (Nmax - 1.)
    ktab = kmin * exp(arange(Nmax) * dx)
    return ktab

def get_linearfit(data, basis, invcov):
    """Weighted least-squares coefficients (Nbasis,) of the basis (Nbasis, Ndata) fitting data (Ndata,): by QR for a diagonal invcov (Ndata,), else by the normal equations"""
    # weighted least square
    # basis here has shape Nbasis x Ndata, so it's f_\alpha(t_i) in my notes, alpha basis index and i data index
    # Data here is the data vector and has shape Ndata. invcov has shape Ndata x Ndata, and can be diagonal
    # Build the D_{\alpha \beta} matrix
    if invcov.ndim == 1: # QR of the weighted, column-scaled design: the normal equations square its condition number (~3e4), beyond float32
        w = sqrt(invcov); A = (basis * w).T; sc = sqrt(sum(A**2, axis=0)); q, r = linalg.qr(A / sc)
        return linalg.solve(r, q.T @ (w * data)) / sc
    else:
        Dmat = einsum('ai,ij,bj->ab', basis, invcov, basis)
        rhs = einsum('ai,ij,j->a', basis, invcov, data)
    return linalg.solve(Dmat, rhs)

def basis1(i, k):
    """The 4 massive-propagator functions (f1, f2, f3, f4) of order i (powers of Lorentzians in k^2) of the basis fitting the linear power spectrum (basis_fun1)"""
    kIR=0.05
    kuv1 = 0.069;
    kuv2 = 0.0082;
    kuv3 = 0.0013;
    kuv4 = 0.0000135;
    kpeak1 = -0.034;
    kpeak2 = -0.001;
    kpeak3 = -0.000076;
    kpeak4 = -0.0000156;
    f1 = (1 + (k**2 - kpeak1)**2 / kuv1**2)**(-i)
    f2 = (k/kIR)**2 * (1 + (k**2 - kpeak2)**2 / kuv2**2)**(-(i+1))
    f3 = (1 + (k**2 - kpeak3)**2 / kuv3**2)**(-(i+2))
    f4 = (1 + (k**2 - kpeak4)**2 / kuv4**2)**(-(i+1))
    return (f1, f2, f3, f4)

def basis_fun1(k, imax=3):
    """Massive-propagator basis (4 (imax + 1), Nk) fitting the linear power spectrum: (f1, f2, f3, f4)(i=0), then (i=1), up to imax, the constant f1(i=0)
    replaced by 1/(1 + k^2/kuv0sq)"""
    kuv0sq = 0.0001
    temp=array([basis1(i, k) for i in range(0, imax+1)])
    funcs = concatenate(temp)
    if not is_jax:
        funcs[0] = (1 + k**2 / kuv0sq)**(-1)
    elif is_jax:
        funcs = funcs.at[0].set((1 + k**2 / kuv0sq)**(-1))
    return funcs

def basis_fun1_prime(k):
    """k derivative of basis_fun1 (imax = 3): (16, Nk)"""
    kuv5 = 0.01;
    kuv1 = 0.069;
    kuv2 = 0.0082;
    kuv3 = 0.0013;
    kuv4 = 0.0000135;
    kpeak1 = -0.034;
    kpeak2 = -0.001;
    kpeak3 = -0.000076;
    kpeak4 = -0.0000156;
    return array([
            (-2*k*kuv5**2)/(k**2 + kuv5**2)**2, 
            (800*k*kuv2**2*(-k**4 + kpeak2**2 + kuv2**2))/(k**4 - 2*k**2*kpeak2 + kpeak2**2 + kuv2**2)**2, 
            (-8*k*(k**2 - kpeak3)*kuv3**4)/(k**4 - 2*k**2*kpeak3 + kpeak3**2 + kuv3**2)**3, 
            (-4*k*(k**2 - kpeak4)*kuv4**2)/(k**4 - 2*k**2*kpeak4 + kpeak4**2 + kuv4**2)**2, 
            (-4*k*(k**2 - kpeak1)*kuv1**2)/(k**4 - 2*k**2*kpeak1 + kpeak1**2 + kuv1**2)**2, 
            (800*k*kuv2**4*(-3*k**4 + 2*k**2*kpeak2 + kpeak2**2 + kuv2**2))/(k**4 - 2*k**2*kpeak2 + kpeak2**2 + kuv2**2)**3, 
            (-12*k*(k**2 - kpeak3)*kuv3**6)/(k**4 - 2*k**2*kpeak3 + kpeak3**2 + kuv3**2)**4, 
            (-8*k*(k**2 - kpeak4)*kuv4**4)/(k**4 - 2*k**2*kpeak4 + kpeak4**2 + kuv4**2)**3, 
            (-8*k*(k**2 - kpeak1)*kuv1**4)/(k**4 - 2*k**2*kpeak1 + kpeak1**2 + kuv1**2)**3, 
            (800*k*kuv2**6*(-5*k**4 + 4*k**2*kpeak2 + kpeak2**2 + kuv2**2))/(k**4 - 2*k**2*kpeak2 + kpeak2**2 + kuv2**2)**4, 
            (-16*k*(k**2 - kpeak3)*kuv3**8)/(k**4 - 2*k**2*kpeak3 + kpeak3**2 + kuv3**2)**5, 
            (-12*k*(k**2 - kpeak4)*kuv4**6)/(k**4 - 2*k**2*kpeak4 + kpeak4**2 + kuv4**2)**4, 
            (-12*k*(k**2 - kpeak1)*kuv1**6)/(k**4 - 2*k**2*kpeak1 + kpeak1**2 + kuv1**2)**4, 
            (800*k*kuv2**8*(-7*k**4 + 6*k**2*kpeak2 + kpeak2**2 + kuv2**2))/(k**4 - 2*k**2*kpeak2 + kpeak2**2 + kuv2**2)**5, 
            (-20*k*(k**2 - kpeak3)*kuv3**10)/(k**4 - 2*k**2*kpeak3 + kpeak3**2 + kuv3**2)**6, 
            (-16*k*(k**2 - kpeak4)*kuv4**8)/(k**4 - 2*k**2*kpeak4 + kpeak4**2 + kuv4**2)**5
        ])

def basis_fun1_prime_prime(k):
    """Second k derivative of basis_fun1 (imax = 3): (16, Nk)"""
    kuv5 = 0.01;
    kuv1 = 0.069;
    kuv2 = 0.0082;
    kuv3 = 0.0013;
    kuv4 = 0.0000135;
    kpeak1 = -0.034;
    kpeak2 = -0.001;
    kpeak3 = -0.000076;
    kpeak4 = -0.0000156;
    return array([
            (-2*kuv5**2*(-3*k**2 + kuv5**2))/(k**2 + kuv5**2)**3, 
            (800*kuv2**2*(3*k**8 + 2*k**6*kpeak2 - 12*k**4*(kpeak2**2 + kuv2**2) + 6*k**2*kpeak2*(kpeak2**2 + kuv2**2) + (kpeak2**2 + kuv2**2)**2))/(k**4 - 2*k**2*kpeak2 + kpeak2**2 + kuv2**2)**3, 
            (8*kuv3**4*(9*k**6 - 17*k**4*kpeak3 + k**2*(7*kpeak3**2 - 3*kuv3**2) + kpeak3*(kpeak3**2 + kuv3**2)))/(k**4 - 2*k**2*kpeak3 + kpeak3**2 + kuv3**2)**4, 
            (4*kuv4**2*(5*k**6 - 9*k**4*kpeak4 + 3*k**2*(kpeak4**2 - kuv4**2) + kpeak4*(kpeak4**2 + kuv4**2)))/(k**4 - 2*k**2*kpeak4 + kpeak4**2 + kuv4**2)**3, 
            (4*kuv1**2*(5*k**6 - 9*k**4*kpeak1 + 3*k**2*(kpeak1**2 - kuv1**2) + kpeak1*(kpeak1**2 + kuv1**2)))/(k**4 - 2*k**2*kpeak1 + kpeak1**2 + kuv1**2)**3, 
            (800*kuv2**4*(21*k**8 - 24*k**6*kpeak2 + 16*k**2*kpeak2*(kpeak2**2 + kuv2**2) + (kpeak2**2 + kuv2**2)**2 - 2*k**4*(7*kpeak2**2 + 13*kuv2**2)))/(k**4 - 2*k**2*kpeak2 + kpeak2**2 + kuv2**2)**4, 
            (12*kuv3**6*(13*k**6 - 25*k**4*kpeak3 + k**2*(11*kpeak3**2 - 3*kuv3**2) + kpeak3*(kpeak3**2 + kuv3**2)))/(k**4 - 2*k**2*kpeak3 + kpeak3**2 + kuv3**2)**5, 
            (8*kuv4**4*(9*k**6 - 17*k**4*kpeak4 + k**2*(7*kpeak4**2 - 3*kuv4**2) + kpeak4*(kpeak4**2 + kuv4**2)))/(k**4 - 2*k**2*kpeak4 + kpeak4**2 + kuv4**2)**4, 
            (8*kuv1**4*(9*k**6 - 17*k**4*kpeak1 + k**2*(7*kpeak1**2 - 3*kuv1**2) + kpeak1*(kpeak1**2 + kuv1**2)))/(k**4 - 2*k**2*kpeak1 + kpeak1**2 + kuv1**2)**4, 
            (800*kuv2**6*(55*k**8 - 82*k**6*kpeak2 - 40*k**4*kuv2**2 + 26*k**2*kpeak2*(kpeak2**2 + kuv2**2) + (kpeak2**2 + kuv2**2)**2))/(k**4 - 2*k**2*kpeak2 + kpeak2**2 + kuv2**2)**5, 
            (16*kuv3**8*(17*k**6 - 33*k**4*kpeak3 + 3*k**2*(5*kpeak3**2 - kuv3**2) + kpeak3*(kpeak3**2 + kuv3**2)))/(k**4 - 2*k**2*kpeak3 + kpeak3**2 + kuv3**2)**6, 
            (12*kuv4**6*(13*k**6 - 25*k**4*kpeak4 + k**2*(11*kpeak4**2 - 3*kuv4**2) + kpeak4*(kpeak4**2 + kuv4**2)))/(k**4 - 2*k**2*kpeak4 + kpeak4**2 + kuv4**2)**5, 
            (12*kuv1**6*(13*k**6 - 25*k**4*kpeak1 + k**2*(11*kpeak1**2 - 3*kuv1**2) + kpeak1*(kpeak1**2 + kuv1**2)))/(k**4 - 2*k**2*kpeak1 + kpeak1**2 + kuv1**2)**5, 
            (800*kuv2**8*(105*k**8 - 172*k**6*kpeak2 + 6*k**4*(5*kpeak2**2 - 9*kuv2**2) + 36*k**2*kpeak2*(kpeak2**2 + kuv2**2) + (kpeak2**2 + kuv2**2)**2))/(k**4 - 2*k**2*kpeak2 + kpeak2**2 + kuv2**2)**6, 
            (20*kuv3**10*(21*k**6 - 41*k**4*kpeak3 + k**2*(19*kpeak3**2 - 3*kuv3**2) + kpeak3*(kpeak3**2 + kuv3**2)))/(k**4 - 2*k**2*kpeak3 + kpeak3**2 + kuv3**2)**7, 
            (16*kuv4**8*(17*k**6 - 33*k**4*kpeak4 + 3*k**2*(5*kpeak4**2 - kuv4**2) + kpeak4*(kpeak4**2 + kuv4**2)))/(k**4 - 2*k**2*kpeak4 + kpeak4**2 + kuv4**2)**6
        ])


# ===================================================
total = lambda xs: reduce(lambda x, y: x + y, xs) # the star-imported sum is the array one
PAIRS_AB = ((0, 1), (1, 2), (2, 0)) # leg pairs of P12, P23, P31
SOFT_LEGS = {'B321_I': (0,), 'B321_II': (0, 2), 'B411': (0, 2)} # legs of _LoopMatMultiplier.get_legs with the soft (smallest) leg k1: P1; P12, P31

def tadpole_nodes(npan=18, nn=8, lo=-5., hi=4.):
    """ composite Gauss-Legendre in ln q, npan panels from 10^lo to 10^hi, nn nodes each: (q, weights of dlnq), the last node at the top of the range for the tail """
    e = np.linspace(lo, hi, npan + 1) * np.log(10.); lq, w = (np.concatenate(x) for x in zip(*[gauss_legendre_interval(nn, a, b) for a, b in zip(e[:-1], e[1:])]))
    return array(np.append(np.exp(lq), 10.**hi)), array(np.append(w, 0.))
TADPOLE_NODES = tadpole_nodes()

class bk_NonLinear(object):
    """One-loop bispectrum: loops B222, B321_I, B321_II, B411 from the loop matrices contracted with the massive-propagator fit of the linear spectrum (factored: smooth
    per-leg contractions splined to the tree-level grid, times the exact external legs), IR and UV subtractions, counterterms Bctr1, Bctr2 and NNLO; merged path: Bloop."""
    def __init__(self, matrix_path=['./'], renorm_cutoff=-1., uvsub_tadpole=True, co=co):

        self.co = co
        self.renorm_cutoff = renorm_cutoff
        if renorm_cutoff >= 0:
            qmin = max(renorm_cutoff, 1.e-4)
            self.qUV = geomspace(qmin, max(100., 100. * qmin), 1024)
        self.loopmatmultiplier = []
        for i, lm in enumerate(self.co.bk_multipole):
            l, mu_i = lm['l'], lm['mu_i']
            self.loopmatmultiplier.append(_LoopMatMultiplier(l=l, mu_i=mu_i, matrix_path=matrix_path[i]))

        for i, lmm in enumerate(self.loopmatmultiplier): # the matrices tabulate the loops at their own triangles: they must be the nodes of the loop grid
            keff = getattr(lmm, 'keff', None)
            if keff is not None and (keff.shape != self.co._k123_low.T.shape or np.abs(np.asarray(keff) - np.asarray(self.co._k123_low).T).max() > 1e-5):
                raise ValueError(f"Bispectrum loop matrix {matrix_path[i]} tabulates other triangles than the internal loop grid {self.co.bk_loop_grid}: give the matrix files a matching 'pb_loop_grid' attribute or regenerate them.")
        self.k123 = self.co.k123_loop
        # factored loops: the per-leg matrix contractions are smooth (no external P), so they are interpolated from the loop-matrix grid to _k123, where the exact P_a, P_a P_b multiply them. The legs of
        # the soft leg k1 (P1; P12, P31) carry the dipole mu k2/k1, which cancels between them only once multiplied by the P: on the kink-free grids (y ~ mu12), (k1/k2) L is splined (Us), then divided by k1/k2
        self.U = self.co.get_interpolation_matrix(self.co._k123, grid='low')
        self.Us = (self.co._k123_low[0] / self.co._k123_low[1])[:, None] * self.U / (self.co._k123[0] / self.co._k123[1])[None, :]

        # Loop basis decomposition settings
        self.ktab1 = kbins(300, 1.0e-3, 0.7)
        self.fullbasis1 = basis_fun1(self.ktab1)
        
        self.k123_ctr = self.co._k123 # counterterms and NNLO are closed-form in (k, P): evaluated on the tree-level grid, where their BAO wiggles are resolved
        merged = getattr(self.co, 'bk_merge', None); names = ['Mctr1', 'Mctr2'] + (['Mnnlo1', 'Mnnlo2'] if 'Bnnlo1' in getattr(self.co, 'bk_diagrams', ['Bnnlo1']) or (merged is not None and 'Bnnlo1' in merged['names']) else [])
        with float64_setup(): # their denominators (up to k^16) underflow in float32 at k ~ kmin
            k123 = [asarray(k, dtype=float64) for k in getattr(self.co, 'float64_grid', np.asarray)(self.k123_ctr)]; self.setMctr(*k123)
            if 'Mnnlo1' in names: self.setMnnlo(*k123)
        for n in names: setattr(self, n, as_float(getattr(self, n)))
        if uvsub_tadpole: # float64 too: its quadrupole rows lose ~4e-3 in float32 on squeezed triangles with k1 = kmin
            with float64_setup(): self.setMtadpole(*[asarray(k, dtype=float64) for k in getattr(self.co, 'float64_grid', np.asarray)(self.k123)])
            self.Mtadpole = as_float(self.Mtadpole)
    
    def Bisp(self, bird):
        """One-loop bispectrum given a Bird(): leg contractions (contract), then the external legs bird.P1, P2, P3 (multiply)"""
        self.contract(bird); self.multiply(bird)

    def contract(self, bird):
        """per-leg loop contractions without the external power spectra, interpolated to the loop templates' grid: bird.bk_up, one dict per multipole"""
        coef = self.Coef(bird)
        bird.bk_up = []
        for i, _ in enumerate(self.co.bk_multipole):
            legs = self.loopmatmultiplier[i].get_legs(coef)
            bird.bk_up.append({name: s @ self.U if name == 'B222' else stack([l @ (self.Us if j in SOFT_LEGS[name] else self.U) for j, l in enumerate(s)]) for name, s in legs.items()}) # BLAS

    def multiply(self, bird):
        """loops, counterterms and NNLO from the contractions and the external legs bird.P1, P2, P3"""
        P1, P2 = stack([bird.P1, bird.P2, bird.P3]), stack([bird.P12, bird.P23, bird.P31])
        bird.B222 = array([up['B222'] for up in bird.bk_up])
        bird.B321_I = array([sum(P1[:, None] * up['B321_I'], axis=0) for up in bird.bk_up])
        bird.B321_II = array([sum(P2[:, None] * up['B321_II'], axis=0) for up in bird.bk_up])
        bird.B411 = array([sum(P2[:, None] * up['B411'], axis=0) for up in bird.bk_up])
        self.makeBctr(bird)
        if bird.with_bk_nnlo: self.makeBnnlo(bird)

    def loops_merged(self, bird, irsub=True, uvsub_tadpole=True):
        """Merged one-loop templates by leg class, leg independent: bird.bk_C = (C0 (Nl, n0, Nt), C1 (3, Nl, n1, Nt) of P1, P2, P3, C2 (3, Nl, Nu, Nt) of P12, P23, P31),
        rows of co.bk_merge['legs'][class]: the contractions merged on the loop-matrix grid then splined (U, Us), the IR/UV subtractions, counterterms and NNLO"""
        s, f, k = self.co.bk_merge, bird.f, self.k123
        n0, n1, n2 = (len(s['legs'][c]) for c in (0, 1, 2)); g = lambda t, c: s['groups'][(t, c)]
        coef = self.Coef(bird)
        if irsub: sigmavv = self.sigmavv(bird)
        if uvsub_tadpole: Intdqq2P113, Intdqq2P112 = self.tadpole_integrals(bird); zero = zeros_like(Intdqq2P113)
        if self.renorm_cutoff >= 0: I222, I321, IntdqP11 = self.uvmatch_integrals(bird)
        C = [], [], []
        for i, lm in enumerate(self.co.bk_multipole):
            L = self.loopmatmultiplier[i].get_legs(coef); ng = L['B222'].shape[-1]
            l1, l2 = merge_rows(zeros((3, n1, ng)), g('B321_I', 1), L['B321_I'], f), merge_rows(merge_rows(zeros((3, n2, ng)), g('B321_II', 2), L['B321_II'], f), g('B411', 2), L['B411'], f)
            c0 = merge_rows(zeros((n0, ng)), g('B222', 0), L['B222'], f) @ self.U # BLAS
            c1 = stack([x @ (self.Us if j in SOFT_LEGS['B321_I'] else self.U) for j, x in enumerate(l1)])
            c2 = stack([x @ (self.Us if j in SOFT_LEGS['B321_II'] else self.U) for j, x in enumerate(l2)])
            if irsub:
                for t in ('B222', 'B321_I', 'B321_II', 'B411'): c2 = merge_rows(c2, g(t, 2), -sigmavv * IR_legs(t, *k, lm), f)
            if uvsub_tadpole: c0, c1 = merge_rows(c0, g('B222', 0), UV222(*k, zero, Intdqq2P113, zero, zero, zero, lm), f), merge_rows(c1, g('B321_I', 1), Intdqq2P112 * self.Mtadpole[i], f)
            if self.renorm_cutoff >= 0:
                c0, c1 = merge_rows(c0, g('B222', 0), UV222(*k, *I222, lm), f), merge_rows(c1, g('B321_I', 1), UV321_I_legs(*k, *I321, lm), f)
                for t in ('B321_II', 'B411'): c2 = merge_rows(c2, g(t, 2), UV_pairs_legs(t, *k, IntdqP11, lm), f)
            for t, M in [('Bctr1', self.Mctr1), ('Bctr2', self.Mctr2)] + ([('Bnnlo1', self.Mnnlo1), ('Bnnlo2', self.Mnnlo2)] if bird.with_bk_nnlo else []): c2 = merge_rows(c2, g(t, 2), M[i], f)
            for X, x in zip(C, (c0, c1, c2)): X.append(x)
        bird.bk_C = stack(C[0]), stack(C[1], axis=1), stack(C[2], axis=1)

    def combine_merged(self, C, P):
        """Bloop (Nl, Nu, Nt) = C0 + sum_a P_a C1_a + sum_ab P_a P_b C2_ab from the leg classes C of loops_merged and the legs P (3, Nt)"""
        legs = self.co.bk_merge['legs']; C0, C1, C2 = C
        out = total(P[a] * P[b] * C2[j] for j, (a, b) in enumerate(PAIRS_AB))
        return add_rows(add_rows(out, legs[0], C0), legs[1], total(P[a] * C1[a] for a in range(3)))

    def multiply_merged(self, bird):
        """Bloop from the external legs bird.P1, P2, P3 (no or isotropic IR resummation)"""
        bird.Bloop = self.combine_merged(bird.bk_C, stack([bird.P1, bird.P2, bird.P3]))

    def Coef(self, bird, extrap='extrap'):
        """Coefficients (16,) of the massive-propagator fit (basis_fun1) of the undamped linear spectrum bird.iPBloopint on ktab1 (relative errors 1e-6), cached in bird.bk_coef"""
        if hasattr(bird, 'bk_coef'): return bird.bk_coef
        Ptab = bird.iPBloopint(self.ktab1)
        invcov1 = (1e-6 * Ptab)**(-2) # For the first fit, we use a covariance which is not the identity.
        bird.bk_coef = get_linearfit(Ptab, self.fullbasis1, invcov1)
        return bird.bk_coef

    def makeBctr(self, bird):
        """Counterterms: cached geometry (Nl, 3, Nctr, Nt) contracted with (P1P2, P2P3, P3P1), the legs of the loops (k123_ctr = k123_loop)"""
        PP = array([bird.P12, bird.P23, bird.P31])
        bird.Bctr1, bird.Bctr2 = einsum('lpnt,pt->lnt', self.Mctr1, PP), einsum('lpnt,pt->lnt', self.Mctr2, PP)
        return

    def makeBnnlo(self, bird):
        """NNLO: cached geometry (Nl, 3, Nnnlo, Nt) contracted with (P1P2, P2P3, P3P1)"""
        PP = array([bird.P12, bird.P23, bird.P31])
        bird.Bnnlo1, bird.Bnnlo2 = einsum('lpnt,pt->lnt', self.Mnnlo1, PP), einsum('lpnt,pt->lnt', self.Mnnlo2, PP)
        return

    def setMctr(self, k1, k2, k3):
        """Counterterm matrices per multipole, coefficients of (P1P2, P2P3, P3P1): shapes (Nl, 3, Nctr, Nt)"""
        l2 = {1: (getBctr1_l2mu1, getBctr2_l2mu1), 2: (getBctr1_l2mu2, getBctr2_l2mu2), 3: (getBctr1_l2mu3, getBctr2_l2mu3)}
        def get_M(i, lm):
            if lm['l'] == 0: return array([getM(k1, k2, k3, km=self.co.km), getM(k2, k3, k1, km=self.co.km), getM(k3, k1, k2, km=self.co.km)])
            return get_leg_coefficients(l2[lm['mu_i']][i], k1, k2, k3, order=2, kM=self.co.km)
        for i, (name, getM) in enumerate([('Mctr1', getMctr1_p123), ('Mctr2', getMctr2_p123)]): setattr(self, name, array([get_M(i, lm) for lm in self.co.bk_multipole]))
        return

    def setMnnlo(self, k1, k2, k3):
        """NNLO matrices per multipole, coefficients of (P1P2, P2P3, P3P1): shapes (Nl, 3, Nnnlo, Nt)"""
        l2 = {1: (getBnnlo1_l2mu1, getBnnlo2_l2mu1), 2: (getBnnlo1_l2mu2, getBnnlo2_l2mu2), 3: (getBnnlo1_l2mu3, getBnnlo2_l2mu3)}
        def get_M(i, lm):
            if lm['l'] == 0: return array([getM(k1, k2, k3, kr=self.co.kr), getM(k2, k3, k1, kr=self.co.kr), getM(k3, k1, k2, kr=self.co.kr)])
            return get_leg_coefficients(l2[lm['mu_i']][i], k1, k2, k3, order=2, kr=self.co.kr)
        for i, (name, getM) in enumerate([('Mnnlo1', getMnnlo1_p123), ('Mnnlo2', getMnnlo2_p123)]): setattr(self, name, array([get_M(i, lm) for lm in self.co.bk_multipole]))
        return
    
    def setMtadpole(self, k1, k2, k3):
        """k^0 tadpole of B321_I per unit int q^2 P11^2, coefficients of (P1, P2, P3): (Nl, 3, N321_I, Nt), geometry only"""
        e = [[ones_like(k1) if b == a else zeros_like(k1) for b in range(3)] for a in range(3)]
        self.Mtadpole = array([[UV321_I(k1, k2, k3, 0., 1., 0., 0., *e[a], lm) for a in range(3)] for lm in self.co.bk_multipole])

    def _add(self, bird, name, i, x):
        """bird.<name>[i] += x on either backend"""
        if is_jax: setattr(bird, name, getattr(bird, name).at[i].add(x))
        else: getattr(bird, name)[i] += x

    def tadpole_integrals(self, bird):
        """k^0 tadpoles of the fitted Plin, int q^2 P^3 and int q^2 P^2 (over pi^2)"""
        # the loop matrices hold the tadpoles of the fitted Plin exactly: int q^3 P^n dlnq by composite Gauss-Legendre on half decades from 1e-5 to 1e4 (the basis has Lorentzians in q^2 of widths
        # 0.004-0.26: < 1e-6), plus the tail beyond 1e4, where the fit decays as A / q^2 (int q^2 P^2 = A^2 / qmax); the trapezoid on logspace(-4, 1, 100) was 2-4e-3 off
        q, w = TADPOLE_NODES; P11 = dot(self.Coef(bird), basis_fun1(q)); A2 = (P11[-1] * q[-1]**2)**2 / q[-1] # reconstructed Plin from massive propagator basis
        return pi**-2 * sum(w * q**3 * P11**3), pi**-2 * (sum(w * q**3 * P11**2) + A2) # k^0

    def UVsub_tadpole(self, bird):
        """Fully subtract the k^0 tadpoles from every multipole (B222: monopole only; B321_I: ∝ Z1(k_i) P_i, quadrupoles too)."""
        Intdqq2P113, Intdqq2P112 = self.tadpole_integrals(bird)
        zero = zeros_like(Intdqq2P113)
        k1, k2, k3 = self.k123
        for i, lm in enumerate(self.co.bk_multipole): self._add(bird, 'B222', i, UV222(k1, k2, k3, zero, Intdqq2P113, zero, zero, zero, lm))
        bird.B321_I = bird.B321_I + Intdqq2P112 * einsum('lant,at->lnt', self.Mtadpole, stack([bird.P1, bird.P2, bird.P3]))
        return

    def UVmatch_k2(self, bird):
        """k^2 UV matching (renorm_cutoff >= 0) of B222, B321_I, B321_II, B411 on the loop-template grid, before any projection (unmerged path)"""
        if self.renorm_cutoff < 0: return
        self._apply_uvmatch_k2(bird)

    def uvmatch_integrals(self, bird):
        """integrals of the k^2 UV matching from the cutoff: the arguments of UV222 and UV321_I after (k1, k2, k3), and IntdqP11 of UV_pairs"""
        cs = self.Coef(bird)
        bq = basis_fun1(self.qUV)
        bqp = basis_fun1_prime(self.qUV)
        bqpp = basis_fun1_prime_prime(self.qUV)

        P11 = dot(cs, bq)
        P11p = dot(cs, bqp)
        P11pp = dot(cs, bqpp)

        IntdqP113 = pi**-2 * trapz(P11**3, x=self.qUV)
        Intdqq2P11P11p2 = pi**-2 * trapz(self.qUV**2 * P11 * P11p**2, x=self.qUV)
        IntdqqP112P11p = pi**-2 * trapz(self.qUV * P11**2 * P11p, x=self.qUV)
        Intdqq2P112P11pp = pi**-2 * trapz(self.qUV**2 * P11**2 * P11pp, x=self.qUV)

        IntdqP112 = pi**-2 * trapz(P11**2, x=self.qUV)
        Intdqq2P11P11pp = pi**-2 * trapz(self.qUV**2 * P11 * P11pp, x=self.qUV)
        IntdqqP11P11p = pi**-2 * trapz(self.qUV * P11 * P11p, x=self.qUV)
        IntdqP11 = pi**-2 * trapz(P11, x=self.qUV)
        zero = zeros_like(IntdqP113)
        return (IntdqP113, zero, Intdqq2P11P11p2, IntdqqP112P11p, Intdqq2P112P11pp), (IntdqP112, zero, Intdqq2P11P11pp, IntdqqP11P11p), IntdqP11

    def _apply_uvmatch_k2(self, bird):
        """Add the k^2 UV counterpieces of uvmatch_integrals to the loop templates"""
        I222, I321, IntdqP11 = self.uvmatch_integrals(bird)
        k1, k2, k3 = self.k123
        for i, lm in enumerate(self.co.bk_multipole): # UV222 and UV321_I return the local counterpieces, hence the addition
            self._add(bird, 'B222', i, UV222(k1, k2, k3, *I222, lm))
            self._add(bird, 'B321_I', i, UV321_I(k1, k2, k3, *I321, bird.P1, bird.P2, bird.P3, lm))
            for name in ('B321_II', 'B411'): self._add(bird, name, i, UV_pairs(name, k1, k2, k3, IntdqP11, bird.P1, bird.P2, bird.P3, lm))
        return

    def sigmavv(self, bird):
        """sigma_v^2 of the IR limits, pi^-2 int dq P(q) for 1e-4 < q < 0.2, from the fitted Plin"""
        q = geomspace(1.e-4, 0.2, 100) # logspace(-4, -1, 100) # internal q on which to evaluate the reconstructed Plin from massive propagator basis
        cs = self.Coef(bird)
        mpbq = basis_fun1(q) 
        pq = dot(cs, mpbq) # reconstructed Plin from massive propagator basis
        return pi**-2 * trapz(pq, x=q)

    def IRsub(self, bird):        
        """Subtract the IR limits sigma_v^2 IR of B222, B321_I, B321_II, B411 (unmerged path)"""
        sigmavv = self.sigmavv(bird)
        k1, k2, k3 = self.k123
        for i, lm in enumerate(self.co.bk_multipole):
            for name in ('B222', 'B321_I', 'B321_II', 'B411'): self._add(bird, name, i, -sigmavv * IR(name, k1, k2, k3, bird.P1, bird.P2, bird.P3, lm))


class _LoopMatMultiplier(object):
    """Loop matrices of one internal multipole (l, mu_i), from an HDF5 file (or a default file and its extensions, stitched), cached by path"""
    def __init__(self, l=0, mu_i=1, matrix_path='./'):
        import os
        paths = [matrix_path] if isinstance(matrix_path, (str, os.PathLike)) else list(matrix_path) # a file, or a default file followed by its supplementary extensions (stitched)
        key = tuple(os.path.abspath(p) for p in paths) # loaded files are cached by path: skies sharing a file reuse its data
        if not hasattr(_LoopMatMultiplier, '_LOOP_MATRIX_CACHE'):
            _LoopMatMultiplier._LOOP_MATRIX_CACHE = {}

        if key in _LoopMatMultiplier._LOOP_MATRIX_CACHE:
            L = _LoopMatMultiplier._LOOP_MATRIX_CACHE[key]
        else:
            with h5py.File(paths[0], 'r') as hf: L = get_dict_from_hdf5(hf) # lossless float32
            for p in paths[1:]: # extension: its triangles sit at the rows pb_rows of the stitched grid, the others are those of L, in their order
                with h5py.File(p, 'r') as hf: E, rows = get_dict_from_hdf5(hf), np.asarray(hf.attrs['pb_rows'])
                keep = np.setdiff1d(np.arange(len(L['keff']) + len(rows)), rows)
                if len(keep) != len(L['keff']): raise ValueError(f'Loop matrix extension {p} does not extend {paths[0]}: {len(rows)} rows of {len(keep) + len(rows)}')
                for k in [k for k in L if k.startswith('M') or k == 'keff']:
                    ax = 0 if k == 'keff' else 1; a, b = np.moveaxis(np.asarray(L[k]), ax, 0), np.moveaxis(np.asarray(E[k]), ax, 0)
                    out = np.empty((len(keep) + len(rows),) + a.shape[1:], dtype=a.dtype); out[keep], out[rows] = a, b; L[k] = np.moveaxis(out, 0, ax)
            if is_jax: L = {k: (array(v) if k.startswith('M') else v) for k, v in L.items()} # JAX arrays: jit hoists them as executable arguments, whereas NumPy constants are written into the HLO (GBs of text, several copies at compilation)
            _LoopMatMultiplier._LOOP_MATRIX_CACHE[key] = L
        
        # assert L['l'] == l
        # if l > 0: assert L['mu_i'] == mu_i

        basis_size = 16
        # Products c_n c_m c_p and c_n c_m are invariant under permutations
        # of their indices. The canonical matrices sum those permutations and
        # store only sorted triples (816 entries) and pairs (136 entries).
        self.coef_index_222 = array(list(combinations_with_replacement(range(basis_size), 3)))
        self.coef_index_321 = array(list(combinations_with_replacement(range(basis_size), 2)))

        self.M222 = L['M222_sym']
        self.keff = L.get('keff') # (Ntri, 3) triangles of the tabulation, when stored

        self.M321_I_p1 = L['M321_I_p1_sym']
        self.M321_I_p2 = L['M321_I_p2_sym']
        self.M321_I_p3 = L['M321_I_p3_sym']

        self.M321_II_p12 = L['M321_II_p12']
        self.M321_II_p23 = L['M321_II_p23']
        self.M321_II_p31 = L['M321_II_p31']
        
        self.M411_p123 = L['M411_p123']
        self.M411_p231 = L['M411_p231']
        self.M411_p312 = L['M411_p312']

        self.optipathB222 = einsum_path('q,bkq->bk', ones(self.M222.shape[-1]), self.M222, optimize='optimal')[0]

    def get_legs(self, coef):
        """Loop contractions without the external power spectra, per leg (B321_I: P1, P2, P3; B321_II, B411: P12, P23, P31), on the loop-matrix grid"""
        i, j, k = self.coef_index_222.T
        c321 = coef[self.coef_index_321[:, 0]] * coef[self.coef_index_321[:, 1]]
        return {'B222': einsum('q,bkq->bk', coef[i] * coef[j] * coef[k], self.M222, optimize=self.optipathB222),
                'B321_I': stack([einsum('q,bkq->bk', c321, M) for M in (self.M321_I_p1, self.M321_I_p2, self.M321_I_p3)]),
                'B321_II': stack([einsum('n,bkn->bk', coef, M) for M in (self.M321_II_p12, self.M321_II_p23, self.M321_II_p31)]),
                'B411': stack([einsum('n,bkn->bk', coef, M) for M in (self.M411_p123, self.M411_p231, self.M411_p312)])}
    
