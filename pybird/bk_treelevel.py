from pybird.module import *
from pybird.common import co, LOOP35_G1
from pybird.utils import _get_path_cache
from pybird.bk_functions import get_leg_coefficients, getB211_integrand_multipole_factor, getB211_analytic_p123, getM211_p123, getMstoch2_p123, getBstoch1_l2mu1, getBstoch2_l2mu1, getBstoch1_l2mu2, getBstoch2_l2mu2, getBstoch1_l2mu3, getBstoch2_l2mu3 

# ===================================================

def _ap_triangle_coordinates(mu, phi, k1, k2, k3, qperp, F):
    """True sides and cosines of the fiducial triangles (k1, k2, k3) at the orientation (mu = nu1, phi), with qperp and F = qpar/qperp: returns (q1, q2, q3), the fiducial
    line-of-sight cosines (nu1, nu2, nu3) and the true ones (mu1, mu2, mu3). The same linear map acts on every leg, so closure is preserved; machine-precision excursions
    beyond the physical boundary are clipped, larger ones are invalid (NumPy: ValueError; JAX: NaN)."""
    epsilon = maximum(
        finfo(asarray(k1+k2+k3).dtype).eps,
        finfo(asarray(mu).dtype).eps,
    )
    scale = maximum(maximum(abs(k1), abs(k2)), abs(k3))
    length_tolerance = 64.0 * epsilon * scale
    angular_tolerance = 64.0 * epsilon
    valid_geometry = (
        (k1 > 0.0) & (k2 > 0.0) & (k3 > 0.0)
        & (k1 <= k2+k3+length_tolerance)
        & (k2 <= k1+k3+length_tolerance)
        & (k3 <= k1+k2+length_tolerance)
        & (mu >= -1.0-angular_tolerance)
        & (mu <= 1.0+angular_tolerance)
    )
    valid = valid_geometry & (qperp > 0.0) & (F > 0.0)
    if not is_jax:
        if not np.all(np.asarray(valid_geometry)):
            raise ValueError("AP remapping requires positive, closed fiducial triangles")
        if not np.all(np.asarray((qperp > 0.0) & (F > 0.0))):
            raise ValueError("AP remapping requires positive qperp and F")

    # Project only machine-precision side-length excursions onto the flattened
    # boundary.  Larger excursions have already been rejected above.
    k1, k2, k3 = (
        minimum(k1, k2+k3),
        minimum(k2, k1+k3),
        minimum(k3, k1+k2),
    )
    cos12_raw = -(k1*k1 + k2*k2 - k3*k3) / (2.0*k1*k2)
    cos12 = (
        where(valid, clip(cos12_raw, -1.0, 1.0), nan)
        if is_jax else clip(cos12_raw, -1.0, 1.0)
    )
    sin12 = sqrt(maximum(0.0, 1.0-cos12*cos12))

    # nu_i are the fiducial line-of-sight cosines.  The third one follows
    # from k1 + k2 + k3 = 0 rather than being regularized independently.
    nu1 = clip(mu, -1.0, 1.0)
    sin1 = sqrt(maximum(0.0, 1.0-nu1*nu1))
    nu2 = nu1*cos12 + sin1*sin12*sin(phi)
    nu3 = -(k1*nu1 + k2*nu2) / k3
    nu1, nu2, nu3 = (clip(value, -1.0, 1.0) for value in (nu1, nu2, nu3))

    def remap(k, nu):
        # This form is algebraically equivalent to
        # 1 + nu**2 * (F**-2 - 1), but cannot suffer cancellation into a
        # negative square-root argument for a valid line-of-sight cosine.
        scale = sqrt(maximum(0.0, 1.0-nu*nu) + (nu/F)**2)
        return k/qperp * scale, nu/F/scale

    q1, mu1 = remap(k1, nu1)
    q2, mu2 = remap(k2, nu2)
    q3, mu3 = remap(k3, nu3)
    if is_jax:
        q1, q2, q3 = (where(valid, value, nan) for value in (q1, q2, q3))
        nu1, nu2, nu3 = (where(valid, value, nan) for value in (nu1, nu2, nu3))
        mu1, mu2, mu3 = (where(valid, value, nan) for value in (mu1, mu2, mu3))
    return (q1, q2, q3), (nu1, nu2, nu3), (mu1, mu2, mu3)

class bk_TreeLevel(object):
    """Tree-level bispectrum B211 (analytic EdS form, or on the orientation grid with AP, fNL, exact time, redshift smearing or the aniso IR damping), the stochastic
    templates Bstoch1, Bstoch2 and the mixed one-loop stochastic term Bstloop."""
    def __init__(self, with_ap=True, H_fid=None, D_fid=None, tree_level=False, smearing=None, resum_aniso=False, co=co):
        
        self.co, self.tree_level, self.smearing = co, tree_level, smearing # smearing: redshift-error damping, exact on the angular grid
        self.resum_aniso = resum_aniso # anisotropic IR-resummation damping: needs the angular grid
        if self.co.with_bk_binning or self.co.with_bk_survey_mask or self.co.with_bk_tripoSH or self.co.linear_ap_tree or self.co.with_bk_sh: self.k123 = self.co._k123 # fixed grid for spline, high sampling
        else: self.k123 = self.co.k123_eff                 # effective k's
        if self.co.with_bk_binning or self.co.with_bk_survey_mask or self.co.with_bk_tripoSH or self.co.with_bk_ap or self.co.with_bk_sh:
            self.k123_stoch = self.co._k123
        else:
            self.k123_stoch = self.co.k123_eff

        self.with_ap = with_ap

        # AP: loading fixed integration grid
        if self.with_ap: self.set_angular_grid(H_fid=H_fid, D_fid=D_fid)
        
        # we need those for tree-level
        with float64_setup(): self.setMstoch(*(asarray(k, dtype=float64) for k in getattr(self.co, 'float64_grid', np.asarray)(self.k123_stoch))) # closed forms with k^-n quadrupole kernels: float64, then cast
        self.Mstoch1, self.Mstoch2 = as_float(self.Mstoch1), as_float(self.Mstoch2)
        if getattr(self.co, 'bk_stoch_loop', None):
            k64, kpk = self.co.float64_grid(self.k123_stoch), np.asarray(self.co.k, dtype=np.float64)
            if k64.min() < kpk[0] * (1. - 1e-6) or k64.max() > kpk[-1] * (1. + 1e-6): raise ValueError("'with_bk_stoch_loop': the Bk legs [%g, %g] must lie within the Pk loop grid [%g, %g]: raise 'kmax' above the Bk legs." % (k64.min(), k64.max(), kpk[0], kpk[-1]))
            self.Gstloop = as_float(stloop_geometry(k64, self.co.bk_multipole)) / self.co.nd

    def set_angular_grid(self, H_fid=None, D_fid=None):
        """Gauss-Legendre orientation grid (n_mu, n_phi) on mu in [0, 1], phi in [-pi/2, pi/2] (a quarter of the sphere, times 4): (4, 7), (5, 11) with smearing, or
        self.angular_grid; used by AP, fNL, exact time, smearing and the aniso IR damping"""
        if self.with_ap:
            if H_fid is not None and D_fid is not None: self.H, self.DA = H_fid, D_fid
        tidx = np.arange(self.k123.shape[-1]) # numpy: concrete constants even when first built inside a jitted call (no leaked tracers)

        # We use a quarter of the integration domain because of symmetries. We multiply the AP integral by 4 below
        from pybird.utils import gauss_legendre_interval # gauss-legendre converges faster (2n-1 vs. 2n-3)
        n_mu, n_phi = getattr(self, 'angular_grid', None) or ((5, 11) if getattr(self, 'smearing', None) is not None else (4, 7)) # 90% Delta chi^2 0.006 over the Stage IV ensemble at q = 1, eta = 0.05 ((4, 6): 0.12); smearing: (4, 7) gives 0.31 at vsmear2 = 50, (5, 11) 1e-6 (8e-4 at 100); override with self.angular_grid
        mulist, muw = (np.asarray(x) for x in gauss_legendre_interval(n_mu, 0.0, 1.0))
        philist, phiw = (np.asarray(x) for x in gauss_legendre_interval(n_phi, -0.5*np.pi, 0.5*np.pi))
        self.Wmu  = muw.reshape((1, n_mu, 1))
        self.Wphi = phiw.reshape((1, 1, n_phi))
        self.tt, self.mm, self.ff = np.meshgrid(tidx, mulist, philist, indexing='ij')
        return
            
    
    def get_AP_param(self, bisp=None, DA=None, H=None):
        """(qperp, qpar) = (DA/DA_fid, H_fid/H), from a Bird or from DA, H"""
        if bisp is not None:
            qperp = bisp.DA / self.DA
            qpar = self.H / bisp.H
        elif DA is not None and H is not None:
            qperp = DA / self.DA
            qpar = self.H / H
        return qperp, qpar

    def getB211_analytic(self, k123, ipklin):
        """Orientation-averaged EdS tree level (Nl, 14, Nt) at k123 (3, Nt) from the linear spectrum ipklin: three permutations, the quadrupole leg relabelled per permutation"""
        k1, k2, k3 = k123
        B211 = []
        for lm in self.co.bk_multipole:
            l, mu_i = lm['l'], lm['mu_i'] # below we use a different mu_i for the different permutations
            B211.append( getB211_analytic_p123(k1, k2, k3, l=l, mu_i=((mu_i-1-0)%3)+1) * ipklin(k1) * ipklin(k2) + 
                getB211_analytic_p123(k2, k3, k1, l=l, mu_i=((mu_i-1-1)%3)+1) * ipklin(k2) * ipklin(k3) + 
                getB211_analytic_p123(k3, k1, k2, l=l, mu_i=((mu_i-1-2)%3)+1) * ipklin(k3) * ipklin(k1) )
        return array(B211)

    def getB211_integrand(self, q1, q2, q3, mu1, mu2, mu3, P1, P2, P3, phi, G1=1., DeltacG1th=0., multipole_mu=None, weights=None):
        """Tree-level integrand (Nl, 14, ...) at true sides q and cosines mu, with the multipole weights at multipole_mu (default mu); with weights, its angular integral (Nl, 14, Nt)"""
        if multipole_mu is None: multipole_mu = (mu1, mu2, mu3)
        factors = array([getB211_integrand_multipole_factor(*multipole_mu, **bk_mult_dict) for bk_mult_dict in self.co.bk_multipole])
        res = (getM211_p123(q1, q2, q3, mu1, mu2, G1=G1, DeltacG1th=DeltacG1th) * P1 * P2
            + getM211_p123(q2, q3, q1, mu2, mu3, G1=G1, DeltacG1th=DeltacG1th) * P2 * P3
            + getM211_p123(q3, q1, q2, mu3, mu1, G1=G1, DeltacG1th=DeltacG1th) * P3 * P1)
        if weights is None: return einsum('l...,b...->lb...', factors, res)
        return einsum('ltmp,btmp->lbt', factors * weights, res) # angular quadrature (mu, phi) contracted on the fly
    
    def getB211AP_integrand(self, mu, phi, k1, k2, k3, bisp, fnl=None, weights=None):
        """Tree-level integrand on the angular grid; with quadrature weights (shape broadcast to (Nt, Nmu, Nphi)), the angular integral instead"""
        (q1, q2, q3), (nu1, nu2, nu3), (mu1, mu2, mu3) = (
            _ap_triangle_coordinates(
                mu, phi, k1, k2, k3, self.qperp, self.F,
            )
        )
        w = self.APfactor * (1. if weights is None else weights)
        if getattr(self, 'smearing', None) is not None: w = w * self.smearing.D(k1 * nu1, bisp.vsmear2) * self.smearing.D(k2 * nu2, bisp.vsmear2) * self.smearing.D(k3 * nu3, bisp.vsmear2) # observed k_i nu_i
        w_in = None if weights is None else w * ones_like(q1) # on the fly: the weights go with the multipole factors

        if fnl is None: # standard tree-level bispectrum
            P1, P2, P3 = bisp.iPBtree(q1, mu1), bisp.iPBtree(q2, mu2), bisp.iPBtree(q3, mu3)
            B211 = self.getB211_integrand(
                q1, q2, q3, mu1, mu2, mu3, P1, P2, P3, phi,
                G1=bisp.G1, DeltacG1th=3/7.-bisp.G1t,
                multipole_mu=(nu1, nu2, nu3), weights=w_in,
            )
        else: # fnl tree-level contribution
            phit1, phit2, phit3, W123, W231, W312, P1, P2, P3 = fnl.phit(q1), fnl.phit(q2), fnl.phit(q3), fnl.W123(q1, q2, q3), fnl.W123(q2, q3, q1), fnl.W123(q3, q1, q2), bisp.iPBtree_ext(q1, mu1), bisp.iPBtree_ext(q2, mu2), bisp.iPBtree_ext(q3, mu3)
            B211 = fnl.getB211_integrand(
                q1, q2, q3, mu1, mu2, mu3,
                phit1, phit2, phit3, W123, W231, W312, P1, P2, P3,
                multipole_mu=(nu1, nu2, nu3), weights=w_in,
            )
        return B211 if weights is not None else w * B211

    def getB211AP(self, triangles, bird, fnl=None, with_measure=False):
        """Tree level (or its fNL part) on the orientation grid, integrated: (Nl, Nterm, Nt) at the fiducial triangles (3, Nt)"""
        B = self.getB211AP_integrand(self.mm, self.ff, triangles[0, self.tt], triangles[1, self.tt], triangles[2, self.tt], bird, fnl=fnl, weights=4. * self.Wmu * self.Wphi)
        if with_measure: return 4. * prod(triangles, axis=0) * B
        else: return B

    def makeB211(self, bird, fnl=None, idx_fnl_shape=0):
        """Tree level bird.B211 (Nl, 14, Nt) on self.k123, or its fNL part bird.B211fnl[:, idx_fnl_shape]: on the orientation grid with AP, fNL, exact time, smearing
        or the aniso IR damping, else the analytic EdS form; with_exact_tree_tripoSH also sets bird.get_B211_analytic"""
        if self.with_ap or fnl is not None or self.co.exact_time or getattr(self, 'smearing', None) is not None or getattr(self, 'resum_aniso', False): # exact-time coefficients are not encoded in the EdS analytic matrix; the smearing and the anisotropic IR damping need the angular grid
            if not hasattr(self, 'mm'): self.set_angular_grid()
            if self.with_ap: self.qperp, qpar = self.get_AP_param(bird)
            else: self.qperp, qpar = 1., 1.
            self.F = qpar/self.qperp
            self.APfactor = (qpar * self.qperp**2)**(-2)        # volume factor in front of the integral
            B211 = self.getB211AP(self.k123, bird, fnl=fnl) 
        else: 
            B211 = self.getB211_analytic(self.k123, bird.iPBtree1) # analytical integral
        
        if fnl is None: 
            bird.B211 = B211
        else: 
            if is_jax: bird.B211fnl = bird.B211fnl.at[:, idx_fnl_shape].set(B211)
            else: bird.B211fnl[:, idx_fnl_shape] = B211
        
        if self.co.with_exact_tree_tripoSH: self.setB211_analytic(bird)
        return
    
    def setB211_analytic(self, bird):
        """bird.get_B211_analytic(k123): the analytic EdS tree level at any triangles (exact tree for tripoSH)"""
        def get_B211_analytic(k123):
            return self.getB211_analytic(k123, bird.iPBtree1)
        bird.get_B211_analytic = get_B211_analytic
        return

    # def makeB211(self, bird, fnl=None, idx_fnl_shape=0):
    #     """Compute the tree-level bispectrum, in the object bisp, With AP effect, and with binning """
    #     if self.with_ap:
    #         self.qperp, qpar = self.get_AP_param(bird)
    #         self.F = qpar/self.qperp
    #         self.APfactor = (qpar * self.qperp**2)**(-2) # volume factor in front of the integral

    #     if self.with_bk_binning:
    #         if self.with_ap or fnl is not None: b211_u_tri = self.getB211AP(self.u_tri, bird, fnl=fnl)     # bispectrum evaluated only on unique triangles over all bins
    #         else: b211_u_tri = self.getB211_analytic(self.u_tri, bird.iPBtree1) # analytic for monopole tree-level bispectrum only (not fnl contribution)
    #         def get_b211_binned(c):
    #             nterm = 20 if fnl is not None else 14
    #             return trapz(trapz(trapz( self.int_measure_u[self.idx_r_to_u_tri[c]].reshape(self.hk, self.hk, self.hc) 
    #                 * b211_u_tri[:, :, self.idx_r_to_u_tri[c]].reshape(-1, nterm, self.hk, self.hk, self.hc),
    #                 x=self.cos12_3d[c], axis=-1), x=self.k2_1d[c], axis=-1), x=self.k1_1d[c], axis=-1)  / self.binvol[c]
    #         B211 = moveaxis(array([get_b211_binned(c) for c in range(self.nt)]), 0, -1) # (multipoles, terms, triangles)
    #     else:
    #         if self.with_ap or fnl is not None: B211 = self.getB211AP(self.k123_eff, bird, fnl=fnl) # (multipoles, terms, triangles)
    #         else: B211 = self.getB211_analytic(self.k123_eff, bird.iPBtree1) 
        
    #     if fnl is None: bird.B211 = B211
    #     else: 
    #         if is_jax: bird.B211fnl = bird.B211fnl.at[:, idx_fnl_shape].set(B211)
    #         else: bird.B211fnl[:, idx_fnl_shape] = B211
    #     return
    
    def Bisp(self, bird):
        """Tree level B211 and the stochastic templates Bstoch1, Bstoch2 of a Bird"""
        self.makeB211(bird)
        self.makeBstoch1(*self.k123_stoch, bird) # this one is cosmology independent, so we can compute it once and for all; now it's a bit stupid, but probably not dramatic since it's just two terms
        self.makeBstoch2(*self.k123_stoch, bird)
        
        
    def makeBstoch1(self, k1, k2, k3, bird): 
        """Shot noise in 1/nbar^2, bird.Bstoch1 (Nl, 3, Nt): cosmology independent (tree level: Bd1 only)"""
        bird.Bstoch1 = self.Mstoch1
        if self.tree_level: bird.Bstoch1 = bird.Bstoch1 * array([1., 0., 0.])[:, None] # tree level keeps only the k^0 stochastic terms (Bd1; Be1, Be5): the k^2 ones (Bd2, Bd3, Be2-4, Be6-12) are beyond
        return
    
    def makeBstoch2(self, k1, k2, k3, bird): 
        """Shot noise in 1/nbar, bird.Bstoch2 (Nl, Nstoch2, Nt): cached geometry (Nl, 3, Nstoch2, Nt) contracted with (P1, P2, P3); with Bstloop and the iso
        resummation, the k^0 rows (stloop_lo) take the legs Plo"""
        P = array([bird.P1, bird.P2, bird.P3]) if hasattr(bird, 'P1') and bird.P1.shape[-1] == k1.shape[-1] else array([bird.iPBloop(k1), bird.iPBloop(k2), bird.iPBloop(k3)])
        lo = self.stloop_lo()
        if lo is None or not bird.with_bk_resum or bird.resum_aniso: bird.Bstoch2 = einsum('lpnt,pt->lnt', self.Mstoch2_kept(), P); return # aniso: bk_ResumAniso takes the factor (lo)
        Plo, m = array([exp(bird.ilogPlo(log(k))) for k in (k1, k2, k3)]), array(lo)[:, None] # iso: the k^0 legs with the one-loop tree factor (1 + k^2 Sigma^2) exp(-k^2 Sigma^2) on the wiggles
        bird.Bstoch2 = einsum('lpnt,pt->lnt', self.Mstoch2_kept() * (1. - m), P) + einsum('lpnt,pt->lnt', self.Mstoch2_kept() * m, Plo)

    def stloop_lo(self):
        """With Bstloop (its rows resummed with exp(-k^2 Sigma^2)), the mask (Nstoch2,) of the k^0 rows of Bstoch2 (Be1: 0-3, Be5: 16-17), whose wiggles take the one-loop
        tree factor (1 + k^2 Sigma^2) exp(-k^2 Sigma^2), as the Pk linear term; None otherwise"""
        return np.array([1.] * 4 + [0.] * 12 + [1.] * 2 + [0.] * 14) if getattr(self.co, 'bk_stoch_loop', None) else None

    def makeBstloop(self, bird, Ploopl, k):
        """Mixed one-loop stochastic term: Bstloop (Nl, 12, Nt) = sum_i Gstloop[l, i] P_{l_c, r}(k_i), the Pk loop rows Ploopl (Nl_pk, 12, Nk) on k (UV-subtracted,
        IR-resummed when on) splined (not-a-knot) to the legs of the stochastic grid; other layouts (Nloop = 22, 35) are first reduced to the 12 bias monomials (stloop_reduction)"""
        if Ploopl.shape[1] != 12: Ploopl = einsum('rj,ljk->lrk', stloop_reduction(Ploopl.shape[1], bird.f, bird.G1t, bird.Y1, bird.V12t, bird.G1), Ploopl)
        k123, ells = clip(self.k123_stoch, k[0], k[-1]), sorted({m['l'] // 2 for m in self.co.bk_multipole}) # load_engines checks the coverage: the clip only absorbs rounding
        P = {j: interp1d(k, Ploopl[j], axis=-1, kind='cubic')(k123) for j in ells} # (12, 3, Nt)
        bird.Bstloop = stack([einsum('it,rit->rt', self.Gstloop[c], P[m['l'] // 2]) for c, m in enumerate(self.co.bk_multipole)])

    def Mstoch2_kept(self):
        """Mstoch2 (Nl, 3, Nstoch2, Nt); at tree level only the k^0 stochastic terms (Bd1; Be1, Be5) are kept: the k^2 ones (Bd2, Bd3, Be2-4, Be6-12) are beyond"""
        return self.Mstoch2 * array([1.] * 4 + [0.] * 12 + [1.] * 2 + [0.] * 14)[:, None] if self.tree_level else self.Mstoch2
    
    def setMstoch(self, k1, k2, k3):
        """Stochastic matrices per multipole: Mstoch1 (Nl, 3, Nt), times 1/nbar^2; Mstoch2 (Nl, 3, Nstoch2, Nt), coefficients of (P1, P2, P3), times 1/nbar, its
        line-of-sight rows (Be3, Be4, Be9-12) rescaled by (km/kr)^2"""
        km, kr, nd = self.co.km, self.co.kr, self.co.nd
        l2 = {1: (getBstoch1_l2mu1, getBstoch2_l2mu1), 2: (getBstoch1_l2mu2, getBstoch2_l2mu2), 3: (getBstoch1_l2mu3, getBstoch2_l2mu3)}
        M0 = array([ones_like(k1), (k1**2 + k2**2 + k3**2) / km**2, zeros_like(k1)]) / nd**2
        # Only the line-of-sight Bd3 contributes to the stochastic quadrupole.
        self.Mstoch1 = array([M0 if lm['l'] == 0 else l2[lm['mu_i']][0](k1, k2, k3, None, kr, nd) for lm in self.co.bk_multipole])
        self.Mstoch2 = array([array([getMstoch2_p123(k1, k2, k3, km=km, nbar=nd), getMstoch2_p123(k2, k3, k1, km=km, nbar=nd), getMstoch2_p123(k3, k1, k2, km=km, nbar=nd)]) if lm['l'] == 0
            else get_leg_coefficients(l2[lm['mu_i']][1], k1, k2, k3, order=1, kM=km, nd=nd) for lm in self.co.bk_multipole])
        # In the Be1–Be12 row order of bk_bias_rows, Be3/4 and Be9–12
        # carry line-of-sight derivatives. Convert their common km normalization.
        los_scale = (km / kr)**2
        self.Mstoch2 = self.Mstoch2 * array([1.] * 8 + [los_scale] * 8 + [1.] * 8 + [los_scale] * 8)[:, None]
        return

def stloop_geometry(k123, multipoles):
    """(Nl, 3, Nt) leg weights of the Bk component (l, mu_i) = (0, 1) or (2, n) on the power multipole P_l(k_i, mu_i): 1 for the monopole and for i = n, L2(k_n . k_i / (k_n k_i)) otherwise
    (exact for l <= 2: the L2 addition theorem averaged over orientations)"""
    k = np.asarray(k123, dtype=np.float64); out = np.ones((len(multipoles),) + k.shape)
    for c, m in enumerate(multipoles):
        n = m['mu_i'] - 1
        for i in range(3):
            if m['l'] == 2 and i != n: x = (k[3 - i - n]**2 - k[i]**2 - k[n]**2) / (2. * k[i] * k[n]); out[c, i] = 1.5 * x**2 - 0.5
    return out

# Pk loop rows (bird.bloop) as one of the 12 tracer-bias monomials (1, b1, b2, b3, b4, b1^2, b1 b2, b1 b3, b1 b4, b2^2, b2 b4, b4^2) times a bias-independent factor of
# (f, G1t, Y1, V12t), as (index, power of f, power of G1t, of Y1, of V12t) per row; Nloop = 22: EdS without time (f outside the templates), 35: exact time (times G1**LOOP35_G1)
_F = lambda n, g=0, y=0, v=0: (n, g, y, v)
STLOOP_ROWS = {22: [(0, _F(2)), (0, _F(3)), (0, _F(4)), (1, _F(1)), (1, _F(2)), (1, _F(3)), (2, _F(1)), (2, _F(2)), (3, _F(1)), (4, _F(1)), (4, _F(2)),
                    (5, _F(0)), (5, _F(1)), (5, _F(2)), (6, _F(0)), (6, _F(1)), (7, _F(0)), (8, _F(0)), (8, _F(1)), (9, _F(0)), (10, _F(0)), (11, _F(0))],
               35: [(0, _F(2)), (0, _F(2, 1)), (0, _F(2, 2)), (0, _F(2, 0, 1)), (0, _F(2, 0, 0, 1)), (0, _F(3)), (0, _F(3, 1)), (0, _F(4)),
                    (1, _F(1)), (1, _F(1, 1)), (1, _F(1, 0, 1)), (1, _F(1, 0, 0, 1)), (1, _F(2)), (1, _F(2, 1)), (1, _F(3)), (2, _F(1)), (2, _F(1, 1)), (2, _F(2)), (3, _F(1)),
                    (4, _F(1)), (4, _F(1, 1)), (4, _F(2)), (5, _F(0)), (5, _F(0, 0, 1)), (5, _F(1)), (5, _F(1, 1)), (5, _F(2)), (6, _F(0)), (6, _F(1)), (7, _F(0)),
                    (8, _F(0)), (8, _F(1)), (9, _F(0)), (10, _F(0)), (11, _F(0))]}

def stloop_reduction(nloop, f, G1t, Y1, V12t, G1=1.):
    """(12, Nloop) map from the Pk loop rows to the 12 tracer-bias monomials, with the bias-independent factors folded in (STLOOP_ROWS; G1 for Nloop = 35, as bird.bloop)"""
    rows = STLOOP_ROWS[nloop]; onehot = np.zeros((12, nloop)); onehot[[r for r, _ in rows], np.arange(nloop)] = 1.
    g1 = LOOP35_G1 if nloop == 35 else (0,) * nloop
    return onehot * stack([f**n * G1t**g * Y1**y * V12t**v * G1**p for (_, (n, g, y, v)), p in zip(rows, g1)])[None, :]
