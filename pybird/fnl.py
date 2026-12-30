from pybird.module import *
from pybird.common import co
from pybird.bk_functions import getB211_integrand_multipole_factor

def setM211fnl_p123(k1, k2, k3, mu1, mu2, phit1, phit2, W123):
    """Rows (20, ...) of the tree-level fNL bispectrum kernel for the pair (k1, k2), to multiply P1 P2: primordial term W123 and scale-dependent bias phit1, phit2 (one of the three permutations)."""
    return array([
        W123/3.,
        -((k1**2 + k2**2 - k3**2)*((k1**2 + 2*k2**2)*phit2 + (2*k1**2 + k2**2)*phit1))/(2.*k1**2*k2**2),
        phit1 + phit2,
        (3*(k1**2 + k2**2 - k3**2)**2*(phit1 + phit2))/(8.*k1**2*k2**2),
        ((k1**4 + (k2**2 - k3**2)**2 + 2*k1**2*(6*k2**2 - k3**2))*(phit1 + phit2))/(7.*k1**2*k2**2),
        2*(phit1 + phit2),
        ((k1**2*mu1**2 + 2*k1*k2*mu1*mu2 + k2**2*mu2**2 + k3**2*(mu1**2 + mu2**2))*W123)/(3.*k3**2),
        ((k1*mu1 + k2*mu2)*((k2*mu1 + 2*k1*mu2)*phit1 + (2*k2*mu1 + k1*mu2)*phit2))/(k1*k2),
        -((3*k1**4 + 3*k2**4 + k2**2*k3**2 - 4*k3**4 + k1**2*(-6*k2**2 + k3**2))*(k1*mu1 + k2*mu2)**2*(phit1 + phit2) + 7*k3**2*(k1**2 + k2**2 - k3**2)*mu1**2*(k1**2*phit1 + k2**2*phit2) + 7*k3**2*(k1**2 + k2**2 - k3**2)*mu2**2*(k1**2*phit1 + k2**2*phit2) + 7*(k1**2 + k2**2)*k3**2*(k1**2 + k2**2 - k3**2)*(mu2**2*phit1 + mu1**2*phit2))/(14.*k1**2*k2**2*k3**2),
        (mu1**2 + mu2**2)*(phit1 + phit2),
        (3*(k1**2 + k2**2 - k3**2)**2*(mu1**2 + mu2**2)*(phit1 + phit2))/(8.*k1**2*k2**2),
        ((k1**4 + (k2**2 - k3**2)**2 + 2*k1**2*(6*k2**2 - k3**2))*(mu2**2*phit1 + mu1**2*phit2))/(7.*k1**2*k2**2),
        2*(mu2**2*phit1 + mu1**2*phit2),
        ((k1**2*mu1**2*(mu1**2 + mu2**2) + 2*k1*k2*mu1*mu2*(mu1**2 + mu2**2) + mu2**2*(k3**2*mu1**2 + k2**2*(mu1**2 + mu2**2)))*W123)/(3.*k3**2),
        (2*(k1*mu1 + k2*mu2)*(mu2*(k2*mu1*mu2 + k1*(mu1**2 + mu2**2))*phit1 + mu1*(k1*mu1*mu2 + k2*(mu1**2 + mu2**2))*phit2))/(k1*k2),
        -(7*k3**2*(k1**2 + k2**2 - k3**2)*mu1**2*mu2**2*(k1**2*phit1 + k2**2*phit2) + (3*k1**4 + 3*k2**4 + k2**2*k3**2 - 4*k3**4 + k1**2*(-6*k2**2 + k3**2))*(k1*mu1 + k2*mu2)**2*(mu2**2*phit1 + mu1**2*phit2))/(14.*k1**2*k2**2*k3**2),
        mu1**2*mu2**2*(phit1 + phit2),
        (3*(k1**2 + k2**2 - k3**2)**2*mu1**2*mu2**2*(phit1 + phit2))/(8.*k1**2*k2**2),
        (mu1**2*mu2**2*(k1*mu1 + k2*mu2)**2*W123)/(3.*k3**2),
        (mu1*mu2*(k1*mu1 + k2*mu2)*(mu2**2*(2*k1*mu1 + k2*mu2)*phit1 + mu1**2*(k1*mu1 + 2*k2*mu2)*phit2))/(k1*k2),
    ])

class Fnl(object): 
    """Primordial non-Gaussianity of shape ``fnl_shape``: 'lo' (local), 'eq' (equilateral) or 'or' (orthogonal).

    Provides the scale-dependent bias factor ``phit(k) = wbeta (k/km)^beta / alpha(k)``, with alpha(k) the transfer
    function from the primordial potential to the linear matter field (cosmology input ``alphain``), the linear
    power spectrum template `P11fnl` and the tree-level bispectrum rows (`getB211_integrand`, `setBiasfnl`).
    """
    
    def __init__(self, fnl_shape, co=co):

        self.fnl_shape = fnl_shape
        if fnl_shape == 'lo':
            self.beta = 0
            self.Ft = self.Ftlocal
            self.wbeta = 2/3.
        elif fnl_shape == 'eq':
            self.beta = 2
            self.Ft = self.Fteq
            self.wbeta = 4/3.
        elif fnl_shape == 'or':
            self.beta = 2 
            self.Ft = self.Ftor
            self.p = 8.52
            self.wbeta = 4*(9-7*self.p)/27. # -7.5
        else:
            raise Exception("Type of NG can be either 'lo', 'eq', or 'or'")
        
        self.co = co

        self.delta_crit = 1.686 # this is for the nonlocal bias relation to b1 , eq. (40)
    
    def set_cosmo(self, cosmo):
        """Read f, the transfer function ``alphain`` ({'k (h/Mpc)', 'alpha'}) and P_lin (``kk``, ``pk_lin``) from ``cosmo``."""
        self.f = cosmo["f"] 
        self.alphain = interp1d(cosmo["alphain"]['k (h/Mpc)'], cosmo["alphain"]['alpha'], kind='cubic')
        self.iP11fnl = interp1d(cosmo["kk"], 2. * self.phit(cosmo["kk"]) * cosmo["pk_lin"], kind='cubic')

    def Ftlocal(self, k1, k2, k3): # This is the Ftilde in the integral. To be multiplied by fnl_local
        """Local shape function of the primordial bispectrum, scale invariant (P_Phi ~ k^-3)."""
        return 2 * (k1**(-3) * k2**(-3) + k2**(-3) * k3**(-3) + k3**(-3) * k1**(-3))
    
    def Fteq(self, k1, k2, k3): # This is the Ftilde in the integral. To be multiplied by fnl_eq
        """Equilateral shape function of the primordial bispectrum."""
        return 6 * (- k1**(-3) * k2**(-3) - k2**(-3) * k3**(-3) - k3**(-3) * k1**(-3)
                    - 2 * k1**(-2) * k2**(-2) * k3**(-2)
                    + k1**(-1) * k2**(-2) * k3**(-3) + k2**(-1) * k1**(-2) * k3**(-3)
                    + k2**(-1) * k3**(-2) * k1**(-3) + k3**(-1) * k2**(-2) * k1**(-3)
                    + k3**(-1) * k1**(-2) * k2**(-3) + k1**(-1) * k3**(-2) * k2**(-3))
    
    def Ftor(self, k1, k2, k3):
        """Orthogonal shape function of the primordial bispectrum (parameter ``p`` = 8.52)."""
        Delta = (- k1 + k2 + k3) * (k1 - k2 + k3) * (k1 + k2 - k3)
        Gamma = (2./3.) * (k1 * k2 + k2 * k3 + k3 * k1) - (1./3.) * (k1**2 + k2**2 + k3**2)
        return 6 * ( (1+self.p) * Delta / (k1**3 * k2**3 * k3**3) - self.p * Gamma**3 / (k1**4 * k2**4 * k3**4))
        
    def phit(self, k):
        """Scale-dependent bias factor ``wbeta (k/km)^beta / alpha(k)`` multiplying fNL."""
        return self.wbeta * (k / self.co.km)**self.beta / self.alphain(k)  
    
    def W123(self, k1, k2, k3):
        """`W` with k3 as first argument: times P(k1) P(k2), the primordial (linearly evolved) bispectrum."""
        return self.W(k3, k1, k2)

    def W(self, k1, k2, k3, ns=0.96):
        """Primordial bispectrum alpha1 alpha2 alpha3 B_Phi divided by P(k2) P(k3), for a scale-invariant P_Phi (``ns`` is unused)."""
        res = self.Ft(k1, k2, k3) * k2**3 * k3**3 * self.alphain(k1) / (self.alphain(k2) * self.alphain(k3))
        # pns = 3-(ns-1)
        # res = self.Ft(k1**(pns/3.), k2**(pns/3.), k3**(pns/3.)) * k2**pns * k3**pns * self.alphain(k1) / (self.alphain(k2) * self.alphain(k3))
        return res 

    def P11fnl(self): return self.iP11fnl(self.co.k) # this is the contribution for pk

    def getB211_integrand(self, q1, q2, q3, mu1, mu2, mu3, phit1, phit2, phit3, W123, W231, W312, P1, P2, P3, multipole_mu=None, weights=None):
        """Tree-level fNL bispectrum rows per multipole of ``co.bk_multipole``, (Nl, 20, ...), summed over the three permutations.

        ``multipole_mu`` are the cosines entering the multipole weights (default ``(mu1, mu2, mu3)``); with ``weights``
        (angular quadrature on (Ntri, n_mu, n_phi)), the orientations are integrated on the fly: (Nl, 20, Ntri).
        """
        if multipole_mu is None: multipole_mu = (mu1, mu2, mu3)
        factors = array([getB211_integrand_multipole_factor(*multipole_mu, **bk_mult_dict) for bk_mult_dict in self.co.bk_multipole])
        res = (setM211fnl_p123(q1, q2, q3, mu1, mu2, phit1, phit2, W123) * P1 * P2
            + setM211fnl_p123(q2, q3, q1, mu2, mu3, phit2, phit3, W231) * P2 * P3
            + setM211fnl_p123(q3, q1, q2, mu3, mu1, phit3, phit1, W312) * P3 * P1
        )
        if weights is None: return einsum('l...,b...->lb...', factors, res)
        return einsum('ltmp,btmp->lbt', factors * weights, res) # angular quadrature (mu, phi) contracted on the fly
    
    def setBiasfnlNonlocal_from_collapse(self, bias):
        """Set ``b1fnl_<shape>`` and ``b2fnl_<shape>`` in ``bias`` from ``Bb1`` and ``Bb5`` by the spherical-collapse (universal mass function) relations."""
        b1, b5 = bias["Bb1"], bias["Bb5"]
        bias["b1fnl_%s"%self.fnl_shape] = 1/self.wbeta * 2 * self.delta_crit * (b1 - 1) 
        bias["b2fnl_%s"%self.fnl_shape] = 1/self.wbeta * 2 * (self.delta_crit * (2.*b5 + (13./21.) * (b1 - 1.)) - (b1 - 1.)) 
        return
        
    def setBiasfnl(self, bias, bisp, idx_fnl_shape=0):
        """fNL tree-level bispectrum (Nl, Ntri): ``bisp.B211fnl`` for this shape contracted with the bias coefficients, times ``fnl_<shape>``."""
        fnl, f1, b1, b2, b5 = bias["fnl_%s"%self.fnl_shape], self.f, bias["Bb1"], bias["Bb2"], bias["Bb5"] 
        # b1fnl and b2fnl are the nonlocal biases multiplying fnl phi (sometimes called b_phi and b_phi,delta in the literature)
        b1fnl, b2fnl = bias["b1fnl_%s"%self.fnl_shape], bias["b2fnl_%s"%self.fnl_shape] 
        bang = 0. * b1fnl 
        bvec = fnl * array([b1**3, b1**2*b1fnl, b1**2*b2fnl, b1**2*bang, b1*b2*b1fnl, b1*b5*b1fnl, b1**2*f1, b1**2*f1*b1fnl, b1*f1*b1fnl, b1*b2fnl*f1, b1*bang*f1, b2*f1*b1fnl, b5*f1*b1fnl, b1*f1**2, b1*f1**2*b1fnl, f1**2*b1fnl, b2fnl*f1**2, bang*f1**2, f1**3, f1**3*b1fnl])
        res = einsum('b,lbk->lk', bvec, bisp.B211fnl[:, idx_fnl_shape])
        return res
