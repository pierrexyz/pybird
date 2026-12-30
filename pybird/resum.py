from pybird.module import *
# from pybird.fftlog import FFTLog, MPC, CoefWindow
from fftlog.fftlog import FFTLog
from fftlog.utils import CoefWindow
from fftlog.sbt import MPC
from pybird.common import co
from pybird.resumfactor import Qa, Qawithhex, Qawithhex20
from functools import lru_cache

@lru_cache
def Q_coefficients(NIR, Nl, Nn):
    """Polynomial coefficients in f, (2, Nl, Nl, Nn, deg + 1), of the bulk coefficients ``Q^{ll'}_{||N-j}(n, f)``, from their closed forms in `pybird.resumfactor` (cached)."""
    from numpy.polynomial import Polynomial
    Q_, x = {8: Qa, 16: Qawithhex, 20: Qawithhex20}[NIR], Polynomial([0., 1.])
    coef = lambda q: q.coef if isinstance(q, Polynomial) else np.array([float(q)])
    C = [[[[coef(Q_[1 - a][2 * l][2 * lpr][u](x)) for u in range(Nn)] for lpr in range(Nl)] for l in range(Nl)] for a in range(2)]
    deg = max(len(c) for a in C for l in a for lp in l for c in lp)
    return np.array([[[[np.pad(c, (0, deg - len(c))) for c in lp] for lp in l] for l in a] for a in C])

class Resum(object):
    """IR resummation of the power spectrum (and correlation function) multipoles, 2003.07956.

    The IR corrections are spherical Bessel transforms of the correlation function pieces times powers of the IR filters
    X and Y (eq. (8) of 2003.07956), added for k >= 0.02 h/Mpc (``kr``). Two schemes (``co.optiresum``):

    - full resummation (default): the transforms act on the full correlation function, on ``sr = co.s``;
    - optimised resummation: only on the BAO peak, 70 < s < 190 Mpc/h (``sr = sbao``), after subtracting the broadband
      interpolated linearly in s^2 xi across it (`extractBAO`). Faster.

    Key attributes: ``LambdaIR`` (h/Mpc), the Gaussian cutoff of the IR filters; ``Qcoef``, the bulk coefficients
    as polynomials in f (`Q_coefficients`); ``dampPs`` (3, Nk) and ``dampCf`` (Ns), the windows of `Ps2Cf`: the power
    spectrum is tapered to zero at k = 0.6, 0.5, 0.4 h/Mpc (l = 0, 2, 4), the correlation function vanishes below s = 70 Mpc/h.
    """

    def __init__(self, LambdaIR=.1, NFFT=192, fft=False, co=co):
        """Set up the FFTLog engines and matrices of the IR filters, the IR corrections and the P to xi transforms.

        ``LambdaIR``: cutoff in h/Mpc of the IR filters, which integrate ``P_lin(k) exp(-k^2/LambdaIR^2) / k^2``
        (0.1 for the Correlator, full and optimised resummation; `BAOFilters` uses 1). ``NFFT``: points of the
        IR-correction FFTLog. ``fft``: spherical Bessel transforms by FFT, O(NFFT log NFFT), instead of the O(NFFT Nk) sum.
        The NNLO (``Pnnlol``) and fNL (``Pfnll``) templates are not resummed, by design.
        """

        self.co = co
        self.LambdaIR = LambdaIR

        self.is_fft = fft # spherical bessel transform using O(NFFT logNFFT)-FFT instead of O(NFFT x Nk)-sum; not neccessarily faster because of the large-dimension arrays involved here

        if self.co.optiresum:
            self.sLow = 70.
            self.sHigh = 190.
            self.idlow = where(self.co.s > self.sLow)[0][0]
            self.idhigh = where(self.co.s > self.sHigh)[0][0]
            self.sbao = self.co.s[self.idlow:self.idhigh]
            self.snobao = concatenate([self.co.s[:self.idlow], self.co.s[self.idhigh:]])
            self.sr = self.sbao
        else:
            self.sr = self.co.s

        self.klow = 0.02
        self.kr = self.co.k[self.klow <= self.co.k]
        self.Nkr = self.kr.shape[0]
        self.Nlow = where(self.klow <= self.co.k)[0][0]
        k2pi = array([self.kr**(2*(p+1)) for p in range(self.co.NIR)])
        self.k2p = concatenate((k2pi, k2pi))

        self.fftsettings = dict(Nmax=NFFT, xmin=.1, xmax=10000., bias=-0.6, window=0.2)
        self.fft = FFTLog(**self.fftsettings)
        self.setM()
        self.Qcoef = array(Q_coefficients(self.co.NIR, self.co.Nl, self.co.Nn))
        self.setkPow()

        self.Xfftsettings = dict(Nmax=32, xmin=1.5e-5, xmax=10., bias=-2.6, window=0.2)
        self.Xfft = FFTLog(**self.Xfftsettings)
        self.setXM()
        self.setXsPow()

        self.Cfftsettings = dict(Nmax=256, xmin=1.e-3, xmax=10., bias=-0.6, window=0.2)
        self.Cfft = FFTLog(**self.Cfftsettings)
        self.setMl()
        self.setsPow()

        ### Numerical safety cuts
        Nkl0, Nkl2, Nkl4 = self.co.k[self.co.k < 0.6].shape[0], self.co.k[self.co.k < 0.5].shape[0], self.co.k[self.co.k < 0.4].shape[0]
        self.dampPs = array([
            pad(CoefWindow(Nkl0, window=.25, left=False, right=True), (0,self.co.Nk-Nkl0), mode='constant'),
            pad(CoefWindow(Nkl2, window=.25, left=False, right=True), (0,self.co.Nk-Nkl2), mode='constant'),
            pad(CoefWindow(Nkl4, window=.25, left=False, right=True), (0,self.co.Nk-Nkl4), mode='constant')
            ])

        self.scut = self.co.s[self.co.s < 70.] 
        self.dampCf = pad(CoefWindow(self.co.Ns-len(self.scut), window=.25, left=True, right=True), (len(self.scut),0), mode='constant')

        self.sign_ellp = array([real((-1j)**(2*l)) for l in range(self.co.Nl)]) # for eq. (8) of 2003.07956

        ### To speed-up matrix multiplication:
        def create_einsum_path(N):
            fake_cf = zeros(shape=(N, self.co.Nl, self.sr.shape[0]))
            fake_XpYp = zeros(shape=(2*self.co.NIR, self.sr.shape[0]))
            optipath_cf = einsum_path('l,jls->jls', self.sign_ellp, fake_cf, optimize='optimal')[0]
            optipath_XpYpC = einsum_path('ns,jls->jlns', fake_XpYp, fake_cf, optimize='optimal')[0]
            fake_XpYpC = einsum('ns,jls->jlns', fake_XpYp, fake_cf, optimize=optipath_XpYpC)
            if self.is_fft:
                u_m = self.fft.Coef(self.sr, fake_XpYpC, to_sum=False, extrap='padding')
                optipath_IRPs = einsum_path('...m,lm->...lm', u_m, self.M, optimize='optimal')[0]
                fake_IRPs = real(self.fft.sbt(self.sr, fake_XpYpC, y=self.kr, kernel=self.M, sum_ell=False, einsum_optimize=optipath_IRPs, extrap='padding')) 
            else: 
                Coef = self.fft.Coef(self.sr, fake_XpYpC, extrap='padding')
                optipath_IRPs = einsum_path('jlnm,mk,am->jlnak', Coef, self.kPow, self.M, optimize='optimal')[0]
                fake_IRPs = einsum('jlnm,mk,am->jlnak', Coef, self.kPow, self.M, optimize=optipath_IRPs)
            optipath_k2IRPs = einsum_path('nk,jlnak->jlnak', self.k2p, fake_IRPs, optimize='optimal')[0]
            return optipath_cf, optipath_XpYpC, optipath_IRPs, optipath_k2IRPs

        self.optipath_cf, self.optipath_XpYpC, self.optipath_IRPs, self._optipath_k2IRPs = create_einsum_path(2) # with_bias = True
        self._optipath_cf, self._optipath_XpYpC, self._optipath_IRPs, self._optipath_k2IRPs = create_einsum_path(14) # with_bias = False

    def setXsPow(self):
        """ Compute ``XsPow`` (Nfft, Nsr): ``sr`` to the powers -Pow - 3 of the IR-filter FFTLog. """
        self.XsPow = exp(einsum('n,s->ns', -self.Xfft.Pow - 3., log(self.sr)))

    def setXM(self):
        """ Compute the transform matrices ``XM`` (2, Nfft) of the IR filters (l = 0, 2). """
        # self.XM = empty(shape=(2, self.Xfft.Pow.shape[0]), dtype='complex')
        # for l in range(2): self.XM[l] = MPC(2 * l, -0.5 * self.Xfft.Pow)
        self.XM = array([MPC(2 * l, -0.5 * self.Xfft.Pow) for l in range(2)])

    def IRFilters(self, bird=None, kk=None, pk_lin=None, G1=None, soffset=1., LambdaIR=None, RescaleIR=1.):
        """ IR filters X and Y on ``sr`` (eqs. (6, 7) of 2003.07956), from ``bird`` or from (``kk``, ``pk_lin``, ``G1``).

        With exact time and quintessence the input P_lin is multiplied by G1^2; X0 is measured from its value at
        s = ``soffset`` (Mpc/h); ``RescaleIR`` rescales X.
        """
        if LambdaIR is None: LambdaIR = self.LambdaIR
        if bird is not None: kin, Pin, G1 = bird.kin, 1.*bird.Pin, bird.G1
        else: kin, Pin = kk, 1.*pk_lin # G1 passed explicitly (bispectrum BAO filters)
        if self.co.exact_time and self.co.quintessence: Pin *= G1**2
        Coef = self.Xfft.Coef(kin, Pin * exp(-kin**2 / LambdaIR**2) / kin**2, extrap='padding')
        CoefsPow = einsum('n,ns->ns', Coef, self.XsPow)
        X02 = real(einsum('ns,ln->ls', CoefsPow, self.XM))
        X0offset = real(einsum('n,n->', einsum('n,n->n', Coef, soffset**(-self.Xfft.Pow - 3.)), self.XM[0]))
        if is_jax: X02 = X02.at[0].set(X0offset - X02[0])
        else: X02[0] = X0offset - X02[0]
        # if self.co.nonequaltime:
        #     X = RescaleIR * 2/3. * bird.D1*bird.D2/bird.D**2 * (X02[0] - X02[1]) + 1/3. * (bird.D1-bird.D2)**2/bird.D**2 * X0offset
        #     Y = 2. * bird.D1*bird.D2/bird.D**2 * X02[1]
        # else:
        X = RescaleIR * 2. / 3. * (X02[0] - X02[1])
        Y = 2. * X02[1]
        return X, Y
    
    def BAOFilters(self, kk, pk_lin, G1=None, l_bao=108.1):
        """ BAO damping (Sigma^2, delta Sigma^2) for the bispectrum: X and Y with LambdaIR = 1 at the node of ``sr`` nearest to ``l_bao`` (Mpc/h; ``sr`` depends on optiresum). """
        X0, X2 = self.IRFilters(kk=kk, pk_lin=pk_lin, G1=G1, LambdaIR=1.); i = int(np.argmin(np.abs(np.asarray(self.sr) - l_bao)))
        Sigma2, deltaSigma2 = .5 * (X0[i] + X2[i]), .5 * X2[i] # X, Y of eqs. (6,7) in 2003.07956: Sigma^2 = int P (1 - j0 + 2 j2) / 6pi^2 (1804.05080), delta Sigma^2 = int P j2 / 2pi^2
        return Sigma2, deltaSigma2

    def setkPow(self):
        """ Compute ``kPow`` (Nfft, Nkr): ``kr`` to the powers -Pow - 3 of the IR-correction FFTLog. """
        self.kPow = exp(einsum('n,s->ns', -self.fft.Pow - 3., log(self.kr)))

    def setM(self, Nl=3):
        """ Compute the transform matrices ``M`` (Nl, Nfft) of the IR corrections, spherical Bessel j_0, j_2, j_4 (times 8 pi^3). """
        # self.M = empty(shape=(Nl, self.fft.Pow.shape[0]), dtype='complex')
        # for l in range(Nl): self.M[l] = 8.*pi**3 * MPC(2 * l, -0.5 * self.fft.Pow)
        self.M = array([8.*pi**3 * MPC(2 * l, -0.5 * self.fft.Pow) for l in range(Nl)])
        

    def IRn(self, XpYpC):
        """ Spherical Bessel transform (Na, Nkr) of one IR-correction integrand ``XpYpC`` (powers of X, Y times xi) on ``sr``. """
        Coef = self.fft.Coef(self.sr, XpYpC, extrap='padding')
        CoefkPow = einsum('n,nk->nk', Coef, self.kPow)
        return real(einsum('nk,ln->lk', CoefkPow, self.M[:self.co.Na]))

    def extractBAO(self, cf):
        """ Return ``cf`` (full resummation), or its BAO peak on ``sbao`` with the broadband subtracted (optiresum). """
        if self.co.optiresum:
            cfnobao = concatenate([cf[..., :self.idlow], cf[..., self.idhigh:]], axis=-1)
            nobao = interp1d(self.snobao, self.snobao**2 * cfnobao, kind='linear', axis=-1)(self.sbao) * self.sbao**-2
            bao = cf[..., self.idlow:self.idhigh] - nobao
            return bao
        else:
            return cf

    def setXpYp(self, bird):
        """ Powers of the IR filters, (2 NIR, Nsr): X^(p+1) then Y X^p, p = 0, ..., NIR - 1. """
        X, Y = self.IRFilters(bird)
        Xp = X ** np.arange(self.co.NIR)[:, None] # X^p, p = 0, ..., NIR - 1
        return concatenate((X * Xp, Y * Xp)) # (X^(p+1), Y X^p)

    def makeQ(self, f):
        """ Bulk coefficients ``Q^{ll'}_{||N-j}(n, f)``, (2, Nl, Nl, Nn), at growth rate f. """
        # Q = empty(shape=(2, self.co.Nl, self.co.Nl, self.co.Nn))
        # for a in range(2):
        #     for l in range(self.co.Nl):
        #         for lpr in range(self.co.Nl):
        #             for u in range(self.co.Nn):
        #                 if self.co.NIR == 8: Q[a][l][lpr][u] = Qa[1 - a][2 * l][2 * lpr][u](f)
        #                 elif self.co.NIR == 16: Q[a][l][lpr][u] = Qawithhex[1 - a][2 * l][2 * lpr][u](f)
        #                 elif self.co.NIR == 20: Q[a][l][lpr][u] = Qawithhex20[1 - a][2 * l][2 * lpr][u](f)
        # return Q
        return einsum('alpud,d->alpu', self.Qcoef, f ** np.arange(self.Qcoef.shape[-1])) # polynomials in f, coefficients from Q_coefficients

    def setMl(self):
        """ Compute the power spectrum to correlation function transform matrices ``Ml`` (Nl, Nfft). """
        # self.Ml = empty(shape=(self.co.Nl, self.Cfft.Pow.shape[0]), dtype='complex')
        # for l in range(self.co.Nl):
        #     self.Ml[l] = 1j**(2*l) * MPC(2 * l, -0.5 * self.Cfft.Pow)
        self.Ml = array([(-1j)**(2*l) * MPC(2 * l, -0.5 * self.Cfft.Pow) for l in range(self.co.Nl)])

    def setsPow(self):
        """ Compute ``sPow`` (Nfft, Ns): ``co.s`` to the powers -Pow - 3 of the P to xi FFTLog. """
        self.sPow = exp(einsum('n,s->ns', -self.Cfft.Pow - 3., log(self.co.s)))

    def Ps2Cf(self, P, contractions=['lik,lk->lik','lin,ns,ln->lis']):
        """ Correlation function multipoles on ``co.s`` of the power spectrum multipoles ``P`` on ``co.k``, tapered by ``dampPs`` and ``dampCf``; ``contractions`` adapts the einsum strings to the shape of ``P``. """
        Coef = self.Cfft.Coef(self.co.k, einsum(contractions[0], P, self.dampPs[:self.co.Nl]), extrap='padding')
        return real(einsum(contractions[1], Coef, self.sPow, self.Ml)) * self.dampCf

    def IRCf(self, bird):
        """ Set the IR corrections in configuration space (``bird.fullIRCf``, or ``fullIRCf11``, ``fullIRCfct``, ``fullIRCfloop``), transforms of the Fourier-space ones. """
        # see bird.setIRPs() for shapes
        if bird.with_bias: bird.fullIRCf = self.Ps2Cf(bird.fullIRPs, contractions=['alk,lk->alk','aln,ns,ln->als'])
        else: 
            bird.fullIRCf11 = self.Ps2Cf(bird.fullIRPs11)
            bird.fullIRCfct = self.Ps2Cf(bird.fullIRPsct)
            bird.fullIRCfloop = self.Ps2Cf(bird.fullIRPsloop)

    def PsCf(self, bird, makeIR=True, makeQ=True, setIR=True, setPs=True, setCf=True):
        """IR-resum the power spectrum (`Ps`) and, if ``setCf``, the correlation function of ``bird``; the flags skip steps."""

        self.Ps(bird, makeIR=makeIR, makeQ=makeQ, setIR=setIR, setPs=setPs)
        if setCf:
            self.IRCf(bird)
            bird.setresumCf()

    def Ps(self, bird, makeIR=True, makeQ=True, setIR=True, setPs=True):
        """IR-resum the power spectrum of ``bird``: IR corrections (``makeIR``), bulk coefficients ``bird.Q`` (``makeQ``), then ``bird.setIRPs`` (``setIR``) and ``bird.setresumPs`` (``setPs``)."""

        if makeIR: self.IRPs(bird)
        if makeQ: bird.Q = self.makeQ(bird.f) #can edit Q here 
        if setIR: bird.setIRPs()
        if setPs: bird.setresumPs()

    def getIRPs(self, cf, XpYp, optipath_cf=False, optipath_XpYpC=False, optipath_IRPs=False, optipath_k2IRPs=False):
        """ IR corrections (Nj, Nl, Nn, Nk) of the correlation function pieces ``cf`` (Nj, Nl, Ns), zero below k = 0.02 h/Mpc. """
        # for notation, see eq. (8) of 2003.07956
        cf = einsum('l,jls->jls', self.sign_ellp, self.extractBAO(cf), optimize=optipath_cf)
        XpYpC = einsum('ns,jls->jlns', XpYp, cf, optimize=optipath_XpYpC) #j: (0: lin, 1: loop); l': multipoles; n: IR-exp; s: distance seperation
        if self.is_fft:
            IRPs = real(self.fft.sbt(self.sr, XpYpC, y=self.kr, kernel=self.M, sum_ell=False, einsum_optimize=optipath_IRPs, extrap='padding')) 
        else:
            Coef = self.fft.Coef(self.sr, XpYpC, extrap='padding')
            IRPs = real(einsum('jlnm,mk,am->jlnak', Coef, self.kPow, self.M, optimize=optipath_IRPs)) # a: order of spherical-bessel j_a
        IRPs = einsum('nk,jlnak->jlnak', self.k2p, IRPs, optimize=optipath_k2IRPs)
        ### IRPs = real(einsum('nk,jlnm,mk,am->jlnak', self.k2p, Coef, self.kPow, self.M, optimize=optipath_IRPs)) 
        IRPs = IRPs.reshape(IRPs.shape[0], IRPs.shape[1], IRPs.shape[2] * IRPs.shape[3], IRPs.shape[4])
        IRPs = pad(IRPs, ((0,0), (0,0), (0,0), (self.Nlow,0)), mode='constant', constant_values=0)
        return IRPs


    def IRPs(self, bird):
        """ Compute the IR corrections in Fourier space: ``bird.IRPs`` (with bias), or ``bird.IRPs11``, ``IRPsct`` (Nl, Nn, Nk) and ``IRPsloop`` (Nl, Nloop, Nn, Nk). """

        XpYp = self.setXpYp(bird)

        if bird.with_bias:
            bird.IRPs = self.getIRPs(bird.Cf[:2], XpYp, optipath_cf=self.optipath_cf, optipath_XpYpC=self.optipath_XpYpC, optipath_IRPs=self.optipath_IRPs, optipath_k2IRPs=self._optipath_k2IRPs)
        else:
            IRPs = self.getIRPs(concatenate((array([bird.C11]), array([bird.Cct]), swapaxes(bird.Cloopl, axis1=0, axis2=1)), axis=0), XpYp, 
                optipath_cf=self._optipath_cf, optipath_XpYpC=self._optipath_XpYpC, optipath_IRPs=self._optipath_IRPs, optipath_k2IRPs=self._optipath_k2IRPs)
            bird.IRPs11, bird.IRPsct, bird.IRPsloop = IRPs[0], IRPs[1], swapaxes(IRPs[2:], axis1=0, axis2=1)
