from pybird.module import *
from fftlog.fftlog import FFTLog
from fftlog.sbt import MPC
from fftlog.utils import CoefWindow
from pybird.common import co

class FourierTransform(object):
    """FFTLog spherical-Bessel transforms of multipoles between configuration space (Cf, on `co.s`) and Fourier space (Ps, on `co.k`).

    Cf -> Ps: `fft` (NFFT points, s in [0.1, 1e4] Mpc/h, bias -1.6); Ps -> Cf: `fftPs2Cf` (k in [1e-3, 1e5] h/Mpc, bias 0.01), evaluated at `s` (default `co.s`).
    """

    def __init__(self, s=None, NFFT=512, co=co):

        self.co = co
        
        self.fftsettings = dict(Nmax=NFFT, xmin=.1, xmax=10000., bias=-1.6)
        self.fft = FFTLog(**self.fftsettings)
        self.setM()
        self.setkPow()

        self.fftPs2Cfsettings = dict(Nmax=NFFT, xmin=1.e-3, xmax=1.e5, bias=.01) 
        #self.fftPs2Cfsettings = dict(Nmax=NFFT, xmin=1.5e-3, xmax=100., bias=-.6)
        self.fftPs2Cf = FFTLog(**self.fftPs2Cfsettings)
        self.setMPs2Cf()
        self.setsPow(s=s)

    def setkPow(self):
        """k^(-Pow-3) factors of the Cf -> Ps transform, (NFFT, Nk)"""
        self.kPow = exp(einsum('n,s->ns', -self.fft.Pow - 3., log(self.co.k))) 

    def setM(self):
        """Cf -> Ps kernels 8 pi^3 (-i)^ell M_ell per multipole ell = 0, 2, ..., (Nl, NFFT)"""
        self.M = empty(shape=(self.co.Nl, self.fft.Pow.shape[0]), dtype='complex')
        for l in range(self.co.Nl): self.M[l] = 8.*pi**3 * (-1j)**(2*l) * MPC(2 * l, -0.5 * self.fft.Pow)

    def FT_Cf2Ps(self, Cf, l=0, window=None):
        """Power-spectrum multipole ell = 2l on `co.k` from the correlation-function one on `co.s`"""
        Coef = self.fft.Coef(self.co.s, Cf, extrap='padding', window=window)
        CoefkPow = einsum('n,nk->nk', Coef, self.kPow)
        return real(einsum('nk,n->k', CoefkPow, self.M[l]))

    def Cf2Ps(self, bird):
        """Fill bird.P11l, Pctl, Ploopl from C11l, Cctl, Cloopl in place"""
        for l in range(self.co.Nl):
            for i in range(self.co.N11): bird.P11l[l,i] = self.FT_Cf2Ps(bird.C11l[l,i], l)
            for i in range(self.co.Nct): bird.Pctl[l,i] = self.FT_Cf2Ps(bird.Cctl[l,i], l)
            for i in range(self.co.Nloop): bird.Ploopl[l,i] = self.FT_Cf2Ps(bird.Cloopl[l,i], l)

    def setsPow(self, s=None):
        """s^(-Pow-3) factors of the Ps -> Cf transform at `s` (default `co.s`), (NFFT, Ns)"""
        if s is None: ss = self.co.s
        else: ss = s 
        self.sPow = exp(einsum('n,s->ns', -self.fftPs2Cf.Pow - 3., log(ss))) 

    def setMPs2Cf(self):
        """Ps -> Cf kernels i^ell M_ell per multipole ell = 0, 2, ..., (Nl, NFFT)"""
        self.MPs2Cf = empty(shape=(self.co.Nl, self.fftPs2Cf.Pow.shape[0]), dtype='complex')
        for l in range(self.co.Nl): self.MPs2Cf[l] = 1j**(2*l) * MPC(2*l, -0.5*self.fftPs2Cf.Pow)

    def FT_Ps2Cf(self, Ps, k=None, l=0, window=None):
        """Correlation-function multipole ell = 2l from the power-spectrum one on `k` (default `co.k`)"""
        if k is None: kk = self.co.k
        else: kk = k
        Coef = self.fftPs2Cf.Coef(kk, Ps, extrap='padding', window=window)
        CoefsPow = einsum('n,ns->ns', Coef, self.sPow)
        return real(einsum('ns,n->s', CoefsPow, self.MPs2Cf[l]))

    def Ps2Cf(self, bird):
        """Fill bird.C11l, Cctl, Cloopl from P11l, Pctl, Ploopl in place"""
        for l in range(self.co.Nl):
            for i in range(self.co.N11): bird.C11l[l,i] = self.FT_Ps2Cf(bird.P11l[l,i], l)
            for i in range(self.co.Nct): bird.Cctl[l,i] = self.FT_Ps2Cf(bird.Pctl[l,i], l)
            for i in range(self.co.Nloop): bird.Cloopl[l,i] = self.FT_Ps2Cf(bird.Ploopl[l,i], l)

