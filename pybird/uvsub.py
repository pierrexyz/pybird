from pybird.module import *
from pybird.common import co

def pad_along_axis(array, target_length, axis=0):
    """Zero-pad ``array`` at the end of ``axis`` up to ``target_length`` (returned unchanged if already as long)."""
    pad_size = target_length - array.shape[axis]
    if pad_size <= 0: return array
    npad = [(0, 0)] * array.ndim
    npad[axis] = (0, pad_size)
    return pad(array, pad_width=npad, mode='constant', constant_values=0)

class UVSub(object):
    """Finite-cutoff O(k^2) UV matching of the one-loop power spectrum (option ``with_uvmatch_k2``).

    The UV tail of the loop integrals above ``renorm_cutoff`` (h/Mpc; 0: the whole range of the FFTLog), whose effect is
    local, ``k^2 P11`` in P13 and ``k^2`` in P22, is reconstructed from the FFTLog decomposition of P_lin and subtracted from
    the dimensional-regularisation result. ``uv13``, ``uv22`` are its coefficients per loop piece; ``qUV`` the q grid of the tail.
    """

    def __init__(self, nl, renorm_cutoff=0., co=co):
        """Set the UV coefficients for the loop basis of ``co``; ``nl`` is the `NonLinear` engine, whose FFTLog is reused."""
        self.co = co
        self.fft = nl.fft
        self.renorm_cutoff = renorm_cutoff
        qmin = max(renorm_cutoff, float(self.fft.x[0]))
        qmax = max(float(self.fft.x[-1]), 100. * qmin)
        self.qUV = geomspace(qmin, qmax, 2048)

        if self.co.exact_time:
            self.uv13 = array([1/105., -64/315., 2/105., -64/315., 1/105., 8/5., 16/5., 8/5., 8/5., -16/15., 32/15., -16/15., 8/15., -64/15., -64/15.,
                -2/3., -1/3., -4/3., -2/3., -2/3., -1/3.]) # on this line corresponds the finite contributions with power-law integrand in q set to 0 by dim. reg. 
            self.uv22 = array([-2/3., 10/7., 2/3., -16/21., -16/21., 0., -2/3., 2/3., 2/3., 2., -2., -2., 0., 0., 2/3., 0., -2/3., 0., -2/3., 0., 0., 0., 0., 0., 0., 0., 0., 0., -8/3., 8/3., 8/3., 0., 0., 0., 0., 0.])
        
        else:
            self.uv13 = array([1/105., -64/315., 2/105., -62/105., -64/315., -16/35., -44/105., -3/5., -16/35., -46/105., 
                -1/3., -2/3., -1/3.]) # on this line corresponds the finite contributions with power-law integrand in q set to 0 by dim. reg. 
            self.uv22 = array([-2/3., 10/7., 2/3., -16/21., -16/21., 0., -2/3., 2/3., 2/3., 6/7., -6/7., -6/7., 0., 0., 2/3., 0., -2/3., 0., -2/3., 0., 0., 0., 0., 0., 0., 0., 0., 0.])

            self.ir13 = array([-1., 0., -2., -2., 0., 0., -4., -1., 0., -2., 
                  -1., -2., -1.]) # on this line corresponds the finite contributions with power-law integrand in q set to 0 by dim. reg. 
            self.ir22 = array([1., 0., 0., 0., 0., 0., 2., 0., 0., 2., 0., 0., 1., 0., 0., 4., 0., 0., 0., 0., 1., 2., 0., 0., 2., 0., 1., 0.])
            # self.ir13 = array([0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
            #    -1., -2., -1.])
    
    def UVPsCf(self, bird):
        """Subtract the UV tail from ``bird.P13`` (padded back to N13 pieces), ``bird.P22`` and ``bird.C13l`` (the correlation function is only used by the IR resummation)."""
        coef = self.fft.Coef(bird.kin, bird.Pin)
        qPow = exp(einsum('n,q->nq', self.fft.Pow, log(self.qUV)))
        pq = real(einsum('n,nq->q', coef, qPow))
        self.sigmavv = (2*pi**2)**-1 * trapz(pq, x=self.qUV)
        self.sigmavvdd = (2*pi**2)**-1 * trapz(pq**2, x=self.qUV)

        # we pad as the Nonlinear class replace bird.P13 = P13_FFTLog that has shape 10 = 13 - 3 as some of 13-pieces as pure power law were set to 0 by dim. reg. 
        if bird.P13.shape[0] != self.co.N13: bird.P13 = pad_along_axis(bird.P13, self.co.N13, axis=0) # back to shape (13, Nk)
        bird.P13 -= self.sigmavv * einsum('n,k->nk', self.uv13, self.co.k**2 * bird.P11) 
        bird.P22 -= self.sigmavvdd * einsum('n,k->nk', self.uv22, self.co.k**2)

        # as the correlation function used only for resummation, we also add something; note that we don't add anything to 22 since the Fourier transform of a power law is just a delta
        if bird.C13l.shape[1] != self.co.N13: bird.C13l = pad_along_axis(bird.C13l, self.co.N13, axis=1)
        bird.C13l -= self.sigmavv * einsum('n,lk->lnk', self.uv13, bird.Cct)
