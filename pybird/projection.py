from pybird.module import *
from pybird.common import co
from pybird.fourier import FourierTransform
from pybird.utils import gauss_lobatto_interval, gauss_legendre_interval
from pybird._binning import binning_spec, pk_window, quadrature_matrix

def cH(Om, a):
    """ a E(a) = a H(a)/H0 in flat LCDM without radiation (growth-rate auxiliary function). """
    return sqrt(Om / a + a**2 * (1 - Om))

def DgN(Om, a):
    """ Linear growth factor D(a) in flat LCDM, normalised to a in matter domination (growth-rate auxiliary function). """
    return 5. / 2 * Om * cH(Om, a) / a * quad(lambda x: cH(Om, x)**-3, 0, a)[0]

def fN(Om, z):
    """ Linear growth rate f(z) in flat LCDM. """
    a = 1. / (1. + z)
    return (Om * (5 * a - 3 * DgN(Om, a))) / (2. * (a**3 * (1 - Om) + Om) * DgN(Om, a))

def Hubble(Om, z):
    """ E(z) = H(z)/H0 in flat LCDM without radiation (AP auxiliary function). """
    return ((Om) * (1 + z)**3. + (1 - Om))**0.5

def DA(Om, z):
    """ Angular diameter distance D_A(z) H0/c (dimensionless) in flat LCDM (AP auxiliary function). """
    r = quad(lambda x: 1. / Hubble(Om, x), 0, z)[0]
    return r / (1 + z)

def W2D(x):
    """ Fibre-collision effective window method (1609.01714): 2 J_1(x)/x, the 2D top hat in Fourier space. """
    return (2. * j1(x)) / x

def Hllp(l, lp, x):
    """ Fibre-collision effective window method: polynomial H_{l l'}(x) coupling multipole lp into l (l > lp; 0 otherwise). """
    if l == 2 and lp == 0:
        return x ** 2 - 1.
    if l == 4 and lp == 0:
        return 1.75 * x**4 - 2.5 * x**2 + 0.75
    if l == 4 and lp == 2:
        return x**4 - x**2
    if l == 6 and lp == 0:
        return 4.125 * x**6 - 7.875 * x**4 + 4.375 * x**2 - 0.625
    if l == 6 and lp == 2:
        return 2.75 * x**6 - 4.5 * x**4 + 7. / 4. * x**2
    if l == 6 and lp == 4:
        return x**6 - x**4
    else:
        return x * 0.

def fllp_IR(l, lp, k, q, Dfc):
    """ Fibre-collision effective window method: kernel f_{l l'}(k, q) for q < k (``q`` array, ``k`` scalar). """
    # IR q < k
    # q is an array, k is a scalar
    if l == lp:
        return (q / k) * W2D(q * Dfc) * (q / k)**l
    else:
        return (q / k) * W2D(q * Dfc) * (2. * l + 1.) / 2. * Hllp(max(l, lp), min(l, lp), q / k)

def fllp_UV(l, lp, k, q, Dfc):
    """ Fibre-collision effective window method: kernel f_{l l'}(k, q) for q > k (``q`` array, ``k`` scalar). """
    # UV q > k
    # q is an array, k is a scalar
    if l == lp:
        return W2D(q * Dfc) * (k / q)**l
    else:
        return W2D(q * Dfc) * (2. * l + 1.) / 2. * Hllp(max(l, lp), min(l, lp), k / q)

class Projection(object):
    """Observational effects on the power spectrum (or correlation function) templates of a `Bird`, in place.

    Applied by `Correlator.compute` in this order: redshift-bin evolution (`redshift`), Alcock-Paczynski effect and
    redshift-error smearing (`AP`), fibre collisions (`fibcolWindow`), then one of survey window (`Window`) › binning
    (`xbinning`) › interpolation to ``xout`` (`interpolate`), the truncation to the measured multipoles (`truncate`),
    and wedges (`Wedges`). Every method acts on ``bird.fullPs``/``fullCf`` (``with_bias``) or on each template.

    AP (default ``ap_GL``): ``n_GL`` Gauss-Legendre nodes ``mu_nodes`` on mu in [0, 1] (``L_ell_obs`` holds the projection
    weights); ``ap_GL=False`` is the legacy trapezoid on 10000 mu points, for benchmarking. Survey mask: ``arr_p`` and
    ``mat_kp`` (l_out, l_in, k_out, p). Binning: Gauss-Legendre ``binning_points`` and ``binning_matrix`` (Nbin, Nnodes),
    or a window matrix (``binning_window``), from `pybird._binning`.
    """
    def __init__(self, xout,
        with_ap=False, H_fid=None, D_fid=None, ap_GL=True, n_GL=4,
        with_survey_mask=False, survey_mask_arr_p=None, survey_mask_mat_kp=None,
        with_binning=False, binning=None,
        fibcol=False,
        with_wedge=0, wedge_mat_wl=None,
        with_redshift_bin=False, redshift_bin_zz=None, redshift_bin_nz=None,
        smearing=None, co=co):
        """Set up the steps requested by the flags; ``xout`` is the output k (or s) array, ``smearing`` a `RedshiftSmearing`, ``binning`` the spec read by `pybird._binning.binning_spec`."""

        self.co = co
        self.cf = self.co.with_cf
        self.xout = xout

        self.smearing = smearing # redshift-error damping D(k mu), applied on the observed (k, mu) grid of the AP step
        if with_ap or smearing is not None:
            self.H_fid, self.D_fid, = H_fid, D_fid
            if smearing is not None and not ap_GL: raise ValueError('Redshift smearing needs the Gauss-Legendre AP integration.')

            self.ap_GL = ap_GL
            if ap_GL: 
                ells = arange(0, 2*self.co.Nl, 2) # ℓ = 0, 2, ..., ell_max
                self.mu_nodes, mu_weights = gauss_legendre_interval(n_GL, a=0., b=1.) # μ ∈ [0,1]; n nodes integrate L_4² exactly only up to degree 2n − 1 in μ: P4 × 0.648 with 3 nodes, × 0.9961 with 4 (default) at q = 1, 2.9% of max|P4| at (1.03, 0.96) (0.4% with 6)
                self.L_ell_obs = 2. * mu_weights * array([(2*ell+1)/2. * legendre(ell)(self.mu_nodes) for ell in ells])  # shape (n_ell, n_mu = n_GL)
            else: 
                self.muacc = linspace(0., 1., 10000) # maximal accuracy for benchmarking 
                self.sgrid, self.musgrid = meshgrid(self.co.s, self.muacc, indexing='ij')
                self.kgrid, self.mukgrid = meshgrid(self.co.k, self.muacc, indexing='ij')
                self.arrayLegendremusgrid = array([(2*2*l+1)/2.*legendre(2*l)(self.musgrid) for l in range(self.co.Nl)])
                self.arrayLegendremukgrid = array([(2*2*l+1)/2.*legendre(2*l)(self.mukgrid) for l in range(self.co.Nl)])

        if with_survey_mask: self.arr_p, self.mat_kp = survey_mask_arr_p, survey_mask_mat_kp
        self.binning_window = False
        if with_binning and not with_survey_mask: self.loadBinning(binning_spec(binning, xout))
        if with_wedge: self.wedge_mat_wl = wedge_mat_wl

        # redshift bin evolution
        if with_redshift_bin:
            self.zz, self.nz = redshift_bin_zz, redshift_bin_nz
            mu = linspace(0, 1, 60)
            self.s, self.z1, self.mu = meshgrid(self.co.s, self.zz, mu, indexing='ij')
            self.n1 = self.mesheval1d(self.zz, self.z1, self.nz)
            self.L = array([legendre(2*l)(self.mu) for l in range(self.co.Nl)]) # Legendre to reconstruct the 3D 2pt function
            self.Lp = 2. * array([(4*l+1)/2. * legendre(2*l)(self.mu) for l in range(self.co.Nl)]) # Legendre in the integrand to get the multipoles ; factor 2 in front because mu integration goes from 0 to 1
            self.ft = FourierTransform(co=self.co)

    def get_AP_param(self, bird=None, DA=None, H=None):
        """ AP parameters (qperp, qpar) = (DA/D_fid, H_fid/H), from ``bird`` or from ``DA`` and ``H``. """
        if bird is not None: qpar, qperp = self.H_fid / bird.H, bird.DA / self.D_fid
        elif DA is not None and H is not None: qpar, qperp = self.H_fid / H, DA / self.D_fid
        return qperp, qpar
    
    def AP(self, bird=None, q=None):
        """ Apply the AP effect (and the redshift smearing) to ``bird``, at ``q`` = (qperp, qpar) if given, else from `get_AP_param`. """
        if self.ap_GL: return self._AP_GL(bird=bird, q=q)
        else: return self._AP_legacy(bird=bird, q=q)
    
    def set_AP(self, qperp, qpar, x_output=None, cf=False):
        """ Gauss-Legendre AP set-up (as in Effort.jl): (x_true (Nx, n_mu), L_ell_obs, L_ell_true (Nl, n_mu), fac_AP), with fac_AP = 1/(qperp^2 qpar) for P, 1 for the correlation function. """
        if cf: 
            s_output = x_output if x_output else self.co.s
            def _G(mu_o, qperp, qpar): return (mu_o**2 * qpar**2 + (1-mu_o**2) * qperp**2)**.5
            G = _G(self.mu_nodes, qperp, qpar)
            s_true = s_output[:, None] * G
            mu_true = self.mu_nodes * qpar / G
            L_ell_true = array([legendre(2*l)(mu_true) for l in range(self.co.Nl)]) # shape (n_ell, n_mu)
            fac_AP = 1.
            x_true = s_true
        else: 
            k_output = x_output if x_output else self.co.k
            def _k_true(k_o, mu_o, qperp, F): return k_o / qperp * (1 + mu_o**2 * (F**-2 - 1))**.5
            def _mu_true(mu_o, F): return mu_o / F / (1 + mu_o**2 * (F**-2 - 1))**.5
            F = qpar / qperp
            k_true = _k_true(k_output[:, None], self.mu_nodes[None, :], qperp, F)
            mu_true = _mu_true(self.mu_nodes, F)
            L_ell_true = array([legendre(2*l)(mu_true) for l in range(self.co.Nl)]) # shape (n_ell, n_mu)
            fac_AP = (qperp**2 * qpar)**-1
            x_true = k_true

        return x_true, self.L_ell_obs, L_ell_true, fac_AP 

    def apply_AP(self, k_input, pk_ell, k_true, L_ell_obs, L_ell_true, fac_AP, D2=None): 
        """ Observed multipoles (Nl, ..., Nk) of ``pk_ell`` (Nl, ..., Nk on ``k_input``), cubic-interpolated at ``k_true``; ``D2`` (Nk, n_mu) is the smearing damping D^2(k mu) in observed coordinates. """
        pk_interp = interp1d(k_input, pk_ell, axis=-1, kind='cubic', bounds_error=False, fill_value='extrapolate')(k_true)
        # pk_mu = einsum('l...km,lm->...km', pk_interp, L_ell_true) 
        # pk_ell_obs = fac_AP * einsum('...km,lm->l...k', pk_mu, L_ell_obs) 
        if D2 is None: return fac_AP * einsum('p...km,pm,lm->l...k', pk_interp, L_ell_true, L_ell_obs)
        return fac_AP * einsum('p...km,pm,km,lm->l...k', pk_interp, L_ell_true, D2, L_ell_obs) # redshift smearing D^2(k_obs mu_obs)
    
    def _AP_GL(self, bird=None, q=None): 
        if q is None: qperp, qpar = self.get_AP_param(bird)
        else: qperp, qpar = q

        if self.cf:
            s_true, L_ell_obs, L_ell_true, fac_AP = self.set_AP(qperp, qpar, cf=True)

            if bird.with_bias:
                bird.fullCf = self.apply_AP(self.co.s, bird.fullCf, s_true, L_ell_obs, L_ell_true, fac_AP)
            else:
                bird.C11l = self.apply_AP(self.co.s, bird.C11l, s_true, L_ell_obs, L_ell_true, fac_AP)
                bird.Cctl = self.apply_AP(self.co.s, bird.Cctl, s_true, L_ell_obs, L_ell_true, fac_AP)
                bird.Cloopl = self.apply_AP(self.co.s, bird.Cloopl, s_true, L_ell_obs, L_ell_true, fac_AP)
                if bird.with_nnlo_counterterm: bird.Cnnlol = self.apply_AP(self.co.s, bird.Cnnlol, s_true, L_ell_obs, L_ell_true, fac_AP)

        else:
            k_true, L_ell_obs, L_ell_true, fac_AP = self.set_AP(qperp, qpar, cf=False)
            D2 = self.smearing.D(self.co.k[:, None] * self.mu_nodes[None, :], bird.vsmear2)**2 if self.smearing is not None else None

            if bird.with_bias:
                bird.fullPs = self.apply_AP(self.co.k, bird.fullPs, k_true, L_ell_obs, L_ell_true, fac_AP, D2)
            else:
                bird.P11l = self.apply_AP(self.co.k, bird.P11l, k_true, L_ell_obs, L_ell_true, fac_AP, D2)
                bird.Pctl = self.apply_AP(self.co.k, bird.Pctl, k_true, L_ell_obs, L_ell_true, fac_AP, D2)
                bird.Ploopl = self.apply_AP(self.co.k, bird.Ploopl, k_true, L_ell_obs, L_ell_true, fac_AP, D2)
                if bird.with_stoch: bird.Pstl = self.apply_AP(self.co.k, bird.Pstl, k_true, L_ell_obs, L_ell_true, fac_AP, D2)
                if bird.with_nnlo_counterterm: bird.Pnnlol = self.apply_AP(self.co.k, bird.Pnnlol, k_true, L_ell_obs, L_ell_true, fac_AP, D2)
                if bird.with_fnl: bird.Pfnll = self.apply_AP(self.co.k, bird.Pfnll, k_true, L_ell_obs, L_ell_true, fac_AP, D2)
        return 
    

    def integrAP(self, k, Pk, kp, arrayLegendremup):
        """ Legacy AP mu integral (trapezoid on the dense mu grid) of the multipoles ``Pk`` interpolated at ``kp``. Credit: Jerome Gleyzes """
        if self.cf:
            mugrid = self.musgrid
            arrayLegendremugrid = self.arrayLegendremusgrid
        else:
            mugrid = self.mukgrid
            arrayLegendremugrid = self.arrayLegendremukgrid

        Pkint = interp1d(k, Pk, axis=-1, kind='cubic', bounds_error=False, fill_value='extrapolate')
        Pkmu = einsum('l...km,lkm->...km', Pkint(kp), arrayLegendremup)
        Integrandmu = einsum('...km,lkm->l...km', Pkmu, arrayLegendremugrid)

        return 2 * trapz(Integrandmu, x=mugrid, axis=-1)

    def _AP_legacy(self, bird=None, q=None):
        """ Legacy AP effect on the power spectrum or correlation function (``ap_GL=False``). Credit: Jerome Gleyzes """
        if q is None: qperp, qpar = self.get_AP_param(bird)
        else: qperp, qpar = q

        if self.cf:
            G = (self.musgrid**2 * qpar**2 + (1-self.musgrid**2) * qperp**2)**0.5
            sp = self.sgrid * G
            mup = self.musgrid * qpar / G
            arrayLegendremup = array([legendre(2*l)(mup) for l in range(self.co.Nl)])

            if bird.with_bias:
                bird.fullCf = self.integrAP(self.co.s, bird.fullCf, sp, arrayLegendremup)
            else:
                bird.C11l = self.integrAP(self.co.s, bird.C11l, sp, arrayLegendremup)
                bird.Cctl = self.integrAP(self.co.s, bird.Cctl, sp, arrayLegendremup)
                bird.Cloopl = self.integrAP(self.co.s, bird.Cloopl, sp, arrayLegendremup)
                if bird.with_nnlo_counterterm: bird.Cnnlol = self.integrAP(self.co.s, bird.Cnnlol, sp, arrayLegendremup)

        else:
            F = qpar / qperp
            kp = self.kgrid / qperp * (1 + self.mukgrid**2 * (F**-2 - 1))**0.5
            mup = self.mukgrid / F * (1 + self.mukgrid**2 * (F**-2 - 1))**-0.5
            arrayLegendremup = array([legendre(2*l)(mup) for l in range(self.co.Nl)])

            if bird.with_bias:
                bird.fullPs = 1. / (qperp**2 * qpar) * self.integrAP(self.co.k, bird.fullPs, kp, arrayLegendremup)
            else:
                bird.P11l = 1. / (qperp**2 * qpar) * self.integrAP(self.co.k, bird.P11l, kp, arrayLegendremup)
                bird.Pctl = 1. / (qperp**2 * qpar) * self.integrAP(self.co.k, bird.Pctl, kp, arrayLegendremup)
                bird.Ploopl = 1. / (qperp**2 * qpar) * self.integrAP(self.co.k, bird.Ploopl, kp, arrayLegendremup)
                if bird.with_stoch: bird.Pstl = 1. / (qperp**2 * qpar) * self.integrAP(self.co.k, bird.Pstl, kp, arrayLegendremup)
                if bird.with_nnlo_counterterm: bird.Pnnlol = 1. / (qperp**2 * qpar) * self.integrAP(self.co.k, bird.Pnnlol, kp, arrayLegendremup)

    def integrWindow(self, P):
        """ Apply the window ``mat_kp`` (l_out, l_in, k, p) to the multipoles ``P`` (l_in, ..., Nk), cubic-interpolated to ``arr_p`` (zero outside ``co.k``). """
        Pk = interp1d(self.co.k, P, axis=-1, kind='cubic', bounds_error=False, fill_value=0.)(self.arr_p)
        return einsum('alkp,l...p->a...k', self.mat_kp, Pk) # (multipole a, multipole l, k, p) , (multipole l, power spectra s, p)

    def truncate(self, bird, Nl):
        """Keep the first Nl multipoles of every template (the model may compute more than the measured ones)"""
        names = ['fullCf', 'fullPs'] if bird.with_bias else ['P11l', 'Pctl', 'Ploopl', 'Pstl', 'Pnnlol', 'Pfnll', 'C11l', 'Cctl', 'Cloopl', 'Cstl', 'Cnnlol', 'Cfnll']
        for name in names:
            if getattr(bird, name, None) is not None: setattr(bird, name, getattr(bird, name)[:Nl])

    def Window(self, bird):
        """ Apply the survey window (or the binning window) to the power spectrum templates of ``bird``. """
        if bird.with_bias:
            bird.fullPs = self.integrWindow(bird.fullPs)
        else:
            bird.P11l = self.integrWindow(bird.P11l)
            bird.Pctl = self.integrWindow(bird.Pctl)
            bird.Ploopl = self.integrWindow(bird.Ploopl)
            if bird.with_stoch: bird.Pstl = self.integrWindow(bird.Pstl)
            if bird.with_nnlo_counterterm: bird.Pnnlol = self.integrWindow(bird.Pnnlol)
            if bird.with_fnl: bird.Pfnll = self.integrWindow(bird.Pfnll)

    def dPuncorr(self, xout, fs=0.6, Dfc=0.43 / 0.6777):
        """ Uncorrelated fibre-collision contribution (3, Nx) to P_0, P_2, P_4 at ``xout``.

        ``fs``: fraction of the survey affected by fibre collisions; ``Dfc``: fibre-collision scale (default: 0.43 Mpc
        at z = 0.55, divided by 0.6777). Credit: Thomas Colas
        """
        dPunc = zeros((3, len(xout)))
        for l in [0, 2, 4]:
            dPunc[int(l / 2)] = - fs * pi * Dfc**2. * (2. * pi / xout) * (2. * l + 1.) / \
                2. * legendre(l)(0) * (1. - (xout * Dfc)**2 / 8.)
        return dPunc

    def dPcorr(self, xout, kPS, PS, many=False, ktrust=0.25, fs=0.6, Dfc=0.43 / 0.6777):
        """ Correlated fibre-collision contribution at ``xout`` of the multipoles ``PS`` (Nl, Nk), or (Nl, Nterm, Nk) with ``many``, on ``kPS``.

        The q integral runs on a log grid from min(kPS) to the UV cutoff ``ktrust``; ``fs`` and ``Dfc`` as in `dPuncorr`.
        Credit: Thomas Colas
        """
        q_ref = geomspace(min(kPS), ktrust, num=1024)
        # create log bin
        dq_ref = q_ref[1:] - q_ref[:-1]
        dq_ref = concatenate([[0], dq_ref])

        PS_interp = interp1d(kPS, PS, axis=-1, bounds_error=False, fill_value='extrapolate')(q_ref)

        if many:
            dPcorr = zeros(shape=(PS.shape[0], PS.shape[1], len(xout)))
            for j in range(PS.shape[1]):
                for l in range(self.co.Nl):
                    for lp in range(self.co.Nl):
                        for i, k in enumerate(xout):
                            if lp <= l:
                                maskIR = (q_ref < k)
                                dPcorr[l, j, i] += - 0.5 * fs * Dfc**2 * einsum('q,q,q,q->', q_ref[maskIR],
                                                                                   dq_ref[maskIR], PS_interp[lp, j, maskIR], fllp_IR(2 * l, 2 * lp, k, q_ref[maskIR], Dfc))
                            if lp >= l:
                                maskUV = ((q_ref > k) & (q_ref < ktrust))
                                dPcorr[l, j, i] += - 0.5 * fs * Dfc**2 * einsum('q,q,q,q->', q_ref[maskUV],
                                                                                   dq_ref[maskUV], PS_interp[lp, j, maskUV], fllp_UV(2 * l, 2 * lp, k, q_ref[maskUV], Dfc))
        else:
            dPcorr = zeros(shape=(PS.shape[0], len(xout)))
            for l in range(self.co.Nl):
                for lp in range(self.co.Nl):
                    for i, k in enumerate(xout):
                        if lp <= l:
                            maskIR = (q_ref < k)
                            dPcorr[l, i] += - 0.5 * fs * Dfc**2 * einsum('q,q,q,q->', q_ref[maskIR],
                                                                            dq_ref[maskIR], PS_interp[lp, maskIR], fllp_IR(2 * l, 2 * lp, k, q_ref[maskIR], Dfc))
                        if lp >= l:
                            maskUV = ((q_ref > k) & (q_ref < ktrust))
                            dPcorr[l, i] += - 0.5 * fs * Dfc**2 * einsum('q,q,q,q->', q_ref[maskUV],
                                                                            dq_ref[maskUV], PS_interp[lp, maskUV], fllp_UV(2 * l, 2 * lp, k, q_ref[maskUV], Dfc))
        return dPcorr

    def fibcolWindow(self, bird):
        """ Add the correlated fibre-collision correction (effective window method) to ``P11l``, ``Pctl`` and ``Ploopl`` (nothing with ``with_bias``). """
        if not bird.with_bias:
            bird.P11l += self.dPcorr(self.co.k, self.co.k, bird.P11l, many=True)
            bird.Pctl += self.dPcorr(self.co.k, self.co.k, bird.Pctl, many=True)
            bird.Ploopl += self.dPcorr(self.co.k, self.co.k, bird.Ploopl, many=True)
            # bird.Pnnlol += self.dPcorr(self.co.k, self.co.k, bird.Pnnlol, many=True)

    def loadBinning(self, binning):
        """Bin averages (weight x^2) of the cubic interpolation on the internal grid by Gauss-Legendre, exact for it; or the binning window (arr_p, mat_kp) (`pybird._binning`)"""
        if binning['method'] == 'window': 
            self.arr_p, self.mat_kp = (array(a) for a in pk_window(binning, 2 * arange(self.co.Nl), kmin=float(self.co.k[0])))
            self.binning_window = True
        else: 
            points, matrix = quadrature_matrix(binning['edges'], self.co.s if self.cf else self.co.k)
            self.binning_points, self.binning_matrix = array(points), array(matrix)

    def integrBinning(self, P):
        """Bin averages (..., Nbin) of ``P`` (..., Nx on the internal grid), cubic-interpolated to the Gauss-Legendre nodes."""
        P = interp1d(self.co.s if self.cf else self.co.k, P, axis=-1, kind='cubic', bounds_error=False, fill_value=0)(self.binning_points)
        return einsum('kq,...q->...k', self.binning_matrix, P)

    def xbinning(self, bird):
        """ Apply the binning to the templates of ``bird``: Gauss-Legendre averages, or the binning window. """
        if self.binning_window: return self.Window(bird)
        if self.cf:
            if bird.with_bias:
                bird.fullCf = self.integrBinning(bird.fullCf)
            else:
                bird.C11l = self.integrBinning(bird.C11l)
                bird.Cctl = self.integrBinning(bird.Cctl)
                bird.Cloopl = self.integrBinning(bird.Cloopl)
                if bird.with_nnlo_counterterm: bird.Cnnlol = self.integrBinning(bird.Cnnlol)
        else:
            if bird.with_bias:
                bird.fullPs = self.integrBinning(bird.fullPs)
            else:
                bird.P11l = self.integrBinning(bird.P11l)
                bird.Pctl = self.integrBinning(bird.Pctl)
                bird.Ploopl = self.integrBinning(bird.Ploopl)
                if bird.with_stoch: bird.Pstl = self.integrBinning(bird.Pstl)
                if bird.with_nnlo_counterterm: bird.Pnnlol = self.integrBinning(bird.Pnnlol)
                if bird.with_fnl: bird.Pfnll = self.integrBinning(bird.Pfnll)


    def xdata(self, bird):
        """Compatibility alias for interpolate()."""
        return self.interpolate(bird)

    def interpolate(self, bird):
        """ Cubic interpolation of the templates of ``bird`` to ``xout`` (data k, or s for the correlation function). """
        if self.cf:
            if bird.with_bias:
                bird.fullCf = interp1d(self.co.s, bird.fullCf, axis=-1, kind='cubic', bounds_error=False)(self.xout)
            else:
                bird.C11l = interp1d(self.co.s, bird.C11l, axis=-1, kind='cubic', bounds_error=False)(self.xout)
                bird.Cctl = interp1d(self.co.s, bird.Cctl, axis=-1, kind='cubic', bounds_error=False)(self.xout)
                bird.Cloopl = interp1d(self.co.s, bird.Cloopl, axis=-1, kind='cubic', bounds_error=False)(self.xout)
                if bird.with_nnlo_counterterm: bird.Cnnlol = interp1d(self.co.s, bird.Cnnlol, axis=-1, kind='cubic', bounds_error=False)(self.xout)
        else:
            if bird.with_bias:
                bird.fullPs = interp1d(self.co.k, bird.fullPs, axis=-1, kind='cubic', bounds_error=False)(self.xout)
            else:
                bird.P11l = interp1d(self.co.k, bird.P11l, axis=-1, kind='cubic', bounds_error=False)(self.xout)
                bird.Pctl = interp1d(self.co.k, bird.Pctl, axis=-1, kind='cubic', bounds_error=False)(self.xout)
                bird.Ploopl = interp1d(self.co.k, bird.Ploopl, axis=-1, kind='cubic', bounds_error=False)(self.xout)
                if bird.with_stoch: bird.Pstl = interp1d(self.co.k, bird.Pstl, axis=-1, kind='cubic', bounds_error=False)(self.xout)
                if bird.with_nnlo_counterterm: bird.Pnnlol = interp1d(self.co.k, bird.Pnnlol, axis=-1, kind='cubic', bounds_error=False)(self.xout)
                if bird.with_fnl: bird.Pfnll = interp1d(self.co.k, bird.Pfnll, axis=-1, kind='cubic', bounds_error=False)(self.xout)

    def integrWedges(self, P):
        """ Wedges (Nw, ..., Nx) of the multipoles ``P`` (Nl, ..., Nx) by ``wedge_mat_wl`` (Nw, Nl). """
        w = einsum('l...k,wl->w...k', P, self.wedge_mat_wl)
        return w

    def Wedges(self, bird):
        """ Rotate the multipoles of the templates of ``bird`` to wedges. """
        if self.cf:
            if bird.with_bias:
                bird.fullCf = self.integrWedges(bird.fullCf)
            else:
                bird.C11l = self.integrWedges(bird.C11l)
                bird.Cctl = self.integrWedges(bird.Cctl)
                bird.Cloopl = self.integrWedges(bird.Cloopl)
                if bird.with_nnlo_counterterm: bird.Cnnlol = self.integrWedges(bird.Cnnlol)
        else:
            if bird.with_bias:
                bird.fullPs = self.integrWedges(bird.fullPs)
            else:
                bird.P11l = self.integrWedges(bird.P11l)
                bird.Pctl = self.integrWedges(bird.Pctl)
                bird.Ploopl = self.integrWedges(bird.Ploopl)
                if bird.with_stoch: bird.Pstl = self.integrWedges(bird.Pstl)
                if bird.with_nnlo_counterterm: bird.Pnnlol = self.integrWedges(bird.Pnnlol)
                if bird.with_fnl: bird.Pfnll = self.integrWedges(bird.Pfnll)

    def Wedges_external(self, P):
        return self.integrWedges(P)

    def mesheval1d(self, z1d, zm, func):
        """ Cubic interpolation of ``func`` on ``z1d`` at ``zm`` (zero outside). """
        ifunc = interp1d(z1d, func, axis=-1, kind='cubic', bounds_error=False, fill_value=0.)
        return ifunc(zm)

    def redshift(self, bird, rz, Dz, fz, pk='Pk'):
        """ Redshift-bin evolution: average ``C11l``, ``Cctl``, ``Cloopl`` over the bin with the growth ``Dz``, ``fz`` and the n(z) given at set-up, on the distances ``rz``.

        For the power spectrum (``'Pk'`` in ``pk``) the line of sight is the endpoint one and the result is Fourier
        transformed (``self.cf`` is then switched to False); for the correlation function, the mean line of sight.
        The loop time dependence is approximate (D1^2 D2^2 for both 13 and 22 pieces, mean f powers), and the loop
        powers of f are those of the 22 loop templates (``Nloop`` = 22).
        """

        if 'Pk' in pk: # for the Pk, we use the endpoint LOS. We first do the line-of-sight integral in configuration space, then Fourier transform the integrated Cf to get the integrated Pk
            D1 = self.mesheval1d(self.zz, self.z1, Dz/bird.D)
            f1 = self.mesheval1d(self.zz, self.z1, fz/bird.f)
            s1 = self.mesheval1d(self.zz, self.z1, rz)
            s2 = (self.s**2 + s1**2 + 2*self.s*s1*self.mu)**0.5
            n2 = self.mesheval1d(rz, s2, self.nz)
            D2 = self.mesheval1d(rz, s2, Dz/bird.D)
            f2 = self.mesheval1d(rz, s2, fz/bird.f)
            # in principle, 13-type and 22-type loops have different time dependence, however, using the time dependence D1^2 x D^2 for both 22 and 13 gives a ~1e-4 relative difference ; similarly, we do some approximations in powers of f ;
            # if self.co.nonequaltime:
            #     Dp2 = D1 * D2
            #     Dp22 = Dp2 * Dp2
            #     Dp13 = Dp22 # 0.5 * (D1**2 + D2**2) * Dp2
            #     fp0 = ones_like(f1)  # f1**0
            #     fp1 = 0.5 * (f1 + f2)   # this one is exact,
            #     fp2 = fp1**2            # but this one is approximate, since f**2 = f1 * f2 or 0.5 * (f1**2+f2**2), instead we use mean f approximation
            #     fp3 = fp1 * fp2         # and similar here
            #     fp4 = f1**2 * f2**2     # however this one is exact
            #     f11 = array([fp0, fp1, fp2])
            #     fct = array([fp0, fp0, fp0, fp1, fp1, fp1])
            #     floop = concatenate([6*[fp0], 6*[fp1], 9*[fp2], 4*[fp3], 3*[fp4], 2*[fp0],  3*[fp1], 3*[fp2], 2*[fp3]])
            #     tlin = einsum('n...,...->n...', f11, Dp2 * self.n1 * n2)
            #     tct = einsum('n...,...->n...', fct, Dp2 * self.n1 * n2)
            #     tloop = empty_like(floop)
            #     tloop[:self.co.N22] = einsum('n...,...->n...', floop[:self.co.N22], Dp22 * self.n1 * n2)
            #     tloop[self.co.N22:] = einsum('n...,...->n...', floop[self.co.N22:], Dp13 * self.n1 * n2)
            # else:
            Dp2 = D1 * D2
            Dp4 = Dp2**2
            fp0 = ones_like(f1)
            fp1 = 0.5 * (f1 + f2)
            fp2 = fp1**2
            fp3 = fp1 * fp2
            fp4 = f1**2 * f2**2
            f11 = array([fp0, fp1, fp2])
            fct = array([fp0, fp0, fp0, fp1, fp1, fp1])
            floop = array([fp2, fp3, fp4, fp1, fp2, fp3, fp1, fp2, fp1, fp1, fp2, fp0, fp1, fp2, fp0, fp1, fp0, fp0, fp1, fp0, fp0, fp0])
            tlin = einsum('n...,...->n...', f11, Dp2 * self.n1 * n2)
            tct = einsum('n...,...->n...', fct, Dp2 * self.n1 * n2)
            tloop = einsum('n...,...->n...', floop, Dp4 * self.n1 * n2)

            norm = trapz(self.nz**2 * rz**2, x=rz) # FKP normalization
            # norm = trapz(trapz(self.n1 * n2 * s1**2, x=self.mu, axis=-1), x=rz, axis=-1) # for CF with endpoint LOS
            def integrand(t, c):
                cmesh = self.mesheval1d(self.co.s, self.s, c)
                return einsum('p...,l...,ln...,n...,...->pn...', self.Lp, self.L, cmesh, t, s1**2) # p: legendre polynomial order, l: multipole, n: number of linear/loop terms, (s, z1, mu)
            def integration(t, c):
                return trapz(trapz(integrand(t, c), x=self.mu, axis=-1), x=rz, axis=-1) / norm

            bird.C11l = integration(tlin, bird.C11l)
            bird.Cctl = integration(tct, bird.Cctl)
            bird.Cloopl = integration(tloop, bird.Cloopl)
            self.cf = False # This is a hack, such that later on when another function from the projection class is called, it is evaluated for the Pk instead of the Cf
            self.ft.Cf2Ps(bird)

        else: # for CF, we use the mean LOS
            r = self.mesheval1d(self.zz, self.z1, rz)
            s1 = (r**2 + (.5*self.s)**2 - self.s*r*self.mu)**0.5
            s2 = (r**2 + (.5*self.s)**2 + self.s*r*self.mu)**0.5
            D1 = self.mesheval1d(rz, s1, Dz/bird.D)
            D2 = self.mesheval1d(rz, s2, Dz/bird.D)
            f1 = self.mesheval1d(rz, s1, fz/bird.f)
            f2 = self.mesheval1d(rz, s2, fz/bird.f)
            n1 = self.mesheval1d(rz, s1, self.nz)
            n2 = self.mesheval1d(rz, s2, self.nz)

            Dp2 = D1 * D2
            Dp4 = Dp2**2
            fp0 = ones_like(f1)
            fp1 = 0.5 * (f1 + f2)
            fp2 = fp1**2
            fp3 = fp1 * fp2
            fp4 = f1**2 * f2**2
            f11 = array([fp0, fp1, fp2])
            fct = array([fp0, fp0, fp0, fp1, fp1, fp1])
            floop = array([fp2, fp3, fp4, fp1, fp2, fp3, fp1, fp2, fp1, fp1, fp2, fp0, fp1, fp2, fp0, fp1, fp0, fp0, fp1, fp0, fp0, fp0])
            tlin = einsum('n...,...->n...', f11, Dp2 * n1 * n2)
            tct = einsum('n...,...->n...', fct, Dp2 * n1 * n2)
            tloop = einsum('n...,...->n...', floop, Dp4 * n1 * n2)

            norm = trapz(trapz(n1 * n2 * r**2, x=self.mu, axis=-1), x=rz, axis=-1)
            #norm = trapz(self.nz**2 * rz**2, x=rz)
            def integrand(t, c):
                cmesh = self.mesheval1d(self.co.s, self.s, c)
                return einsum('p...,l...,ln...,n...,...->pn...', self.Lp, self.L, cmesh, t, r**2) # p: legendre polynomial order, l: multipole, n: number of linear/loop terms, (s, z1, mu)
            def integration(t, c):
                return trapz(trapz(integrand(t, c), x=self.mu, axis=-1), x=rz, axis=-1) / norm

            bird.C11l = integration(tlin, bird.C11l)
            bird.Cctl = integration(tct, bird.Cctl)
            bird.Cloopl = integration(tloop, bird.Cloopl)
