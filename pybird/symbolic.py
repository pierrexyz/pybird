from pybird.module import * 
from pybird.symbolic_pofk_linear import plin_emulated, sigma8_to_As, As_to_sigma8
from pybird.exact_time import exact_time
import numpy as np

def cH(Om,a,w0=-1.,wa=0.): return sqrt(Om/a + (1-Om)*a**(-3.*(1.+w0+wa)+2)*exp(-3.*wa*(1.-a)))
def _D(Om,a,w0=-1.,wa=0., aa=None): 
    if aa is None: aa = linspace(1e-5, a, num=30, endpoint=True) # fine-tuned small number of points, precision OK
    return 5/2. * Om * cH(Om,a,w0,wa)/a * trapz(cH(Om, aa, w0, wa)**-3, x=aa)
def D(Om,z,w0=-1.,wa=0.): return _D(Om,1/(1+z),w0,wa)/_D(Om,1,w0,wa)

def f(Om,z,w0=-1.,wa=0.,lcdm=False): 
    """Growth rate f = dln D/dln a at z: autodiff of the w0wa growth integral under JAX (unless lcdm), else the LCDM closed form (w0, wa ignored)."""
    a = 1/(1+z)
    def _logD(a): return log(_D(Om, a, w0, wa))
    if is_jax and not lcdm: return a*grad(_logD)(a)
    else: return (Om*(5*a - 3*_D(Om,a,-1,0)))/(2.*(a**3*(1 - Om) + Om)*_D(Om,a,-1,0)) # LCDM only!

def Hubble(Om,z,w0=-1.,wa=0.): return ((Om)*(1+z)**3.+(1-Om)*(1+z)**(3.*(1.+w0+wa))*exp(-3.*wa*z/(1.+z)))**0.5
def DA(Om,z,w0=-1.,wa=0., zz=None):
    """Angular diameter distance D_A H0/c (dimensionless) of flat w0waCDM, trapezoidal rule on zz (default 30 nodes from 1e-5 to z)."""
    if zz is None: zz = linspace(1e-5, z, num=30, endpoint=True)
    return trapz(1/Hubble(Om,zz,w0,wa), x=zz) / (1+z)

c_light = 299792.458
_x_GL, _w_GL = np.polynomial.legendre.leggauss(16)
def comoving_distance(Om, z, w0=-1., wa=0.): # result in Mpc/h; Gauss-Legendre on [0, z] (1/H is smooth)
    """Comoving distance D_M in Mpc/h of flat w0waCDM, 16-node Gauss-Legendre on [0, z]."""
    zz = z * (array(_x_GL) + 1.) / 2.
    return c_light/100. * z / 2. * sum(array(_w_GL) / Hubble(Om, zz, w0, wa))

def growth_factor(Om, z):
    """Unnormalised LCDM growth factor (D -> a deep in matter domination), 200 log-spaced trapezoidal nodes."""
    a = 1/(1.+z)
    aa = geomspace(1e-5, a, num=200, endpoint=True)
    return _D(Om, a, aa=aa)

def rs_drag(h=0.68, omega_bc=0.1432, omega_b=0.02236, Neff=3.044): # 2404.03002, eq. (2.5): omega_bc = omega_b + omega_cdm (no neutrinos)
    """Sound horizon at the drag epoch r_d in Mpc/h, DESI fit (2404.03002, eq. 2.5) in omega_bc = omega_b + omega_cdm."""
    return 147.05 * (omega_bc/0.1432)**-0.23 * (Neff/3.04)**-0.1 * (omega_b/0.02236)**-0.13 * h # in Mpc/h

def pcb_over_pm(k, Om, Ob, h, mnu, z, N_ncdm=1):
    """P_cb / P_m = (D_cb / D_cbnu)^2 of Eisenstein & Hu (1997, astro-ph/9710252), eqs. (12)-(13), N_ncdm degenerate massive species (k in h/Mpc).
    Within 2e-4 (0.06 eV) and 5e-4 (0.15 eV) of CLASS at z = 0.5 for one massive species."""
    a = 1. / (1. + z); th = 2.7255 / 2.7; zeq = 2.5e4 * Om * h**2 / th**4
    Omega, OL = Om / a**3, 1. - Om; g2 = Omega + OL; Omega, OL = Omega / g2, OL / g2
    D1 = (1. + zeq) * a * 5. * Omega / 2. / (Omega**(4/7) - OL + (1. + Omega / 2.) * (1. + OL / 70.))
    fnu = mnu / 93.14 / h**2 / Om; fcb = 1. - fnu; pcb = (5. - sqrt(1. + 24. * fcb)) / 4.
    yfs = 17.2 * fnu * (1. + 0.488 / fnu**(7/6)) * (N_ncdm * k * th**2 / (Om * h) / fnu)**2
    Dfs = (D1 / (1. + yfs))**0.7
    return ((1. + Dfs) / (fcb**(0.7 / pcb) + Dfs))**(2. * pcb / 0.7)

class Symbolic():
    """PyBird cosmology engine ``boltzmann: Symbolic``: symbolic P_lin fits (symbolic_pofk_linear) on flat w0waCDM without radiation (w0wa needs JAX).

    With m_ncdm, P_lin is P_cb: the fit times the Eisenstein-Hu P_cb/P_m (pcb_over_pm), and f is the cdm + baryon growth rate of exact_time.
    smooth_de=True (default): the LCDM fit at z = 3 times (D(z)/D(3))^2 of w0wa (with m_ncdm: the fit at z times the squared w0wa/LCDM growth ratio),
    neglecting dark-energy perturbations; smooth_de=False: the w0wa fit of symbolic_pofk_linear at z.
    """
    def __init__(self, smooth_de=True):
        self.cosmo_name = ['omega_b', 'omega_cdm', 'h', 'H0', 'ln10^{10}A_s', 'n_s', 'Omega_b', 'Omega_m', 'A_s', 'sigma_8', 'm_ncdm', 'N_ncdm', 'w0_fld', 'wa_fld']
        self.smooth_de = smooth_de

    def set(self, cosmo):
        """Store the parameters (cosmo_name; others ignored), deriving h, Omega_b, Omega_m (neutrinos included) and sigma_8 from A_s or ln10^{10}A_s."""
        self.c = {k: v for k, v in cosmo.items() if k in self.cosmo_name}
        self.lcdm = True
        if self.c.get('w0_fld', -1.) != -1. or self.c.get('wa_fld', 0.) != 0.:
            if not is_jax: raise ValueError("Need to turn on JAX to use dynamical dark energy with Symbolic.")
            self.lcdm = False
        if self.c.get('m_ncdm', 0.) != 0.: self.lcdm = False
        else: self.c['m_ncdm'] = 0.
        if 'w0_fld' not in self.c: self.c['w0_fld'] = -1.
        if 'wa_fld' not in self.c: self.c['wa_fld'] = 0.
        if 'h' not in self.c and 'H0' in self.c: self.c['h'] = self.c['H0'] / 100.
        if 'Omega_b' not in self.c: self.c['Omega_b'] = self.c['omega_b'] / self.c['h']**2
        if 'Omega_m' not in self.c: self.c['Omega_m'] = (self.c['omega_cdm'] + self.c['omega_b'] + self.c['m_ncdm']/93.14) / self.c['h']**2
        if 'sigma_8' not in self.c: 
            if 'A_s' not in self.c: self.c['A_s'] = 1e-10 * exp(self.c['ln10^{10}A_s']) 
            self.c['sigma_8'] = As_to_sigma8(*(self.c[key] for key in ['A_s', 'Omega_m', 'Omega_b', 'h', 'n_s', 'm_ncdm', 'w0_fld', 'wa_fld']), lcdm=self.lcdm)
        def get_D(z): return D(self.c['Omega_m'], z, self.c['w0_fld'], self.c['wa_fld'])
        self.get_D = get_D
        return

    def get_bao_distance(self, z):
        """(D_H = c/H(z), D_M, r_d) in Mpc/h; r_d from rs_drag with omega_bc = omega_m - omega_nu."""
        self.DH = c_light / (100. * Hubble(self.c['Omega_m'], z, self.c['w0_fld'], self.c['wa_fld']))
        self.DM = comoving_distance(self.c['Omega_m'], z, self.c['w0_fld'], self.c['wa_fld'])
        omega_b = self.c['Omega_b'] * self.c['h']**2
        self.rd = rs_drag(h=self.c['h'], omega_bc=self.c['Omega_m'] * self.c['h']**2 - self.c['m_ncdm'] / 93.14, omega_b=omega_b)
        return self.DH, self.DM, self.rd

    def compute(self, k, z): 
        """P_lin = P_cb (cdm + baryons, as the other engines), D, f (growth of cdm + baryons: source (1 - f_nu) Omega_m), H, DA at z."""
        self.k, self.z = k, z
        Om, Ob, h, mnu, w0, wa = (self.c[key] for key in ['Omega_m', 'Omega_b', 'h', 'm_ncdm', 'w0_fld', 'wa_fld'])
        massive = self.c['m_ncdm'] != 0.
        self.D = D(Om, self.z, w0, wa)
        if massive: self.f = exact_time(Om, self.z, w0, wa, f_nu=mnu / 93.14 / h**2 / Om)['f'] # for RSD
        else: self.f = f(Om, self.z, w0, wa, lcdm=self.lcdm)
        self.H, self.DA = Hubble(Om, self.z, w0, wa), DA(Om, self.z, w0, wa) # for AP effect
        if self.smooth_de: # we evolve the power spectrum from LCDM deep inside matter domination with the growth factor in w0waCDM, neglecting dark energy perturbation contributions (c_s^2 -> 1)
            if massive: # massive-neutrino LCDM fit at z, times the w0wa / LCDM growth ratio (both D -> a early on)
                a = 1. / (1. + self.z)
                self.pk_lin = plin_emulated(self.k, self.c['A_s'], Om, Ob, h, self.c['n_s'], mnu, -1., 0., z=self.z, lcdm=False) * (_D(Om, a, w0, wa) / _D(Om, a))**2
            else:
                zmd = 3. # redshift in matter domination (currently max redshift supported by Symbolic)
                pk_lin_zmd = plin_emulated(self.k, *(self.c[key] for key in ['A_s', 'Omega_m', 'Omega_b', 'h', 'n_s', 'm_ncdm']), -1., 0., z=zmd)
                D_zmd = D(Om, zmd, -1., 0.)
                self.pk_lin = pk_lin_zmd * self.D**2 / D_zmd**2
        else: # lcdm / massive nus / dark energy fluid approximation 
            self.pk_lin = plin_emulated(self.k, *(self.c[key] for key in ['A_s', 'Omega_m', 'Omega_b', 'h', 'n_s', 'm_ncdm', 'w0_fld', 'wa_fld']), z=z, lcdm=self.lcdm)
        if massive: self.pk_lin = self.pk_lin * pcb_over_pm(self.k, Om, Ob, h, mnu, self.z, self.c.get('N_ncdm', 1)) # the fit is the total matter P_m
        return 
