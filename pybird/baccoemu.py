from pybird.module import * 
from pybird.symbolic import Hubble, DA
import baccoemu

class Baccoemu():
    """PyBird cosmology engine ``boltzmann: baccoemu``: the linear emulator of baccoemu (https://baccoemu.readthedocs.io; branch jaxdev of
    https://bitbucket.org/rangulo/baccoemu), P_cb with massive neutrinos; H and DA from the w0wa closed forms of pybird.symbolic (no radiation).
    smooth_de is unused."""
    def __init__(self, smooth_de=False):
        self.cosmo_name = ['omega_b', 'omega_cdm', 'h', 'ln10^{10}A_s', 'n_s', 'Omega_b', 'Omega_m', 'A_s', 'sigma_8', 'm_ncdm', 'w0_fld', 'wa_fld', 'w0', 'wa'] # classy style
        self.cosmo_name_baccoemu = ['omega_baryon', 'omega_cold', 'A_s', 'sigma8_cold', 'ns', 'hubble', 'neutrino_mass', 'w0', 'wa']
        self.M = baccoemu.Matter_powerspectrum()

    def set(self, cosmo):
        """Translate classy-style parameters (cosmo_name) into baccoemu's (cosmo_name_baccoemu); omega_cdm needs omega_b and h."""
        self.c = {'neutrino_mass': 0., 'w0': -1, 'wa': 0.} # default beyond-LCDM set LCDM
        for k, v in cosmo.items():
            if k not in self.cosmo_name: 
                raise Exception("[baccoemu] %s not a valid cosmological parameters, choose among: %s" % (k, self.cosmo_name))
            else:
                if k == 'omega_b': self.c['omega_baryon'] = v / cosmo['h']**2
                elif k == 'Omega_b': self.c['omega_baryon'] = v
                elif k == 'omega_cdm': self.c['omega_cold'] = v / cosmo['h']**2 + (cosmo['omega_b'] / cosmo['h']**2 if 'omega_b' in cosmo else cosmo['Omega_b'])
                elif k == 'Omega_m': 
                    self.c['omega_cold'] = v # bacco's omega_cold is Omega_cdm + Omega_b
                    if 'm_ncdm' in cosmo: self.c['omega_cold'] -= cosmo['m_ncdm']/93.14 / cosmo['h']**2
                elif k == 'h': self.c['hubble'] = v
                elif k == 'A_s': self.c['A_s'] = v
                elif k == 'ln10^{10}A_s': self.c['A_s'] = 1e-10 * exp(v) 
                elif k == 'sigma_8': self.c['sigma8_cold'] = v
                elif k == 'n_s': self.c['ns'] = v
                elif k in ['w0', 'w0_fld']: self.c['w0'] = v 
                elif k in ['wa', 'wa_fld']: self.c['wa'] = v 
                elif k == 'm_ncdm': self.c['neutrino_mass'] = v 
        # if 'sigma8_cold' and 'A_s' in self.c:
        #     raise Exception("[baccoemu] Can't have both sigma_8 and A_s specified, please choose!")
        return 

    def get_pk_lin(self, k, z): 
        """Linear P(k) at z (k in h/Mpc, P in (Mpc/h)^3): P_cb with massive neutrinos, else P_m."""
        self.c['expfactor'] = 1/(1.+z)
        _, pk_lin = self.M.get_linear_pk(k=k, cold=self.c['neutrino_mass'] > 0, **self.c) # with massive neutrinos, galaxies trace cdm+baryons: P_cb
        return pk_lin
    
    def get_D(self, z, k_ref=1.):
        """Growth factor D(z) = sqrt(P_cb(k_ref, z) / P_cb(k_ref, 0)), k_ref in h/Mpc (scale-independent only without massive neutrinos)."""
        self.c['expfactor'] = 1.
        _, pk_lin_0 = self.M.get_linear_pk(k=[k_ref], cold=True, **self.c)
        self.c['expfactor'] = 1/(1.+z)
        _, pk_lin_z = self.M.get_linear_pk(k=[k_ref], cold=True, **self.c)
        return sqrt(pk_lin_z/pk_lin_0)
    
    def get_f(self, z, dz=1e-3, k_ref=1.):
        """Growth rate f(z) = (ln D(z+dz) - ln D(z-dz)) / (ln a(z+dz) - ln a(z-dz)), central difference of get_D."""
        return log( self.get_D(z+dz,k_ref=k_ref)/self.get_D(z-dz,k_ref=k_ref) ) / log( (1+z-dz)/(1+z+dz) )
    
    def get_Omega_m(self):
        return self.c['omega_cold'] + self.get_Omega_nu()
    
    def get_Omega_nu(self):
        return self.c['neutrino_mass']/93.14/self.c['hubble']**2
    
    def get_sigma_8(self, z=0.):
        self.c['expfactor'] = 1/(1.+z)
        return self.M.get_sigma8(cold=False, **self.c)
    
    def get_A_s(self):
        return self.M.get_A_s(cold=False, **self.c)
    
    def get_AP(self, z):
        """(H(z)/H0, D_A H0/c) of flat w0waCDM without radiation (Omega_m includes the neutrinos)."""
        Omega_m = self.get_Omega_m()
        _H = Hubble(Omega_m, z, self.c['w0'], self.c['wa'])
        _DA = DA(Omega_m, z, self.c['w0'], self.c['wa'])
        return _H, _DA