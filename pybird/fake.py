import os, sys
import numpy as np
import yaml, h5py
from copy import deepcopy
from collections import defaultdict

from scipy.interpolate import interp1d
from scipy.integrate import quad
from scipy.integrate import trapezoid as trapz
from scipy.special import legendre

from pybird.utils_cov import get_cov_gauss, get_cov_bk_legendre

class Fake():
    """Fake data for tests and forecasts: the model at a fiducial cosmology and EFT parameters, with a Gaussian covariance, written as a PyBird
    HDF5 data file and a likelihood config (YAML) that reads it.

    Args:
        n_sky: number of skies; per-sky inputs are a scalar (shared) or a list of n_sky values.
        zmin, zmax, zeff: redshift range and effective redshift.
        Veff, degsq, P0: effective volume (Mpc^3), area (deg^2) and the power (Mpc/h)^3 at which Veff = V (nbar P0 / (1 + nbar P0))^2:
            they give nbar when not given; Veff is also the volume of the Gaussian covariance.
        fiducial_cosmo: cosmological parameters for the boltzmann engine ('class', 'Symbolic', ...; Symbolic and with_emu switch JAX on).
        likelihood_config: likelihood config dict (else read from likelihood_config_template_file, YAML); windows, wedges, binning and redshift
            bins are switched off.
        fiducial_nuisance: EFT parameters (defaults for the eth or eftoflss bases).
        Omega_m_fid: fiducial Omega_m of the AP distortion (H_fid, D_fid).
        kmin, kmax, dk or k_arr: Pk bins; cov: Pk covariance (default: Gaussian, from b1 and f); nbar: number density in (h/Mpc)^3; nbar_prior:
            nbar passed to the Correlator (default nbar).
        k123, k123_eff, bk_binsize, cov_bk, cov_pkbk: Bk triangles (3, Nt), their effective sides, bin width (default dk) and covariances
            (default: Gaussian B0 variance of get_cov_bk_legendre, monopole only; zero Pk-Bk cross-covariance).
        fake_data_filename, path_to_data, fake_likelihood_config_filename, path_to_config: output names (without extension) and folders.
    """

    def __init__(self, n_sky, zmin, zmax, zeff, Veff, degsq, P0, 
        fiducial_cosmo, likelihood_config=None, likelihood_config_template_file='.h5', fiducial_nuisance=None, boltzmann='class', 
        Omega_m_fid=0.310, kmin=0.005, kmax=0.4, dk=0.01, k_arr=None, cov=None, nbar=None, nbar_prior=None, 
        fake_data_filename='fake_', path_to_data='./', fake_likelihood_config_filename='fake_', path_to_config='./',
        k123=None, k123_eff=None, bk_binsize=None, cov_bk=None, cov_pkbk=None):

        if likelihood_config is None:
            if not os.path.isfile(likelihood_config_template_file): raise Exception("no likelihood_config dict provided, and %s not found" % likelihood_config_template_file)
            else: likelihood_config = yaml.full_load(open(likelihood_config_template_file, 'r'))

        self.path, self.fake_data_filename, self.path_to_file, self.path_to_config = path_to_data, '%s.h5' % fake_data_filename, os.path.join(path_to_data, '%s.h5') % fake_data_filename, os.path.join(path_to_config, '%s.yaml') % fake_likelihood_config_filename # output names and paths
        self.n_sky, self.cosmo, self.boltzmann, = n_sky, fiducial_cosmo, boltzmann

        with_emu = likelihood_config['with_emu'] if 'with_emu' in likelihood_config else False
        if self.boltzmann == 'Symbolic' or with_emu: 
            self.jax_jit = True
            from pybird.config import set_jax_enabled
            set_jax_enabled(True)
        else:
            self.jax_jit = False

        from pybird.io_pb import ReadWrite, save_dict_to_hdf5
        from pybird.projection import Hubble, DA

        self.io = ReadWrite()
        self.save_dict_to_hdf5 = save_dict_to_hdf5
        self.Hubble, self.DA = Hubble, DA
        
        self.set_survey_specific(zmin, zmax, zeff, Veff, degsq, P0, Omega_m_fid=Omega_m_fid, kmin=kmin, kmax=kmax, dk=dk, k_arr=k_arr, cov=cov, nbar=nbar,
            k123=k123, k123_eff=k123_eff, bk_binsize=bk_binsize, cov_bk=cov_bk, cov_pkbk=cov_pkbk)
        # self.set_boltzmann(fiducial_cosmo, fiducial_nuisance, boltzmann=boltzmann)
        self.set_correlator(likelihood_config, nbar=nbar_prior)
        self.set_nuisance(fiducial_nuisance=fiducial_nuisance)

    def to_list(self, x, type=float, what=''): 
        """x as a list of n_sky values (a scalar of the given type is repeated)."""
        if isinstance(x, (list, np.ndarray)) and len(x) == self.n_sky: return x 
        elif isinstance(x, type): return self.n_sky * [x]
        else: raise Exception('%s to be provided in %s (or a list of n_sky %s) format' % (what, type, type))

    def array_to_list(self, x, what=''):
        """An array (shared) or a list of n_sky arrays as a list of n_sky arrays; None stays None."""
        if x is None: return None
        if isinstance(x, np.ndarray): return self.n_sky * [x]
        if isinstance(x, (list, tuple)) and len(x) == self.n_sky and all(isinstance(value, np.ndarray) for value in x): return list(x)
        raise Exception('%s to be provided as an array (or a list of n_sky arrays)' % what)
    
    def set_survey_specific(self, zmin, zmax, zeff, Veff=10.e9, degsq=14000., P0=9.e3, Omega_m_fid=0.310, kmin=0.005, kmax=0.4, dk=0.01, k_arr=None, cov=None, nbar=None,
        k123=None, k123_eff=None, bk_binsize=None, cov_bk=None, cov_pkbk=None):
        """Survey inputs per sky: redshifts, fiducial H and D_A (AP), k bins, covariances, triangles, and nbar (estimated from Veff, area and P0 unless given)."""

        self.zmin, self.zmax, self.zeff, self.Veff, self.degsq, self.P0 = self.to_list(zmin, type=float, what='zmin'), self.to_list(zmax, type=float, what='zmax'), self.to_list(zeff, type=float, what='zeff'), self.to_list(Veff, type=float, what='Effective volume [Mpc^3]'), self.to_list(degsq, type=(float, int), what='Sky area [deg^2]'), self.to_list(P0, type=float, what='P0 [(Mpc/h)^3]')
        self.Omega_m_fid, self.H_fid, self.D_fid = Omega_m_fid, [self.Hubble(Omega_m_fid, z) for z in self.zeff], [self.DA(Omega_m_fid, z) for z in self.zeff] # for AP effect
        if k_arr is None: self.dk, self.kd = dk, np.arange(kmin, kmax, dk)
        else: self.dk, self.kd = float(np.round(k_arr[-1]-k_arr[-2], 12)), k_arr # rounded: 0.01, not 0.010000000000000009
        self.cov = None if cov is None else self.to_list(cov, type=np.ndarray, what='cov')
        self.k123 = self.array_to_list(k123, what='k123')
        self.k123_eff = self.k123 if k123_eff is None else self.array_to_list(k123_eff, what='k123_eff')
        self.bk_binsize = self.dk if bk_binsize is None else float(bk_binsize)
        self.cov_bk = self.array_to_list(cov_bk, what='cov_bk')
        self.cov_pkbk = self.array_to_list(cov_pkbk, what='cov_pkbk')
        
        if nbar is None: 
            def comoving_distance(z, Omega_m=0.31, h=0.68, c_light=3.e5):
                return c_light / (h * 100.) * self.DA(Omega_m, z) * (1.+z) # in Mpc
            def degsq_to_sa(degsq): return degsq*(np.pi/180.)**2 # Convert square degree to solid angle
            def get_nbar(zmin, zmax, Veff, degsq, P0): # Estimate nbar in [h/Mpc]^3 (since P0 is in [Mpc/h]^3) from Veff and area
                fac = 3 * Veff/degsq_to_sa(degsq)/(comoving_distance(zmax)**3 - comoving_distance(zmin)**3)
                return (-fac**0.5*P0 - fac*P0)/(fac*P0**2-P0**2)
            self.nbar = [get_nbar(zmin, zmax, Veff, degsq, P0) for zmin, zmax, Veff, degsq, P0 in zip(self.zmin, self.zmax, self.Veff, self.degsq, self.P0)]
        else:
            self.nbar = self.to_list(nbar, type=float, what='nbar')

        return

    def set_correlator(self, likelihood_config, nbar=None):
        """One Correlator per sky from the likelihood config (windows, wedges, binning and redshift bins off), Pk cuts 0.01-0.20 and the Bk triangle range."""

        from pybird.correlator import Correlator
        from pybird.module import array

        self.c = deepcopy(likelihood_config)
        for option in ['with_survey_mask', 'with_wedge', 'with_binning', 'with_redshift_bin', 'with_bk_survey_mask', 'with_bk_binning']:
            if option in self.c: 
                if self.c[option]: print ('Warning: setting %s to False in fake data generation' % option)
            self.c[option] = False 

        if nbar is None: nbar = self.nbar
        with_pk, with_bk = 'Pk' in self.c['output'], 'Bk' in self.c['output']
        if with_bk and self.k123 is None: raise ValueError("Fake bispectrum generation requires 'k123'.")

        self.c['sky'] = {}
        d_sky = []
        for i in range(self.n_sky):
            cuts = {'nd': float(nbar[i])}
            fd = {'z': self.zeff[i], 'fid': {'H': self.H_fid[i], 'D': self.D_fid[i]}}
            if with_pk:
                cuts.update({'max_pk': self.c['multipole'] * [0.20], 'min_pk': self.c['multipole'] * [0.01]})
                fd.update({'x': self.kd, 'x_arr': self.c['multipole'] * [self.kd], 'binsize': self.dk})
            if with_bk:
                cuts.update({'min_bk': float(np.min(self.k123[i][0])), 'max_bk': float(np.max(self.k123[i][2]))})
                fd.update({'k123': array(self.k123[i]), 'k123_eff': array(self.k123_eff[i])})
            self.c['sky']['sky_%s' % (i+1)] = cuts
            d_sky.append(fd)
        if 'nd' in self.c: self.c.pop('nd') # to avoid conflict # PZ: to change the input of this option to list of nd instead of nd in skylist?
        self.c_sky = self.io.config(self.c, d_sky) # creating skylist of correlator config dict

        self.e = [Correlator(self.c_sky[i]) for i in range(self.n_sky)] # skylist of PyBird correlator engine
        return  

    def set_nuisance(self, fiducial_nuisance=None): # same set of eft parameters for all sky
        """Fiducial EFT parameters (defaults per basis), shared by every sky; parameters absent from the basis or options are dropped."""
        if fiducial_nuisance is None: 
            print ('No fiducial EFT parameters specified, using default ones')
            with_bk = self.c.get('with_bk', 'Bk' in self.c.get('output', ''))
            if with_bk or self.c['eft_basis'] == 'eth':
                fiducial_nuisance = {"b1": 2.1626, "Bb1": 2.1626, "Bb2": -0.8320, "Bb5": 2.3281, "Bb3": -11.1370, "Bb4": 4.7542, "Bb6": -3.5050, "Bb7": 8.4332, "Bb8": 0.7425, "Bb9": 1.1782, "Bb10": 10.8217, "Bb11": -2.0591, "Bc1": 0.8290, "Bc2": -5.7584, "Bc3": 8.5119, "Bc4": -19.4646, "Bc5": -2.9888, "Bc6": -5.4125, "Bc7": -15.5664, "Bc8": 9.5477, "Bc9": -11.4629, "Bc10": -13.3727, "Bc11": 3.3801, "Bc12": -11.4930, "Bc13": -12.0640, "Bc14": 4.0840, "Be1": 0.0976, "Be2": 2.1264, "Be3": -0.3537, "Be4": 0.5025, "Be5": 1.5106, "Be6": -0.4683, "Be7": 2.7835, "Be8": -0.9220, "Be9": 1.6073, "Be10": -0.0241, "Be11": 1.1562, "Be12": -0.4558, "ce2": -11.9693, "Bd1": 0.0771, "Bd2": 0.5392, "Bd3": -0.0786, "cr4": -0.0000, "cr6": -0.0000}
            else:
                fiducial_nuisance = {'b1': 1.9542, 'b2': 0.4173, 'b3': -0.3686, 'b4': 0.4173, 'c2': 0.5902, 'c4': 0.0, 'cct': 0.1843, 'cr1': -0.8477, 'cr2': -0.8141, 'ce0': 0.0, 'ce1': 0.0, 'ce2': -1.6279, 'cr4': 0.0, 'cr6': 0.0}
        else:
            fiducial_nuisance = deepcopy(fiducial_nuisance)
            
        if self.c['eft_basis'] == 'westcoast': 
            for b in ['b2', 'b4']: 
                if b in fiducial_nuisance: fiducial_nuisance.pop(b)
        if self.c['eft_basis'] == 'eftoflss':
            for b in ['c2', 'c4']:
                if b in fiducial_nuisance: fiducial_nuisance.pop(b)
        if not self.c['with_nnlo_counterterm']: 
            for b in ['cr4', 'cr6']:
                if b in fiducial_nuisance: fiducial_nuisance.pop(b)

        self.fiducial_nuisance = self.to_list(fiducial_nuisance, type=dict, what='Fiducial EFT parameters')
        return 

    def set(self, prior_center_on_truth=True): 
        """Compute the model per sky, write the fake HDF5 data file (nsims = -1: no Hartlap) and the likelihood config; prior_center_on_truth
        sets the means of the EFT priors to the fiducial values (their log for lognormal priors)."""
        
        d = defaultdict(dict)
        for i in range(self.n_sky): 
            self.e[i].compute(self.cosmo, cosmo_module=self.boltzmann)
            print("bsky[i]", self.fiducial_nuisance[i])
            output = self.c.get('output', 'bPk')
            with_pk, with_bk = 'Pk' in output, 'Bk' in output
            prediction = self.e[i].get(deepcopy(self.fiducial_nuisance[i]))
            if with_pk and with_bk: bpk, bbk = prediction
            elif with_pk: bpk, bbk = prediction, None
            else: bpk, bbk = None, prediction

            b1 = self.fiducial_nuisance[i].get('Bb1', self.fiducial_nuisance[i].get('b1'))
            if b1 is None and ((with_pk and self.cov is None) or (with_bk and self.cov_bk is None)):
                raise ValueError("Analytic fake covariance requires a fiducial 'Bb1' (or legacy 'b1').")
            if (with_pk and self.cov is None) or (with_bk and self.cov_bk is None):
                f1 = self.e[i].bird.f
                ipk_lin = interp1d(self.e[i].bird.kin, self.e[i].bird.Pin)

            self.io.write_common(d['sky_%s' % (i+1)], self.zmin[i], self.zmax[i], self.zeff[i], self.Omega_m_fid, self.H_fid[i], self.D_fid[i])
            if with_pk:
                cov_pk = get_cov_gauss(self.kd, self.dk, ipk_lin, b1, f1, Vs=self.Veff[i], nbar=self.nbar[i], n_mult=self.c['multipole']) if self.cov is None else self.cov[i]
                self.io.write_pk(d['sky_' + str(i+1)], self.c['multipole'], self.kd, bpk, cov_pk, nsims=-1, survey_mask_arr_p=None, survey_mask_mat_kp=None, binsize=self.dk)
            if with_bk:
                bbk = np.asarray(bbk)
                if self.cov_bk is None:
                    if bbk.ndim > 1 and bbk.shape[0] != 1:
                        raise ValueError("Analytic fake Bk covariance currently supports the monopole only; provide 'cov_bk' for multiple Bk multipoles.")
                    cov_bk = np.diag(get_cov_bk_legendre(self.k123[i], self.bk_binsize, ipk_lin, b1, f1, Vs=self.Veff[i], nbar=self.nbar[i])[:, 0, 0]) # Gaussian B0 variance on the finite bins (symmetric and flattened bins included)
                else: cov_bk = self.cov_bk[i]
                if with_pk:
                    cov_pkbk = np.zeros((np.asarray(bpk).size, bbk.size)) if self.cov_pkbk is None else self.cov_pkbk[i]
                else: cov_pkbk = None
                self.io.write_bk(d['sky_' + str(i+1)], bbk, k123=self.k123[i], k123_eff=self.k123_eff[i], cov_bk=cov_bk, cov_pkbk=cov_pkbk,
                    bk_multipole=self.c.get('bk_multipole'), nsims=-1)

        with h5py.File(self.path_to_file, 'w') as hf: self.save_dict_to_hdf5(hf, d)
        
        self.c['data_path'], self.c['data_file'] = self.path, self.fake_data_filename
        if prior_center_on_truth: 
            for name in self.c['eft_prior'].keys():
                if name not in self.fiducial_nuisance[0]:
                    continue
                truth = [self.fiducial_nuisance[i][name] for i in range(self.n_sky)]
                self.c["eft_prior"][name]['mean'] = [float(np.log(t)) for t in truth] if self.c["eft_prior"][name]['type'] == 'lognormal' else truth # lognormal: mean of log(b)
                if 'range' in self.c["eft_prior"][name]:
                    self.c["eft_prior"][name]['range'] = [self.c['eft_prior'][name]['range'][0]] * self.n_sky # PZ: for now this is slightly hardcoded

        with open(self.path_to_config, 'w') as file: yaml.dump(self.c, file)

        return 

    def test(self, run_config=None, plot=False): # PZ: plot for now doesn't work in jax, need debug
        """Fit the fake data with Run (default: fixed fiducial cosmology, one-step minimisation); returns the result."""

        from pybird.run import Run

        if run_config is None:
            print ('no run_config dict provided, using default testing option')
            run_config = {'free_cosmo_name': [], 'fiducial_cosmo': self.cosmo, 'jax_jit': self.jax_jit, 
                'boltzmann': self.boltzmann, 'minimizers': ['onestep']}

        self.R = Run(run_config, self.c, self.path, verbose=True)
        if plot: self.R.I.L.c['write']['plot'], self.R.I.L.c['write']['show'] = True, True
        self.result = self.R.run(minimizers=run_config['minimizers'], samplers=[], output=True, save_to_file=False, verbose=True)

        return self.result
