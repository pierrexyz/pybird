from functools import lru_cache
from pathlib import Path

from pybird.module import *
from pybird.exact_time import EXACT_TIME_KEYS, compute_exact_time, exact_time, cpl_background, mg_nu_min


_GAUSSIAN_REFERENCE_PATH = path_script / "data" / "eh_spec.dat"


@lru_cache(maxsize=1)
def _load_gaussian_reference():
    """Load the fixed reference spectrum once per process."""
    return np.loadtxt(_GAUSSIAN_REFERENCE_PATH)


class Camb():
    """CAMB behind the classy interface that PyBird reads (set, compute, pk_lin, pk_cb_lin, growth, distances, rs_drag, derived parameters).

    CLASS input names are translated (h, omega_b/Omega_b, omega_cdm/Omega_cdm, A_s/ln10^{10}A_s, n_s, tau_reio, T_cmb, YHe, Omega_k, w0_fld, wa_fld,
    N_ur, m_ncdm, N_ncdm); any other key goes to camb.set_params as is (e.g. AccuracyBoost, lAccuracyBoost, k_per_logint). Neutrinos as in CLASS:
    N_ur (default 3.044) massless species plus N_ncdm degenerate massive ones of mass m_ncdm (eV) at 1.0132 effective species each.
    D and f are CLASS's scale_independent_growth_factor(_f): growth sourced by cdm + baryons on the CAMB background (massive neutrinos only in H),
    from the Meszaros growing mode at a = 1e-6; D(z = 0) = 1 (agrees with CLASS to ~1e-9 in LCDM, w0wa, curvature; ~1e-6 with massive neutrinos).
    Not available: get_transfer (with_fnl).
    """
    NAMES = {'omega_b': 'ombh2', 'omega_cdm': 'omch2', 'A_s': 'As', 'n_s': 'ns', 'tau_reio': 'tau', 'T_cmb': 'TCMB', 'Omega_k': 'omk', 'w0_fld': 'w', 'wa_fld': 'wa'}
    SETTINGS = ('output', 'z_max_pk', 'z_pk', 'P_k_max_h/Mpc', 'P_k_max_1/Mpc', 'Omega_Lambda', 'h', 'H0', 'Omega_b', 'Omega_cdm', 'ln10^{10}A_s', 'N_ur', 'm_ncdm', 'N_ncdm')

    def __init__(self): self.pars = {}
    def set(self, *args, **kwargs): [self.pars.update(d) for d in args]; self.pars.update(kwargs)
    def empty(self): self.pars = {}

    def compute(self):
        import camb
        from scipy.integrate import solve_ivp
        from scipy.interpolate import CubicSpline
        p = {k: v if isinstance(v, (str, bool, int, np.integer)) else float(v) for k, v in self.pars.items()} # integer CAMB settings (k_per_logint, ...) stay integers
        h = p['h'] if 'h' in p else p['H0'] / 100.
        c = {self.NAMES.get(k, k): v for k, v in p.items() if k not in self.SETTINGS}
        c['H0'] = 100. * h
        if 'Omega_b' in p: c['ombh2'] = p['Omega_b'] * h**2
        if 'Omega_cdm' in p: c['omch2'] = p['Omega_cdm'] * h**2
        if 'ln10^{10}A_s' in p: c['As'] = np.exp(p['ln10^{10}A_s']) * 1e-10
        n_ncdm = int(p.get('N_ncdm', 1 if p.get('m_ncdm', 0.) > 0. else 0))
        c.update(mnu=p.get('m_ncdm', 0.) * n_ncdm, num_massive_neutrinos=n_ncdm, nnu=p.get('N_ur', 3.044) + 1.0132 * n_ncdm)
        if 'w' in c or 'wa' in c: c['dark_energy_model'] = 'ppf'
        z_pk = [float(z) for z in str(p.get('z_pk', '')).split(',') if z.strip()] + [p.get('z_max_pk', 0.)]
        self.z_pk = np.unique(np.concatenate([np.linspace(0., max(z_pk), 16), z_pk]))[::-1] # CAMB wants decreasing redshifts
        kmax = p.get('P_k_max_1/Mpc', p.get('P_k_max_h/Mpc', 1.) * h)
        pars = camb.set_params(redshifts=self.z_pk, kmax=1.05 * kmax, **c); pars.WantCls = False
        self.results, self._h, self._pk_cache, self.omnuh2 = camb.get_results(pars), h, {}, pars.omnuh2
        self.ombh2, self.omch2, self.omk, self.As, self.ns = pars.ombh2, pars.omch2, pars.omk, pars.InitPower.As, pars.InitPower.ns

        ### Scale-independent growth: D'' + (2 + dlnH/dlna) D' = 3/2 Omega_m(a) D in ln a, Meszaros growing mode 1 + 3y/2 (y = rho_m/rho_r) at a = 1e-6
        lna = np.linspace(np.log(1e-6), 0., 4000); z = np.expm1(-lna)
        R, c_km = self.results, 299792.458; H = np.asarray(R.h_of_z(z)) # 1/Mpc
        om_cb = (self.ombh2 + self.omch2) * (1. + z)**3 * (100. / c_km / H)**2 # Omega_cb(a): the source of CLASS's scale-independent growth (massive neutrinos only in H)
        om_r = R.get_Omega('photon', z[0]) + R.get_Omega('neutrino', z[0]) + R.get_Omega('nu', z[0]) # radiation at a = 1e-6, massive neutrinos included
        Om, dlnH = CubicSpline(lna, om_cb), CubicSpline(lna, np.log(H)).derivative()
        y0 = om_cb[0] / om_r
        sol = solve_ivp(lambda x, u: [u[1], -(2. + dlnH(x)) * u[1] + 1.5 * Om(x) * u[0]], (lna[0], 0.), [1. + 1.5 * y0, 1.5 * y0], t_eval=lna, rtol=1e-10, atol=1e-14, method='DOP853')
        D, dD = sol.y; self._lnD, self._f = CubicSpline(lna, np.log(D / D[-1])), CubicSpline(lna, dD / D)

    def _pk(self, var, k, z):
        """Linear P(k, z) (k in 1/Mpc, P in Mpc^3); below CAMB's kmin (~1e-4/Mpc), P ∝ k^n_s (transfer function -> 1)"""
        if var not in self._pk_cache: self._pk_cache[var] = self.results.get_matter_power_interpolator(nonlinear=False, var1=var, var2=var, hubble_units=False, k_hunit=False, return_z_k=True)
        PK, _, kk = self._pk_cache[var]
        return float(PK.P(z, k)) if k >= kk[0] else float(PK.P(z, kk[0])) * (k / kk[0])**self.ns
    def pk_lin(self, k, z): return self._pk('delta_tot', k, z)
    def pk_cb_lin(self, k, z): return self._pk('delta_nonu', k, z)
    def scale_independent_growth_factor(self, z): return float(np.exp(self._lnD(-np.log1p(z))))
    def scale_independent_growth_factor_f(self, z): return float(self._f(-np.log1p(z)))
    def Hubble(self, z): return float(self.results.h_of_z(z)) # 1/Mpc
    def angular_distance(self, z): return float(self.results.angular_diameter_distance(z)) # Mpc
    def rs_drag(self): return self.results.get_derived_params()['rdrag']
    def h(self): return self._h
    def omega_b(self): return self.ombh2
    def Omega0_cdm(self): return self.omch2 / self._h**2
    def Omega0_k(self): return self.omk
    def Omega_nu(self): return self.omnuh2 / self._h**2
    def Omega0_m(self): return (self.ombh2 + self.omch2 + self.omnuh2) / self._h**2
    def sigma8(self): return float(self.results.get_sigma8_0())
    def get_current_derived_parameters(self, names):
        d = {'Omega_m': self.Omega0_m(), 'h': self._h, 'A_s': self.As, 'n_s': self.ns, 'sigma8': self.sigma8(), 'rs_d': self.rs_drag(), 'Neff': self.results.Params.N_eff}
        return {k: d[k] for k in names}


def camb2017_binary():
    """Path of the CAMB Aug2017 Fortran executable: $PYBIRD_CAMB2017, or <pybird cache>/camb2017/camb (built by build_camb2017)"""
    import os, platformdirs
    return Path(os.environ.get('PYBIRD_CAMB2017', Path(platformdirs.user_cache_dir('pybird', 'pybird')) / 'camb2017' / 'camb'))

def build_camb2017(dest=None):
    """Clone CAMB at tag Aug2017 (the Fortran code of the PT challenge initial conditions) and build its executable with gfortran into dest (default: the pybird cache); returns its path"""
    import subprocess
    dest = Path(dest) if dest else camb2017_binary().parent
    if not (dest / 'Makefile').exists(): subprocess.run(['git', '-c', 'advice.detachedHead=false', 'clone', '-q', '--depth', '1', '--branch', 'Aug2017', 'https://github.com/cmbant/CAMB.git', str(dest)], check=True)
    subprocess.run(['make', 'camb', 'FFLAGS=-O3 -fopenmp -ffast-math -fmax-errors=4 -fallow-argument-mismatch -std=legacy -ffree-line-length-none'], cwd=dest, check=True, capture_output=True) # flags for recent gfortran
    return dest / 'camb'


class Camb2017PT(Camb):
    """PT challenge initial conditions (boltzmann 'camb2017_PTsettings'): P(k) from the CAMB Aug2017 Fortran executable run on the challenge ini
    (pybird/data/camb_params_challenge.ini, T. Nishimichi's site, 2019: N_eff 3.046, YHe 0.2454, tau 0.09, accuracy_boost 4, high-precision transfer,
    k_per_logint 100, Cls on, which moves P by up to 4e-3), with h, omega_b, omega_cdm, A_s, n_s filled in; flat LCDM, massless neutrinos only.
    D, f, H, D_A and r_d come from Camb (CAMB 2) with the ini's physics. Executable: build_camb2017() or $PYBIRD_CAMB2017; ~2 s per call (8 threads).
    Below the tabulated k (1e-4 h/Mpc), P ∝ k^n_s; output precision 5 significant digits."""
    INI = path_script / 'data' / 'camb_params_challenge.ini'
    ALLOWED = {'h', 'H0', 'omega_b', 'omega_cdm', 'Omega_b', 'Omega_cdm', 'A_s', 'ln10^{10}A_s', 'n_s', 'm_ncdm', 'output', 'z_max_pk', 'z_pk', 'P_k_max_h/Mpc', 'P_k_max_1/Mpc', 'Omega_Lambda'}

    def compute(self):
        import subprocess, tempfile
        from scipy.interpolate import CubicSpline
        extra = set(self.pars) - self.ALLOWED
        if extra or float(self.pars.get('m_ncdm', 0.)) > 0.: raise ValueError(f"camb2017_PTsettings: flat LCDM with massless neutrinos only (the challenge ini); unsupported: {sorted(extra) or 'm_ncdm > 0'}")
        pars, self.pars = self.pars, {**{k: v for k, v in self.pars.items() if k != 'm_ncdm'}, 'N_ur': 3.046, 'YHe': 0.2454, 'tau_reio': 0.09, 'T_cmb': 2.7255}
        try: super().compute() # background, growth and r_d with the ini's physics
        finally: self.pars = pars
        binary = camb2017_binary()
        if not binary.exists(): raise FileNotFoundError(f"CAMB Aug2017 executable not found at {binary}: run pybird.cosmo.build_camb2017() or set PYBIRD_CAMB2017")
        zs = sorted({round(float(z), 8) for z in str(self.pars.get('z_pk', '')).split(',') if z.strip()} | {round(float(self.pars.get('z_max_pk', 0.)), 8), 0.}, reverse=True)
        values = {'output_root': 'pb', 'ombh2': self.ombh2, 'omch2': self.omch2, 'hubble': 100. * self._h, 'scalar_amp(1)': self.As, 'scalar_spectral_index(1)': self.ns, 'transfer_num_redshifts': len(zs)}
        for i, z in enumerate(zs): values.update({f'transfer_redshift({i + 1})': z, f'transfer_filename({i + 1})': f'transfer_{i}.dat', f'transfer_matterpower({i + 1})': f'matterpower_{i}.dat'})
        lines = [l for l in self.INI.read_text().splitlines() if not l.split('=')[0].strip().startswith(('transfer_redshift(', 'transfer_filename(', 'transfer_matterpower('))]
        lines = [f'{k} = {values.pop(k)}' if (k := l.split('=')[0].strip()) in values else l for l in lines] + [f'{k} = {v}' for k, v in values.items()]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'HighLExtrapTemplate_lenspotentialCls.dat').symlink_to(binary.parent / 'HighLExtrapTemplate_lenspotentialCls.dat') # read when Cls are on
            (Path(d) / 'pb.ini').write_text('\n'.join(lines) + '\n')
            run = subprocess.run([str(binary), 'pb.ini'], cwd=d, capture_output=True, text=True)
            if run.returncode: raise RuntimeError(f"CAMB Aug2017 failed:\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}")
            tables = {z: np.loadtxt(Path(d) / f'pb_matterpower_{i}.dat').T for i, z in enumerate(zs)} # k [h/Mpc], P [(Mpc/h)^3]
        self._pk2017 = {z: (CubicSpline(np.log(k), np.log(p)), k[0], k[-1]) for z, (k, p) in tables.items()}

    def _pk(self, var, k, z):
        """Linear P(k, z) (k in 1/Mpc, P in Mpc^3) splined from the Aug2017 tables (var ignored: massless neutrinos); only at the computed redshifts."""
        zz = [x for x in self._pk2017 if abs(x - z) < 1e-6]
        if not zz: raise ValueError(f"camb2017_PTsettings: P(k) only at the computed redshifts {sorted(self._pk2017)}, not {z}")
        spline, kmin, kmax = self._pk2017[zz[0]]; q, h3 = k / self._h, self._h**3 # q in h/Mpc
        if q > kmax: raise ValueError(f"k = {q} h/Mpc beyond the tabulated {kmax}")
        return float(np.exp(spline(np.log(q)))) / h3 if q >= kmin else float(np.exp(spline(np.log(kmin)))) * (q / kmin)**self.ns / h3


def HiClass():
    """hi_class (hiclassy, extra: hi_class_public built with ``uv pip install .``) behind the classy interface, for modified gravity 'eftofde' (arXiv:1712.02782).

    Takes PyBird's EFTofDE inputs alpha_B0, alpha_T0 (alpha_V10, alpha_V20 do not enter the linear theory) and w0_fld, wa_fld, and sets hi_class's 'propto_omega'
    (x_k = 1, irrelevant in the quasi-static regime; x_b = -2 alpha_B0 / Omega_DE,0, x_t = alpha_T0 / Omega_DE,0: 2503.04602 footnotes 26-27) with expansion
    'lcdm' or 'wowa'; Omega_DE,0 = 1 - Omega_m from the inputs, iterated once against the computed Omega0_m if they differ by > 1e-5. P(k) is then the MG one (quasi-static to
    <= 7e-5 against the exact-time ODE), but scale_independent_growth_factor(_f) stay GR (background module):
    Cosmo.set_cosmo shifts f by f_MG - f_GR from the ODE. Unstable models raise hi_class's CosmoComputationError.
    """
    from hiclassy import HiClass as _HiClass
    MG = ('alpha_B0', 'alpha_T0', 'alpha_V10', 'alpha_V20')

    class Engine(_HiClass):
        def set(self, *args, **kwargs):
            d = {}; [d.update(a) for a in args]; d.update(kwargs)
            if 'sqrt_Omega_rc' in d: raise ValueError("hi_class engine: modified gravity 'eftofde' only")
            self._mg = {**getattr(self, '_mg', {}), **{k: float(d.pop(k)) for k in MG if k in d}}
            self._de = {**getattr(self, '_de', {}), **{k: float(d.pop(k)) for k in ('w0_fld', 'wa_fld') if k in d}}
            d.pop('Omega_Lambda', None)
            return super().set(d)

        def empty(self): self._mg, self._de = {}, {}; return super().empty()

        def _smg(self, Ode0):
            w0, wa = self._de.get('w0_fld', -1.), self._de.get('wa_fld', 0.); lcdm = (w0, wa) == (-1., 0.)
            xb, xt = (float(v) + 0. for v in (-2. * self._mg.get('alpha_B0', 0.) / Ode0, self._mg.get('alpha_T0', 0.) / Ode0)) # + 0.: no -0.
            super().set({'Omega_Lambda': 0, 'Omega_fld': 0, 'Omega_smg': -1, 'gravity_model': 'propto_omega', 'parameters_smg': f'1., {xb:.17g}, 0., {xt:.17g}, 1.',
                         'expansion_model': 'lcdm' if lcdm else 'wowa', 'expansion_smg': '0.5' if lcdm else f'0.5, {w0:.17g}, {wa:.17g}'})

        def compute(self, *args, **kwargs):
            p = self.pars; h = p['h'] if 'h' in p else p['H0'] / 100.
            m = np.atleast_1d(np.asarray(str(p.get('m_ncdm', 0.)).split(','), dtype=float)).sum() if 'm_ncdm' in p else 0.
            Om = (p['omega_b'] if 'omega_b' in p else p['Omega_b'] * h**2) + (p['omega_cdm'] if 'omega_cdm' in p else p['Omega_cdm'] * h**2)
            Om = (Om + m / 93.14) / h**2
            for _ in range(2): # Omega_DE,0 from the inputs, then from the computed Omega0_m
                self._smg(1. - Om); super().compute(*args, **kwargs)
                if abs(self.Omega0_m() - Om) < 1e-5: break # alpha_i relative error < 1e-5
                Om = self.Omega0_m()

    return Engine()


CLASSY_ENGINES = {'class': None, 'classy': None, 'camb': Camb, 'camb2017_PTsettings': Camb2017PT, 'hi_class': HiClass} # Boltzmann modules with the classy interface (None: classy.Class)


class Cosmo():
    """Linear inputs of a Correlator (P_lin, f, D, H, DA, exact-time coefficients) from a Boltzmann code or an emulator; c is the Correlator config.

    Engines (set_cosmo's module): 'class' (classy), 'camb', 'camb2017_PTsettings', 'hi_class' (classy interface, CLASSY_ENGINES), 'Symbolic',
    'bonici', 'baccoemu', 'CPJ', 'CPJ_custom', or None (cosmo_dict already holds kk, pk_lin, ...). With massive neutrinos P_lin is P_cb.
    """
    def __init__(self, config):
        self.c = config

        if self.c.get('with_bk', False) and self.c.get("with_bk_resum", False): pass
            # add stuff here to accelerate the wiggle -no wiggle split

    def _is(self, module, module_name): # case-insensitive string equality check
        return module.casefold() == module_name.casefold()

    def add_exact_time(self, cosmo, mg=None):
        """Add nonlinear time coefficients to an otherwise linear cosmology.

        Supplying all four coefficients is supported for custom growth models.
        A partial set is rejected because mixing coefficients from different
        backgrounds is not meaningful. Emulator runs currently use EdS values
        in the exact-time kernel format, without computing time integrals.
        """
        result = cosmo.copy()
        if self.c.get("with_emu", False):
            # The emulator uses exact-time-format kernels with EdS coefficients.
            # Keep this path free of NumPy/SciPy integration for jax.jit.
            result.update(G1=1.0, Y1=0.0, G1t=3.0 / 7.0, V12t=1.0 / 7.0)
            return result
        if not self.c.get("with_exact_time", False):
            return result

        if result.get("z") is None and self.c.get("z") is not None:
            result["z"] = self.c["z"]
        if result.get("Omega0_m") is None and result.get("Omega_m") is not None:
            result["Omega0_m"] = result["Omega_m"]
        for target, alias, default in (
            ("w0_fld", "w0", -1.0),
            ("wa_fld", "wa", 0.0),
            ("Omega0_k", "Omega_k", 0.0),
        ):
            if result.get(target) is None:
                result[target] = result.get(alias, default)

        supplied = [key for key in EXACT_TIME_KEYS if result.get(key) is not None]
        if supplied:
            if len(supplied) != len(EXACT_TIME_KEYS):
                missing = [key for key in EXACT_TIME_KEYS if key not in supplied]
                raise ValueError(
                    "Provide either all exact-time coefficients or none; missing "
                    + ", ".join(repr(key) for key in missing)
                    + "."
                )
            return result

        result.update(
            compute_exact_time(result, quintessence=self.c.get("with_quintessence", False), mg=mg)
        )
        return result

    def _add_time_background(self, cosmo, cosmo_dict, engine=None):
        """Fill the exact-time background keys (z, w0_fld, wa_fld, Omega0_k, Omega0_m, f_nu) from cosmo_dict or the engine's backend-specific names."""
        if not (
            self.c.get("with_exact_time", False)
            or self.c.get("with_quintessence", False)
        ):
            return cosmo

        cosmo.setdefault("z", self.c["z"])
        aliases = {
            "w0_fld": ("w0_fld", "w0"),
            "wa_fld": ("wa_fld", "wa"),
            "Omega0_k": ("Omega0_k", "Omega_k"),
        }
        defaults = {"w0_fld": -1.0, "wa_fld": 0.0, "Omega0_k": 0.0}
        engine_parameters = next((p for p in (getattr(engine, name, None) for name in ("c", "cosmo", "pars")) if isinstance(p, dict)), {}) # classy's Class.c is the speed of light, its inputs are in .pars
        engine_parameters = {**engine_parameters, **getattr(engine, '_de', {})} # hi_class engine: w0_fld, wa_fld are kept in ._de, not in .pars
        for target, names in aliases.items():
            if cosmo.get(target) is None:
                cosmo[target] = next(
                    (
                        source[name]
                        for source in (cosmo_dict, engine_parameters)
                        for name in names
                        if source.get(name) is not None
                    ),
                    defaults[target],
                )

        if cosmo.get("Omega0_m") is None:
            if cosmo_dict.get("Omega0_m") is not None:
                cosmo["Omega0_m"] = cosmo_dict["Omega0_m"]
            elif cosmo_dict.get("Omega_m") is not None:
                cosmo["Omega0_m"] = cosmo_dict["Omega_m"]
            elif all(cosmo_dict.get(key) is not None for key in ("omega_b", "omega_cdm", "h")):
                omega_nu = cosmo_dict.get("m_ncdm", 0.0) / 93.14
                cosmo["Omega0_m"] = (
                    cosmo_dict["omega_b"] + cosmo_dict["omega_cdm"] + omega_nu
                ) / cosmo_dict["h"] ** 2
            elif engine is not None and hasattr(engine, "Omega0_m"):
                cosmo["Omega0_m"] = engine.Omega0_m()
            elif engine is not None and hasattr(engine, "get_Omega_m"):
                cosmo["Omega0_m"] = engine.get_Omega_m()
            elif engine is not None and hasattr(engine, "c"):
                cosmo["Omega0_m"] = engine_parameters.get(
                    "Omega_m", engine_parameters.get("omega_cold")
                )
        if cosmo.get("f_nu") is None: # massive-neutrino fraction of the matter: the exact-time source is (1 - f_nu) Omega_m
            if cosmo_dict.get("f_nu") is not None: cosmo["f_nu"] = cosmo_dict["f_nu"]
            elif all(cosmo_dict.get(key) is not None for key in ("omega_b", "omega_cdm")):
                omega_nu = cosmo_dict.get("m_ncdm", 0.0) / 93.14
                cosmo["f_nu"] = omega_nu / (cosmo_dict["omega_b"] + cosmo_dict["omega_cdm"] + omega_nu)
            else: cosmo["f_nu"] = 0.
        return cosmo

    def set_cosmo(self, cosmo_dict, module='class', engine=None, mg=None):
        """Linear cosmology at the Correlator's z: dict with kk (h/Mpc), pk_lin ((Mpc/h)^3; P_cb with massive neutrinos), f, D, H = H(z)/H0, DA = D_A H0/c, ...

        module names the engine (see Cosmo); engine is a precomputed engine object (e.g. a computed CLASS instance), else one is built from cosmo_dict.
        Quintessence and modified gravity (mg) rescale P_lin and shift f by the exact-time growth; with Bk IR resummation, Pnw and Pw are added.
        """
        
        # Handle None cosmo_dict
        if cosmo_dict is None:
            cosmo_dict = {}

        # checking redshift
        if self.c["z"] is None:
            if "z" not in cosmo_dict: raise Exception("Please provide a 'z' in cosmo_dict or when better, when providing options to correlator() through .set({\'z\': z, ...})")
            else:
                self.c["z"] = cosmo_dict["z"]
                cosmo_dict.pop("z")
        else: 
            if "z" in cosmo_dict: 
                if cosmo_dict["z"] != self.c["z"]: raise Exception("The provided z in cosmo_dict is different than the one set in correlator?")
                else: cosmo_dict.pop("z")

        cosmo = {}

        if any(self._is(module, m) for m in CLASSY_ENGINES): # class, or a CAMB wrapper with the classy interface
            Engine = next(E for m, E in CLASSY_ENGINES.items() if self._is(module, m))
            if Engine is not None and self.c["with_fnl"]: raise NotImplementedError("with_fnl needs CLASS transfer functions (get_transfer): not available with CAMB")
            if not engine:
                if Engine is not None: Class = Engine
                else: from classy import Class
                cosmo_dict_local = cosmo_dict.copy()
                if self.c["with_bias"] and "bias" in cosmo_dict: del cosmo_dict_local["bias"] # remove to not pass it to classy that otherwise complains
                if not self.c["with_time"] and "A" in cosmo_dict: del cosmo_dict_local["A"] # same as above
                if self.c["with_redshift_bin"]: zmax = max(self.c["redshift_bin_zz"])
                else: 
                    zmax = self.c["z"]
                M = Class()
                M.set(cosmo_dict_local)
                class_output = 'mPk,mTk' if self.c['with_fnl'] else 'mPk'
                M.set({'output': class_output, 'P_k_max_h/Mpc': 2., 'z_max_pk': zmax, })
                #     'tol_perturbations_integration': 1.e-6, 'tol_background_integration': 1.e-5, 'k_per_decade_for_pk': 200, 'k_per_decade_for_bao': 200})
                M.compute()
            else: M = engine
            
            cosmo["kk"] = geomspace(1.e-5, 2., 512) # logspace(-5, 0, 512)  # k in h/Mpc
            Omega_nu = M.Omega_nu() if callable(M.Omega_nu) else M.Omega_nu # method or property depending on the classy version
            pk = M.pk_cb_lin if Omega_nu > 0. else M.pk_lin # with massive neutrinos, galaxies trace cdm+baryons: P_cb
            cosmo["pk_lin"] = array([pk(k*M.h(), self.c["z"])*M.h()**3 for k in cosmo["kk"]]) # P(k) in (Mpc/h)**3

            if not self.c.get("real_space", self.c["multipole"] == 0): cosmo["f"] = M.scale_independent_growth_factor_f(self.c["z"])
            if not self.c["with_time"]: cosmo["D"] = M.scale_independent_growth_factor(self.c["z"])
            if self.c["with_nonequal_time"]:
                cosmo["D1"] = M.scale_independent_growth_factor(self.c["z1"])
                cosmo["D2"] = M.scale_independent_growth_factor(self.c["z2"])
                cosmo["f1"] = M.scale_independent_growth_factor_f(self.c["z1"])
                cosmo["f2"] = M.scale_independent_growth_factor_f(self.c["z2"])
            if self.c["with_exact_time"] or self.c["with_quintessence"]:
                cosmo["z"] = self.c["z"]
                cosmo["Omega0_m"], cosmo["f_nu"] = M.Omega0_m(), Omega_nu / M.Omega0_m() # the exact-time source uses the cdm+baryon density (1 - f_nu) Omega_m
            # if "w0_fld" in cosmo_dict:
            #     cosmo["w0_fld"] = cosmo_dict["w0_fld"]
            if self.c["with_ap"] or self.c['with_bk_ap']: cosmo["H"], cosmo["DA"] = M.Hubble(self.c["z"]) / M.Hubble(0.), M.angular_distance(self.c["z"]) * M.Hubble(0.)
            if self.c['with_bk_resum']: cosmo['h'] = M.h()

            if self.c["with_fnl"]:
                def D_md(z, zMD=11.2): return M.scale_independent_growth_factor(z) / ( (1.+zMD) * M.scale_independent_growth_factor(zMD) ) # D(z) / (D(z_MD) / a_MD)
                def poisson(k, cc=3.e5): return k**2 * cc**2 / (1.5 * 100.**2 * M.Omega0_m()) # c in km/s; Here k is in units h/Mpc ! So there is no h at denominator
                tdic = M.get_transfer(0.) 
                kpsi = tdic['k (h/Mpc)']
                Tpsi = tdic['psi'] / tdic['psi'][0] 
                ###  Tpsi from scratch: agrees with CLASS above
                # mpk = array([M.pk_lin(k * M.h(), z) * M.h()**3 for k in kpsi])
                # def primordial_ps(k, A_s=M.get_current_derived_parameters(["A_s"])['A_s'], n_s=M.n_s(), kp=0.05/M.h()): return 2. * pi**2 * A_s * k**-3. * (k / kp)**(n_s-1.)  # This is by definition the power spectrum of \cal{R} # Tg_ikvot scale of Planck, divide by h because of units
                # Tpsi = sqrt(mpk / (3/5. * poisson(kpsi) * D_md(z))**2 / primordial_ps(kpsi))
                cosmo["alphain"] = { 'k (h/Mpc)': kpsi, 'alpha': Tpsi * poisson(kpsi) * D_md(self.c['z']) }

        elif self._is(module, 'Symbolic'):

            if not engine: 
                from pybird.symbolic import Symbolic
                M = Symbolic(); M.set(cosmo_dict)
            else: 
                M = engine
            
            # Bk kernels need higher-k support, while two-point FFTLogs benefit
            # from retaining the lower-k endpoint used by the existing demos.
            if self.c['with_bk']:
                cosmo["kk"] = geomspace(1.e-4, 2., 512) # k in h/Mpc
            else:
                cosmo["kk"] = geomspace(1.e-5, 1., 512) # k in h/Mpc
            M.compute(cosmo["kk"], self.c['z'])
            
            cosmo['pk_lin'] = M.pk_lin
            cosmo['D'], cosmo['f'] = M.D, M.f
            if self.c["with_ap"] or self.c['with_bk_ap']: cosmo['H'], cosmo['DA'] = M.H, M.DA
            if self.c['with_bk_resum']: cosmo['h'] = M.c['h']

            if self.c["with_fnl"]:
                def D_md(z, zMD=11.2): return M.get_D(z) / ( (1.+zMD) * M.get_D(zMD) ) # D(z) / (D(z_MD) / a_MD)
                def poisson(k, cc=3.e5): return k**2 * cc**2 / (1.5 * 100.**2 * M.c['Omega_m']) # c in km/s; Here k is in units h/Mpc ! So there is no h at denominator
                def primordial_ps(k, A_s=M.c['A_s'], n_s=M.c['n_s'], kp=0.05/M.c['h']): return 2. * pi**2 * A_s * k**-3. * (k / kp)**(n_s-1.)  # This is by definition the power spectrum of \cal{R} # Tg_ikvot scale of Planck, divide by h because of units
                z, kk, mpk = self.c['z'], cosmo["kk"], cosmo['pk_lin']
                Tpsi = sqrt(mpk / (3/5. * poisson(kk) * D_md(z))**2 / primordial_ps(kk))
                cosmo["alphain"] = { 'k (h/Mpc)': kk, 'alpha': Tpsi * poisson(kk) * D_md(z) }
            
        elif self._is(module, 'bonici'): # ACE + Mapse emulators of CLASS (pybird.bonici)
            if self.c["with_fnl"] or self.c["with_nonequal_time"] or self.c["with_redshift_bin"] or self.c["with_quintessence"]: raise NotImplementedError("bonici: no transfer functions, non-equal time, redshift bins or quintessence")
            if not engine:
                from pybird.bonici import Bonici
                M = Bonici(); M.set(cosmo_dict)
            else: M = engine
            p = M.pybird(self.c["z"], geomspace(1.e-5, 2., 512)) # kk as the CLASS branch
            cosmo["kk"], cosmo["pk_lin"] = p["kk"], p["pk_lin"]
            if not self.c.get("real_space", self.c["multipole"] == 0): cosmo["f"] = p["f"]
            if not self.c["with_time"]: cosmo["D"] = p["D"]
            if self.c["with_exact_time"]: cosmo["z"], cosmo["Omega0_m"], cosmo["f_nu"] = self.c["z"], p["Omega0_m"], p["f_nu"]
            if self.c["with_ap"] or self.c['with_bk_ap']: cosmo["H"], cosmo["DA"] = p["H"], p["DA"]
            if self.c['with_bk_resum']: cosmo['h'] = p['h']

        elif self._is(module, 'baccoemu') or self._is(module, 'bacco'):
            if not engine:
                from pybird.baccoemu import Baccoemu
                M = Baccoemu(); M.set(cosmo_dict)
            else:
                M = engine
            
            cosmo["kk"] = geomspace(1.e-4, 2., 512) # k in h/Mpc
            cosmo['pk_lin'] = M.get_pk_lin(cosmo["kk"], self.c['z'])
            cosmo['D'], cosmo['f'] = M.get_D(self.c['z']), M.get_f(self.c['z']) 
            if self.c["with_ap"] or self.c['with_bk_ap']: cosmo['H'], cosmo['DA'] = M.get_AP(self.c['z'])
            if self.c['with_bk_resum']: cosmo['h'] = M.c['hubble']
        
        elif self._is(module, 'CPJ'):

            def to_Mpc_per_h_jax(_pk, _kk, h):
                ilogpk_ = interp1d(log(_kk), log(_pk), fill_value='extrapolate')
                return exp(ilogpk_(log(_kk*h))) * h**3

            if not engine:
                from pybird.integrated_model_jax import IntegratedModel
                from cosmopower_jax.cosmopower_jax import CosmoPowerJAX as CPJ
                cosmo_dict_local = cosmo_dict.copy()

                M = CPJ(probe='mpk_lin')
                M_growth = IntegratedModel(None, None, None)
                M_growth.restore(self.c["emu_path"] + "/growth_model.h5") 

                if self.c["with_bias"] and "bias" in cosmo_dict: del cosmo_dict_local["bias"] # remove to not pass it to classy that otherwise complains
                # if not self.c["with_time"] and "A" in cosmo_dict: del cosmo_dict_local["A"] # same as above
                # if self.c["with_redshift_bin"]: zmax = max(self.c["redshift_bin_zz"])
                # else: zmax = self.c["z"]
                zmax = self.c["z"]  

            else:
                M, M_growth, cosmo_dict_local = engine.CPJ, engine.growth, engine.cosmo

            try: 
                input_dict_pk = {key: array([cosmo_dict_local[key]]) for key in ["omega_b", "omega_cdm", "n_s", "ln10^{10}A_s", "h"]}
            
            except Exception as e:
                print("the input dict did not build... probably you are missing some of the required cosmo inputs for the emu")
                print("exception:", e) 
                raise
            
            input_dict_pk["z"] = array([self.c["z"]]) 
            
            cosmo["pk_lin"] = array(to_Mpc_per_h_jax(M.predict(input_dict_pk), M.modes, cosmo_dict_local["h"]))
            cosmo["kk"] = array(M.modes)

            ### using LCDM growths and distances for now (until growth emulator is debugged)
            from pybird.symbolic import DA, Hubble, f

            Omega_m = (cosmo_dict_local["omega_cdm"] + cosmo_dict_local["omega_b"]) / cosmo_dict_local["h"]**2

            cosmo["f"] = f(Omega_m, self.c["z"])
            cosmo["H"], cosmo["DA"] = Hubble(Omega_m, self.c["z"]), DA(Omega_m, self.c["z"])

            # if self.c["multipole"] > 0: 
            #     sigma_8s = array([0.8]) # this has no impact on growth- I mistakenly included in training so this is a dummy value
            #     emulator_growth_input = stack([
            #         input_dict_pk["omega_b"],
            #         input_dict_pk["omega_cdm"],
            #         input_dict_pk["n_s"],
            #         sigma_8s,
            #         input_dict_pk["h"],
            #         array([self.c["z"]])
            #     ], axis=1)

            #     D, f, H, DA = M_growth.predict(emulator_growth_input)[0]
            #     cosmo["f"] = f
            # if not self.c["with_time"]: cosmo["D"] = D
            # if self.c["with_ap"]: cosmo["H"], cosmo["DA"] = H, DA

            
        elif self._is(module, 'CPJ_custom'):

            # cd cosmopower_jax/cosmopower_jax/trained_models; git clone https://github.com/cosmopower-organization/mnu.git
            # might need to first: pip install tensorflow
            # make sure that you have CPJ in editable mode: pip install -e .  

            from cosmopower_jax.cosmopower_jax import CosmoPowerJAX as CPJ
            
            def to_Mpc_per_h_jax(_pk, _kk, h):
                ilogpk_ = interp1d(log(_kk), log(_pk), fill_value='extrapolate')
                return exp(ilogpk_(log(_kk*h))) * h**3

            def get_pk_lin_from_cpj_custom(cosmo, kk, z):
                _cosmo = {key: array([cosmo[key]]) for key in ["omega_b", "omega_cdm", "n_s", "ln10^{10}A_s", "m_ncdm"]}
                _cosmo['H0'] = array([cosmo['h'] * 100.])
                _cosmo['z_pk_save_nonclass'] = array([z])
                
                pk = M_pk.predict(_cosmo)
                ndspl = 10
                k_arr = geomspace(1e-4,50.,5000)[::ndspl]
                ls = arange(2,5000+2)[::ndspl]
                dls = ls*(ls+1.)/2./pi
                pk = 10.**array(pk)
                pk =  ((dls)**-1*pk)
                pk = array(to_Mpc_per_h_jax(pk, k_arr, cosmo['h']))
                ipk = interp1d(log(k_arr), log(pk), kind='linear', fill_value='extrapolate')
                pk = exp(ipk(log(kk)))
                return pk
            
            def get_growth(cosmo, z):
                _cosmo = {key: array([cosmo[key]]) for key in ["omega_b", "omega_cdm", "n_s", "ln10^{10}A_s", "m_ncdm"]}
                _cosmo['H0'] = array([cosmo['h'] * 100.])

                z_arr = linspace(0., 20., 5000)

                Hz = M_H.predict(_cosmo)
                H = interp(z, z_arr, Hz) / Hz[0]  

                DAz = M_DA.predict(_cosmo)
                DA = interp(z, z_arr, DAz) * Hz[0]

                s8z = M_s8.predict(_cosmo)
                z_np = np.linspace(0., 20., 5000)                                         # NumPy: fixed grid, never traced
                i = int(np.abs(z_np - z).argmin()); sl = slice(max(i - 25, 0), i + 26)   # +-25 nodes (+-0.1 in z)
                x = np.log(1. + z) - np.log(1. + z_np[sl])                                 # ln a - ln a(z)
                w = np.linalg.pinv(np.stack([x**0, x, x**2, x**3], axis=-1))[1]           # cubic-fit weights for the slope
                f = w @ log(s8z[sl])                                                      # f = d ln sigma8 / d ln a at z

                return H, DA, f
            
            
            if engine:
                cosmo_input = engine.cosmo
                M_pk, M_H, M_DA, M_s8 = engine.CPJ_pk, engine.CPJ_H, engine.CPJ_DA, engine.CPJ_s8
            else:
                cosmo_input = cosmo_dict
                M_pk = CPJ(probe='custom', filename=os.path.join('mnu', 'PK', 'PKL_mnu_v1.npz'), verbose=False)
                M_H = CPJ(probe='custom_log', filename=os.path.join('mnu', 'growth-and-distances', 'HZ_mnu_v1.npz'), verbose=False)
                M_DA = CPJ(probe='custom', filename=os.path.join('mnu', 'growth-and-distances', 'DAZ_mnu_v1.pkl'), verbose=False)
                M_s8 = CPJ(probe='custom', filename=os.path.join('mnu', 'growth-and-distances', 'S8Z_mnu_v1.npz'), verbose=False)
            cosmo['kk'] = geomspace(1e-4, 1, 512)
            kk, z = cosmo['kk'], self.c['z']
            cosmo['pk_lin'] = get_pk_lin_from_cpj_custom(cosmo_input, kk, z) * pcb_over_pm(kk * cosmo_input['h'], z, cosmo_input)  # PKL is P_m: to P_cb
            H, DA, f = get_growth(cosmo_input, z)
            cosmo["H"], cosmo["DA"], cosmo["f"] = H, DA, f
            if self.c['with_bk_resum']: cosmo['h'] = cosmo_input['h']
        
        elif module is None: 
            # no cosmo module -assume you have already input your required pk_lin 
            cosmo = cosmo_dict
        
        # ============================= common  =============================
        cosmo = self._add_time_background(cosmo, cosmo_dict, engine=locals().get("M"))

        if self.c["with_quintessence"]:
            # starting deep inside matter domination and evolving to the total adiabatic linear power spectrum.
            # This does not work in the general case, e.g. with massive neutrinos (okish for minimal mass though)
            # This does not work for 'with_redshift_bin': True. # eventually to code up
            zm = 5. # z in matter domination
            background = (cosmo["Omega0_m"], asarray([self.c["z"], zm]), cosmo["w0_fld"], cosmo["wa_fld"], cosmo["Omega0_k"], cosmo.get("f_nu", 0.))
            Gq, Gm = exact_time(*background, quintessence=True), exact_time(*background)
            Dq, Dm = Gq["D"][0] / Gq["D"][1], Gm["D"][0] / Gm["D"][1]
            Ok, Od, wm = cpl_background(1. / (1. + zm), *background[:1], *background[2:5])
            initial_adiabatic = 1.0 + (1.0 + wm) / (1.0 - 3.0 * wm) * Od / (1. - Ok - Od)
            cosmo["pk_lin"] *= Dq**2 / Dm**2 * initial_adiabatic**2 # 1611.07966 eq. (4.15)
            cosmo["f"] = Gq["f"][0]

        if mg is not None: # modified gravity: GR Boltzmann P_lin rescaled by (D_MG / D_GR)^2, both from the same ODE start deep in matter domination
            # (a0 = 1e-3, where MG and DE are negligible), f shifted by f_MG - f_GR; an unstable EFTofDE background (nu < 0 at some time) gives NaN (logp -> -BIG)
            background = (cosmo["Omega0_m"], cosmo["z"], cosmo["w0_fld"], cosmo["wa_fld"], cosmo["Omega0_k"], cosmo.get("f_nu", 0.)) # curvature refused by exact_time
            Gmg, Ggr = exact_time(*background, mg=mg), exact_time(*background)
            gr = sum(asarray([abs(v) for k, v in mg.items() if k != "model"] or [0.])) == 0. # all couplings off: exactly GR, whatever nu
            stable = (mg_nu_min(cosmo["Omega0_m"], cosmo["w0_fld"], cosmo["wa_fld"], mg) >= 0.) | gr
            native = module is not None and self._is(module, 'hi_class') # hi_class: P_lin already MG; its f is the GR background one (HiClass docstring)
            if native and mg["model"] != "eftofde": raise ValueError("hi_class engine: modified gravity 'eftofde' only")
            cosmo["pk_lin"] = cosmo["pk_lin"] * (1. if native else (Gmg["D"] / Ggr["D"])**2) * where(stable, 1., nan)
            if cosmo.get("f") is not None: cosmo["f"] = cosmo["f"] + Gmg["f"] - Ggr["f"]
            for key in ("Pnw", "Pw"): # a smooth/wiggle split from the GR spectrum: rescaled likewise
                if cosmo.get(key) is not None and not native: cosmo[key] = cosmo[key] * (Gmg["D"] / Ggr["D"])**2

        cosmo = self.add_exact_time(cosmo, mg=mg)
        
        if self.c["with_bk"] and self.c["with_bk_resum"]:
            cosmo["kk"], cosmo["pk_lin"], cosmo["Pnw"], cosmo['Pw'] = get_smooth_wiggle(
                cosmo["kk"], cosmo["pk_lin"], h=cosmo['h'],
                method=self.c["bk_resum_smoothing"],
            )

        return cosmo


@lru_cache(maxsize=None)
def _pcb_over_pm_table():
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'cpj_pcb_over_pm.npz'))
    return np.log(d['k_Mpc']), d['z'], d['ratio'], float(d['f_nu'])

def pcb_over_pm(k_Mpc, z, cosmo):
    """P_cb / P_m at k (1/Mpc), z for one massive neutrino: CLASS table at m_ncdm = 0.06 eV, r - 1 scaled by f_nu / f_nu,fid
    (within 6e-5 of CLASS over the P-ACT +-3 sigma box); for CPJ_custom, whose PKL is the total-matter P_m. cosmo: omega_b, omega_cdm, m_ncdm (default 0.06 eV)."""
    lnk, zt, r, fnu0 = _pcb_over_pm_table()
    i = int(np.clip(np.searchsorted(zt, z) - 1, 0, len(zt) - 2)); t = (z - zt[i]) / (zt[i + 1] - zt[i]); rz = (1. - t) * r[i] + t * r[i + 1]  # z is static
    on = cosmo.get('m_ncdm', 0.06) / 93.14; fnu = on / (cosmo['omega_b'] + cosmo['omega_cdm'] + on)
    return 1. + (interp(log(k_Mpc), array(lnk), array(rz - 1.))) * fnu / fnu0

def get_smooth_wiggle_gauss(k, pk_lin, h=None, kcut_min=8.e-3, kcut_max=1.01, kfilt_min=8.e-4, kfilt_max=1., n_int=512):

    """Wiggle/no-wiggle split by 1D Gaussian filtering in log k (1509.02120, App. A), with sigma(k) and a normalising reference spectrum (2407.04660).

    Adapted from https://github.com/ThomasBakx/cobra/blob/main/cobra/Utils/no_wiggle_power.py; fixed trapezoidal grid of n_int nodes in log10 q,
    the filtered P kept on [kcut_min, kcut_max] only. k in h/Mpc, P in (Mpc/h)^3; h is unused (common interface with the DST split).
    Returns (k, pk_lin, P_nw, P_w = pk_lin - P_nw).
    """

    kfilt_min, kfilt_max = minimum(kfilt_min, k[0]), maximum(kfilt_max, k[-1])

    def _interp(kk, pk, k_out=None, kmin=kfilt_min, kmax=kfilt_max, nk=512): 
        if k_out is None: k_out = geomspace(kmin, kmax, nk)
        return k_out, exp(interp1d(log(kk), log(pk), fill_value="extrapolate", kind='linear')(log(k_out)))
    
    # Let spectrum to cover integral domain
    k_ext, pk_ext = _interp(k, pk_lin)
    ipk_ext = interp1d(log10(k_ext), pk_ext, kind='cubic')

    # Reference spectrum for normalisation. It is fixed and loaded once from package data.
    k_ref, pk_ref = _load_gaussian_reference()
    k_ref_ext, pk_ref_ext = _interp(k_ref, pk_ref)
    ipk_ref = interp1d(log10(k_ref_ext), pk_ref_ext, kind='cubic')

    # Compute Gaussian damping
    lk = log10(k_ext)
    sigma = 0.005 + 0.45*exp(-0.9*(lk + 0.15)**2) * (1/(1 + exp(8*(lk + 0.5))))

    # Grid for trapzeoid integration
    lq = linspace(log10(kfilt_min), log10(kfilt_max), int(n_int))

    ### Gauss-legendre quadrature (not much gain)
    # from pybird.utils import gauss_lobatto
    # nodes, weights = gauss_lobatto(2*n_int)
    # nodes, weights = nodes[n_int:], weights[n_int:]
    # lq_min, lq_max = log10(kfilt_min), log10(kfilt_max)
    # Δq = (lq_max - lq_min) 
    # lq = lq_min + Δq * nodes - 1e-16

    # Vectorized Gaussian kernel G(lk, lq)
    # shape broadcasting: [n_lk, 1] vs [1, n_int]
    sigma_col = sigma[:, None]
    G = (1.0 / (abs(sigma_col) * sqrt(2.0 * pi))) * exp(-0.5 * ((lq[None, :] - lk[:, None]) / sigma_col) ** 2)
    
    # Normalised pk
    ratio = ipk_ext(lq) / ipk_ref(lq) # shape: [n_int]
    
    # Convolution via trapezoidal rule over lq (axis=1), then rescale by P_ref(lk)
    conv = trapz(G * ratio[None, :], x=lq, axis=1)  # shape: [n_lk]
    # conv = Δq * einsum('m,km->k', weights, G * ratio[None, :]) # Gauss-legendre
    pk_nw = conv * ipk_ref(lk)          # shape: [n_lk]

    # Stich back asymptotes
    mask = (k_ext >= kcut_min) & (k_ext <= kcut_max)
    pk_nw = where(mask, pk_nw, pk_ext)  

    ### scipy quadrature (non-jax)
    # from scipy import quad_vec
    # mask = (k_ext >= kcut_min) & (k_ext <= kcut_max)
    # k_cut = k_ext[mask]
    # lk = log10(k_cut)
    # sigma = 0.005 + 0.45*exp(-0.9*(lk + 0.15)**2) * (1/(1 + exp(8*(lk + 0.5))))
    # def integrand(lq): return (1/(abs(sigma)*sqrt(2*pi))) * ipk_ext(lq)/ipk_ref(lq) * exp(-0.5*((lq - lk)/sigma)**2)
    # P_cut =  quad_vec(integrand, log10(kfilt_min), log10(kfilt_max), norm='max', points=[-2.0, 0.0])[0]
    # P_cut *= ipk_ref(lk)
    # pk_nw = pk_ext.copy()
    # pk_nw[mask] = P_cut

    _, pk_nw = _interp(k_ext, pk_nw, k_out=k)

    return k, pk_lin, pk_nw, pk_lin-pk_nw




def get_smooth_wiggle_dst(kk, pk, h=0.68, kmax=1., alpha_rs=1.0):
    """Wiggle/no-wiggle split by discrete sine transform smoothing (1003.3999; details 2004.10607); kk in h/Mpc, pk in (Mpc/h)^3.

    Returns (kk, pk, P_nw, P_w), the wiggles evaluated at alpha_rs * kk; kmax is unused.
    """
    kp = linspace(1e-7, 7.0, 2**16)  # [1/Mpc]
    ilogpk = interp1d(log(kk * h), log(pk / h**3), kind='linear', fill_value="extrapolate") # Build log P(k) interpolator in physical units (Mpc^3)
    lnkpk = log(kp) + ilogpk(log(kp))
    harmonics = dst(lnkpk, type=2, norm='ortho')
    odd, even = harmonics[::2], harmonics[1::2]
    n_odd = odd.shape[0]
    nn = arange(n_odd)
    nobao = concatenate([arange(0, 120), arange(240, n_odd)]) # Keep [0..119] and [240..n_odd)
    kind = 'cubic2' if is_jax else 'cubic'
    f_odd_all  = interp1d(nn, odd,  kind=kind)
    f_even_all = interp1d(nn, even, kind=kind)
    smooth_odd_at_nobao  = f_odd_all(nobao)
    smooth_even_at_nobao = f_even_all(nobao)
    f_odd_nobao  = interp1d(nobao, smooth_odd_at_nobao,   kind=kind)
    f_even_nobao = interp1d(nobao, smooth_even_at_nobao,  kind=kind)
    smooth_odd  = f_odd_nobao(nn)
    smooth_even = f_even_nobao(nn)
    smooth_harmonics = stack((smooth_odd, smooth_even), axis=1).reshape(-1) # Re-interleave [odd0, even0, odd1, even1, ...]
    smooth_lnkpk = dst(smooth_harmonics, type=3, norm='ortho') # Inverse transform (DST-III) to smooth log(P(k) * k)
    smooth_pk = exp(smooth_lnkpk) / kp
    wiggle_pk = exp(ilogpk(log(kp))) - smooth_pk
    spk = interp1d(kp, smooth_pk, bounds_error=False)(kk * h) * h**3 # (Mpc/h)**3
    wpk = interp1d(kp, wiggle_pk, bounds_error=False)(alpha_rs * kk * h) * h**3 # (Mpc/h)**3 # wiggle rescaling
    return kk, pk, spk, wpk


def get_smooth_wiggle(k, pk, h=None, method="gaussian"):
    """Smooth/wiggle split for the Bk IR resummation, method 'gaussian' or 'dst' (option bk_resum_smoothing): (k, pk, P_nw, P_w)."""
    if method == "gaussian":
        return get_smooth_wiggle_gauss(k, pk, h=h)
    if method == "dst":
        return get_smooth_wiggle_dst(k, pk, h=h)
    raise ValueError("Unknown smooth/wiggle method: %s" % method)
