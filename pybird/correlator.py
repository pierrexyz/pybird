from pybird.module import *
import warnings
from pybird.common import co
from pybird.bk_common import AP_MULTIPOLES, bk_Common, binning_multipoles, internal_multipoles, loop_matrix_name, loop_matrix_ext_name, LOOP_GRID, LOOP_GRID_EXT
# from pybird.bird import Bird
from pybird.bk_bird import Bispectrum as Bird
from pybird.nonlinear import NonLinear
from pybird.bk_treelevel import bk_TreeLevel
from pybird.bk_nonlinear import bk_NonLinear
from pybird.bk_projection import bk_Projection
from pybird._binning import binning_spec, bk_binning_spec, config_binning, resample_window
from pybird.bk_ap import bk_AP
from pybird.resum import Resum
from pybird.projection import Projection
# from pybird.projection_bk import Projection_bk
from pybird.fourier import FourierTransform
from pybird.uvsub import UVSub
from pybird.cosmo import Cosmo, get_smooth_wiggle
from pybird.utils import _get_path_cache, get_data_path
from pybird.fnl import Fnl

_WITH_STOCH_DEPRECATION_WARNED = False


from pybird.exact_time import MG_MODELS
PYBIRD_COSMO = ('vsmear2', *dict.fromkeys(k for v in MG_MODELS.values() for k in v)) # cosmology-like inputs of PyBird alone (not Boltzmann parameters): vsmear2 = vsmear^2 [Mpc/h]^2 of the redshift smearing; the MG parameters (option 'mg')

class Correlator(object):
    """EFT predictions of the power spectrum, correlation function and bispectrum multipoles of biased tracers (or matter).

    Usage: ``set(config)`` (options: `info()`), then ``compute(cosmo_dict)`` (bias-independent templates, the slow step),
    then ``get(bias)`` or ``getmarg(bias, names)`` (fast contractions). The engines (`co`, `nonlinear`, `resum`, `projection`,
    the Bk engines) are built at `set()`, whose option values persist across calls; `bird` holds the templates of the last `compute()`.
    """

    def __init__(self, config_dict=None, load_engines=True):

        self.cosmo_catalog = {
            "pk_lin": Option("pk_lin", (list, ndarray),
                description="Linear matter power spectrum in [Mpc/h]^3",
                default=None) ,
            "kk": Option("kk", (list, ndarray),
                description="k-array in [h/Mpc] on which pk_lin is evaluated",
                default=None) ,
            "f": Option("f", (float, list, ndarray),
                description="Scale independent growth rate (for RSD). Automatically set to 0 for \'output\': \'m__\'.",
                default=None) ,
            "h": Option("h", float,
                description="Reduced Hubble parameter. Required to construct a DST smooth/wiggle split from a directly supplied linear power spectrum.",
                default=None) ,
            "bias": Option("bias", dict,
                description="EFT parameters in dictionary to specify as \
                    (\'eft_basis\': \'eth\'): 2211.17130, app. D.4 - for \'bPk,bBk\' \
                    (\'eft_basis\': \'eftoflss\') \\{ \'b1\'(a), \'b2\'(a), \'b3\'(a), \'b4\'(a), \'cct\', \'cr1\'(b), \'cr2\'(b), \'ce0\'(d), \'ce1\'(d), \'ce2\'(d)] \\} \
                    (\'eft_basis\': \'westcoast\') \\{ \'b1\'(a), \'c2\'(a), \'c4\'(a), \'b3\'(a), \'cct\', \'cr1\'(b), \'cr2\'(b), \'ce0\'(d), \'ce1\'(d), \'ce2\'(d)] \\} \
                    (\'eft_basis\': \'eastcoast\') \\{ \'b1\'(a), \'bt2\'(a), \'bG2\'(a), \'bGamma3\'(a), \'c0\', \'c2\'(b), \'c4\'(c), \'ce0\'(d), \'ce1\'(d), \'ce2\'(d)] \\} [2004.10607, eq. (2.23)] \
                    (\'eft_basis\': \'pbj\'): as \'eastcoast\', with counterterm -2 (c0 + c2 f mu^2 + c4 f^2 mu^4) k^2 P11 [2207.14784, eq. (2.9)] \
                    if (a): \'b\' in \'output\'; (b): \'multipole\'>=2; (d): \'with_stoch\' is True ",
                default=None) ,
            "H": Option("H", (float, list, ndarray),
                description="Hubble parameter by H_0. To specify if \'with_ap\' is True.",
                default=None) ,
            "DA": Option("DA", (float, list, ndarray),
                description="Angular distance times H_0. To specify if \'with_ap\' is True.",
                default=None) ,
            "z": Option("z", (float, list, ndarray),
                description="Effective redshift(s). To specify if \'with_time\' is False or \'with_exact_time\' is True.",
                default=None) ,
            "D": Option("D", (float, list, ndarray),
                description="Scale independent growth function. To specify if \'with_time\' is False, e.g., \'with_nonequal_time\' or \'with_redshift_bin\' is True.",
                default=None) ,
            "A": Option("A", float,
                description="Amplitude rescaling, i.e, A = A_s / A_s^\\{fid\\}. Default: A=1. If \'with_time\' is False, can in some ways be used as a fast parameter.",
                default=None) ,
            "Omega0_m": Option("Omega0_m", (float, list, ndarray),
                description="Fractional matter abundance at present time. To specify if \'with_exact_time\' is True.",
                default=None) ,
            "Omega0_k": Option("Omega0_k", (float, list, ndarray),
                description="Fractional curvature abundance at present time for exact-time evolution.",
                default=0.) ,
            "w0_fld": Option("w0_fld", float,
                description="Dark energy equation of state parameter. To specify in presence of dark energy if \'with_exact_time\' is True (otherwise w0 = -1).",
                default=-1.) ,
            "wa_fld": Option("wa_fld", (float, list, ndarray),
                description="CPL dark energy evolution parameter for exact-time evolution. Default: wa = 0.",
                default=0.) ,
            "G1": Option("G1", (float, list, ndarray),
                description="Exact-time second-order density coefficient. Usually computed by Cosmo.",
                default=None) ,
            "Y1": Option("Y1", (float, list, ndarray),
                description="Exact-time third-order density coefficient. Usually computed by Cosmo.",
                default=None) ,
            "G1t": Option("G1t", (float, list, ndarray),
                description="Exact-time second-order velocity coefficient. Usually computed by Cosmo.",
                default=None) ,
            "V12t": Option("V12t", (float, list, ndarray),
                description="Exact-time third-order velocity coefficient. Usually computed by Cosmo.",
                default=None) ,
            "Dz": Option("Dz", (list, ndarray),
                description="Scale independent growth function over redshift bin. To specify if \'with_redshift_bin\' is True.",
                default=None) ,
            "fz": Option("fz", (list, ndarray),
                description="Scale independent growth rate over redshift bin. To specify if \'with_redshift_bin\' is True.",
                default=None) ,
            "rz": Option("rz", (list, ndarray),
                description="Comoving distance in [Mpc/h] over redshift bin. To specify if \'with_redshift_bin\' or if \'output\':\'w\'.",
                default=None) ,
            "D1": Option("D1", float,
                description="Scale independent growth function at redshift z1. To specify if \'with_nonequal_time\' is True.",
                default=None) ,
            "D2": Option("D2", float,
                description="Scale independent growth function at redshift z2. To specify if \'with_nonequal_time\' is True.",
                default=None) ,
            "f1": Option("f1", float,
                description="Scale independent growth rate at redshift z1. To specify if \'with_nonequal_time\' is True.",
                default=None) ,
            "f2": Option("f2", float,
                description="Scale independent growth rate at redshift z2. To specify if \'with_nonequal_time\' is True.",
                default=None) ,
            "pk_lin_2": Option("pk_lin_2", (list, ndarray),
                description="Alternative linear matter power spectrum in [Mpc/h]^3 replacing \'pk_lin\' in the internal loop integrals (and resummation)",
                default=None) ,
            "Pnw": Option("P11", (list, ndarray),
                description="No-wiggle linear matter power spectrum in [Mpc/h]^3",
                default=None) ,
            "Pw": Option("P11", (list, ndarray),
                description="Wiggle linear matter power spectrum in [Mpc/h]^3",
                default=None) ,
            "Sigma2": Option("Sigma2", (float, list, ndarray),
                description="IR-resummation damping exponent Sigma^2",
                default=None) ,
            "deltaSigma2": Option("deltaSigma2", (float, list, ndarray),
                description="IR-resummation damping exponent delta Sigma^2",
                default=None) ,
            "alphain": Option("alphain", dict,
                description="transfer function for fnl",
                default=None) ,
            "vsmear2": Option("vsmear2", float,
                description="Squared residual Gaussian redshift-error scale vsmear^2 in [Mpc/h]^2 (fiducial coordinates), used if 'with_redshift_smearing'",
                default=0.) ,
        }

        self.c_catalog = {
            "output": Option("output", str, ["bPk", "bCf", "mPk", "mCf", "bmPk", "bmCf", "bBk", "mBk", "bPk,bBk", "mPk,mBk"],
                description="Correlator: biased tracers / matter / biased tracers-matter -- power spectrum / correlation function.",
                default="bPk") ,
            "real_space": Option("real_space", bool,
                description="Set the growth rate f to zero and compute only the Pk and Bk monopoles.",
                default=False) ,
            "multipole": Option("multipole", int, [0, 1, 2, 3],
                description="Number of Pk multipoles. 1: monopole. 2: monopole + quadrupole. 3: monopole + quadrupole + hexadecapole. 0 is a deprecated alias for real_space=True.",
                default=2) ,
            "z": Option("z", float,
                description="Effective redshift.",
                default=None) ,
            "km": Option("km", float,
                description="Inverse tracer spatial extension scale in [h/Mpc].",
                default=0.7) ,
            "kr": Option("kr", float,
                description="Inverse velocity product renormalization scale in [h/Mpc].",
                default=0.25) ,
            "nd": Option("nd", float,
                description="Mean galaxy density",
                default=3e-4) ,
            "kmin": Option("kmin", float,
                description="kmin in [h/Mpc] for \'output\': \'_Pk\', to be chosen between [1e-4, 1e-3]. ",
                default=0.001) ,
            "kmax": Option("kmax", float,
                description="kmax in [h/Mpc] for \'output\': \'_Pk\'",
                default=0.25) ,
            "with_bias": Option("with_bias", bool,
                description="Bias (in)dependent evalution. Automatically set to False for \'with_time\': False.",
                   default=False) ,
            "eft_basis": Option("eft_basis", str,
                description="Basis of EFT parameters: \'eth\' (default), \'eftoflss\', \'westcoast\', \'eastcoast\', or \'pbj\'. See cosmology command \'bias\' for more details.",
                default="eth") ,
            "with_stoch": Option("with_stoch", bool,
                description="Deprecated. Include or remove stochastic contributions through their EFT coefficients instead.",
                   default=True) ,
            "with_nnlo_counterterm": Option("with_nnlo_counterterm", bool,
                description="With next-to-next-to-leading counterterm k^4 pk_lin.",
                default=False) ,
            "with_nnlo_stoch": Option("with_nnlo_stoch", bool,
                description="Include s42 and s44, the k^4 mu^2 and k^4 mu^4 noise templates normalized by km^2 kr^2 nd and kr^4 nd.",
                default=False),
            "with_tidal_alignments": Option("with_tidal_alignments", bool,
                description="With tidal alignements: bq * (\\mu^2 - 1/3) \\delta_m ",
                default=False) ,
            "with_time": Option("with_time", bool,
                description="Time (in)dependent evaluation. For \'with_redshift_bin\': True, automatically set to False.",
                default=True) ,
            "with_exact_time": Option("with_exact_time", bool,
                description="Exact time dependence or EdS approximation.",
                default=False) ,
            "with_quintessence": Option("with_quintessence", bool,
                description="Clustering quintessence.",
                default=False) ,
            "mg": Option("mg", str, list(MG_MODELS),
                description="Modified gravity in the exact-time coefficients and the linear growth (arXiv:1712.02782, 2211.12523): 'eftofde' (cosmology inputs alpha_B0, alpha_T0, alpha_V10, alpha_V20, alpha_i ∝ Omega_DE) or 'ndgp' (sqrt_Omega_rc). Forces 'with_exact_time'; with a Boltzmann module, P_lin is rescaled by (D_MG/D_GR)^2 from deep in matter domination.",
                default=None) ,
            "with_nonequal_time": Option("with_nonequal_time", bool,
                description="Non equal time correlator. Automatically set \'with_time\' to False ",
                default=False) ,
            "z1": Option("z1", float,
                description="Redshift z_1 for non equal time correlator.",
                default=None) ,
            "z2": Option("z2", float,
                description="Redshift z_2 for non equal time correlator.",
                default=None) ,
            "with_resum": Option("with_resum", bool,
                description="Apply IR-resummation.",
                default=True) ,
            "optiresum": Option("optiresum", bool,
                description="True: Resumming only with the BAO peak. False: Resummation on the full correlation function. Default: False, True for 'Cf' outputs.",
                default=False) ,
            "xdata": Option("xdata", (list, ndarray),
                description="Array of k [h/Mpc] (or s [Mpc/h]) on which to output the correlator. If \'with_binning\' is True, please provide the central k (or s). If not, it can be bin-weighted k (or s). If no \'xdata\' provided, output is on internal default array. ",
                default=None) ,
            "with_binning": Option("with_binning", bool,
                description="Apply binning for linear-spaced bins.",
                default=False) ,
            "binsize": Option("binsize", float,
                description="size of the bin (shorthand for binning = {'binsize': binsize}).",
                default=None) ,
            "binning": Option("binning", dict,
                description="Output binning (with_binning; pybird/_binning.py): 'binsize' (bins centred on xdata) or 'edges' ((N+1,) or (2, N)); 'boxsize' [Mpc/h] for the discrete modes of a periodic box (L, or (Lx, Ly, Lz) with Lx = Ly, line of sight z: a cubic box measured in fiducial coordinates); 'scheme': 'smooth' (continuous shells; default without boxsize), 'radial' (distinct |q| of the box modes, directions averaged) or 'modes' (the box modes with their mu: P_4 leaks into P_0, P_2; default with boxsize); 'method': 'quadrature' (Gauss-Legendre, default for 'smooth') or 'window' (a matrix on arr_p of spacing 'dp', forced by 'radial', 'modes'). In a likelihood, the data's bPk/binning takes precedence.",
                default=None) ,
            "with_ap": Option("wity_AP", bool,
                description="Apply Alcock Paczynski effect. ",
                default=False) ,
            "with_redshift_smearing": Option("with_redshift_smearing", bool,
                description="Damp the anisotropic P (and B) by the line-of-sight redshift-error kernel D(k mu) = D_PDF(k mu) exp(-(k mu vsmear)^2/2) per field, in observed coordinates, before multipole projection. ",
                default=False) ,
            "redshift_smearing_pdf": Option("redshift_smearing_pdf", dict,
                description="Measured line-of-sight velocity-error PDF: {'dv': [km/s], 'pdf': [(km/s)^-1]}. ",
                default=None) ,
            "ap_n_GL": Option("ap_n_GL", int,
                description="Number of Gauss-Legendre nodes on mu in [0, 1] for the Alcock-Paczynski angular integration (4: P4 x 0.9961 at q = 1, up to 2.9% of max|P4| at (qperp, qpar) = (1.03, 0.96); 6: 0.4%; P0, P2 are much less sensitive).",
                default=4) ,
            "H_fid": Option("H_fid", float,
                description="Hubble parameter by H_0. To specify if \'with_ap\' is True.",
                default=None) ,
            "D_fid": Option("D_fid", float,
                description="Angular distance times H_0. To specify if \'with_ap\' is True.",
                default=None) ,
            "with_survey_mask": Option("with_survey_mask", bool,
                description="Apply survey mask. Automatically set to False for \'output\': \'_Cf\'.",
                default=False) ,
            "survey_mask_arr_p": Option("survey_mask_arr_p", (list, ndarray, np.ndarray),
                description="Mask convolution array for \'output\': \'_Pk\'.",
                default=None) ,
            "survey_mask_dp": Option("survey_mask_dp", float,
                description="The survey mask (arr_p, mat_kp) is resampled at set() on a uniform arr_p of this spacing [h/Mpc] if its own is finer (spline adjoint, pybird/_binning.resample_window; 0.005, that of the internal k grid, costs Delta chi^2 < 1e-4 for the mean of 1000 Gpc^3 boxes). 0: keep the stored arr_p.",
                default=0.005) ,
            "survey_mask_mat_kp": Option("survey_mask_mat_kp", (list, ndarray, np.ndarray),
                description="Mask convolution matrix for \'output\': \'_Pk\'.",
                default=None) ,
            "with_fibercol": Option("with_fibercol", bool,
                description="Apply fiber collision effective window corrections.",
                default=False) ,
            "with_wedge": Option("with_wedge", bool,
                description="Rotate multipoles to wedges",
                default=False) ,
            "wedge_mat_wl": Option("wedge_mat_wl", (list, ndarray),
                description="multipole-to-wedge rotation matrix",
                default=None) ,
            "with_redshift_bin": Option("with_redshift_bin", bool,
                description="Account for the galaxy count distribution over a redshift bin.",
                default=False) ,
            "redshift_bin_zz": Option("redshift_bin_zz", (list, ndarray),
                description="Array of redshift points inside a redshift bin.",
                default=None) ,
            "redshift_bin_nz": Option("redshift_bin_nz", (list, ndarray),
                description="Galaxy counts distribution over a redshift bin.",
                default=None) ,
            "accboost": Option("accboost", int, [1, 2, 3],
                description="Sampling accuracy boost factor. Default k sampling: dk ~ 0.005 (k<0.3), dk ~ 0.01 (k>0.3). ",
                default=1) ,
            "fftaccboost": Option("fftaccboost", int, [1, 2, 3, 4],
                description="FFTLog accuracy boost factor: NFFT = 256 * fftaccboost. Default: 1, 4 for 'Cf' outputs.",
                default=1) ,
            "fftbias": Option("fftbias", float,
                description="real power bias for fftlog decomposition of pk_lin (usually to keep to default value)",
                default=-1.6) ,
            "renorm_cutoff": Option("renorm_cutoff", (float, int),
                description="Renormalization cutoff in [h/Mpc] for O(k^2) UV matching. Use -1 for Lambda -> infinity (no matching) and 0 for full UV subtraction.",
                default=-1.) ,
            "keep_loop_pieces_independent": Option("keep_loop_pieces_independent", bool,
                description="keep the loop pieces 13 and 22 independent (mainly for debugging)",
                default=False) ,
            "with_emu": Option("with_emu", bool,
                description="Use emulator",
                default=False) ,
            "emu_path": Option("emu_path", str,
                description="Path to emulators",
                default=str((get_data_path()).resolve())),
            # ======================== Bispectrum options ========================
            "bk_basis": Option("bk_basis", str, ['legendre', 'sh', 'tripoSH'],
                description="Bispectrum output basis; with_bk_tripoSH is a legacy alias.", default='legendre'),
            "bk_sh_multipole": Option("bk_sh_multipole", list,
                description="Real tilde-B spherical harmonics, in requested order: (0,0), (2,0), (2,1), (2,2).",
                default=[{'l': 0, 'm': 0}]),
            "bk_multipole": Option("bk_multipole", list,
                description="Bispectrum Legendre multipoles to compute in a list of dictionary, e.g., [{\'l\': 0, \'mu_i\': 1}, {\'l\': 2, \'mu_i\': 1}] correspond to the monopole and the quadrupole weighted by Legendre_2(mu_1)",
                default=[{'l': 0, 'mu_i': 1}]) ,
            "k123": Option("k123", (list, ndarray),
                description="Central triple (k1, k2, k3) for Nt external bins: shape (3,Nt). This needs to be provided. ",
                default=None) ,
            "k123_eff": Option("k123_eff", (list, ndarray),
                description="Effective triple (k1, k2, k3) for Nt external bins: shape (3,Nt). This is optional as it can be inferred internally from k123 (central triples). ",
                default=None) ,
            "with_bk_tripoSH": Option("with_bk_tripoSH", bool, 
                description="Output the bispectrum in the tripoSH basis", 
                default=False) ,
            "bk_tripoSH_multipole": Option("bk_tripoSH_multipole", list,
                description="Bispectrum TripoSH multipoles to compute in a list of dictionary, e.g., [{\'l1\': 0, \'l2\': 0, \'L\': 0}, {\'l1\': 1, \'l2\': 1, \'L\': 0}, ]",
                default=[{'l1': 0, 'l2': 0, 'L': 0}]) ,
            "k12": Option("k12", (list, ndarray),
                description="Central pair (k1, k2) for Nt external bins: shape (2,Nt). This needs to be provided if \'with_bk_tripoSH\' is True. ",
                default=None) ,
            "k12_eff": Option("k12_eff", (list, ndarray),
                description="Effective pair (k1, k2) for Nt external bins: shape (2,Nt). This is optional as it can be inferred internally from k12 (central pairs). ",
                default=None) ,
            "bk_loop_matrix_path": Option("bk_loop_matrix_path", list,
                description="Paths of loop matrices for the internal bispectrum Legendre multipoles. Defaults to the matrices of the loop grid bk_common.LOOP_GRID for the basis and bk_accboost in the PyBird cache (Mbisp_<multipole>_<map>_<nodes>.h5, release loop-matrices-v1, install with pybird-download-matrices); Legendre with bk_kmax > 0.21 (e.g. a Bk window with bk_survey_mask_pmax up to 0.30): [default, extension] per multipole, the extension (Mbisp_<multipole>_k3slope_kmax0p31_16_7_9_ext.h5, bk_common.LOOP_GRID_EXT, bk_accboost = 1) stitched to the default matrices. An entry may be such a list: a file followed by its extensions (attributes pb_loop_grid_base, pb_rows). Explicit paths must carry a 'pb_loop_grid' attribute (k3_slope or k2_axis map). Explicit paths may come in any order: they are matched to the internal multipoles by their 'l', 'mu_i' attributes (extra entries are ignored); quadrupole binning, AP, windows and TripoSH projections can require all three leg components.",
                default=None) ,
            "with_bk_tree_level": Option("with_bk_tree_level", bool,
                description="Calculate bispectrum only at tree level",
                default=False) ,
            "with_exact_tree_tripoSH": Option("with_exact_tree_tripoSH", bool,
                description="Use exact (analytic) tree-level B211 for tripoSH basis, bypassing intermediate spline",
                default=False) ,
            "with_bk_nnlo": Option("with_bk_nnlo", bool, 
                description="Compute or not nnlo terms for the bispectrum", 
                default=False) ,
            "with_bk_stoch_loop": Option("with_bk_stoch_loop", bool,
                description="Add the mixed one-loop stochastic bispectrum sum_i P_1L^{g x eps}(k_i, mu_i) / nbar (template Bstloop, from the Pk loop rows; amplitudes Bs2, Bs3, Bs5 and, with bk_stoch_loop_cubic = 'linear', Bs3a). Pk loop layouts Nloop = 12, 22, 35 (EdS with or without time, exact time); in a Bk-only run the Pk loop table is computed internally; the internal Pk grid (kmax) is extended to the Bk legs",
                default=False) ,
            "bk_stoch_loop_cubic": Option("bk_stoch_loop_cubic", str, ["linear", "exact"],
                description="Cubic channel of Bstloop, row b1 b3: (b1 Bs3 + Bs3a)/2 with Bs3a = g3 (s1 - b1 e) an independent amplitude ('linear', analytically marginalisable) or that product ('exact', bilinear in Bb3/Bb8 and Be1/Be5)",
                default="linear") ,
            "bk_merge_templates": Option("bk_merge_templates", bool,
                description="Sum the one-loop bispectrum templates (loops, counterterms, NNLO) multiplying the same bias monomial into one template Bloop, f folded in (lossless, faster); False keeps the per-diagram templates, needed for per-diagram outputs (get(what=...), getmarg(diagram=...))",
                default=True) ,
            "with_bk_resum": Option("with_bk_resum", bool,
                description="Apply IR-resummation for the bispectrum",
                default=True) ,
            "bk_resum_smoothing": Option("bk_resum_smoothing", str, ["gaussian", "dst"],
                description="Smooth/wiggle split used for bispectrum IR-resummation.",
                default="gaussian") ,
            "bk_resum_method": Option("bk_resum_method", str, ["iso", "aniso"],
                description="Bispectrum BAO damping. 'iso': angle-averaged Sigma_tot^2 on every leg, undamped internal loop legs (2206.08327). 'aniso': Sigma_tot^2(mu_i) on each external leg (1804.05080): tree level (and fNL) on the angular grid, the templates multiplying external P (loops, counterterms, NNLO, k-dependent stochastic terms) by per-triangle 4x4 operators on their L <= 2 components (bk_resum.py; forces the four internal components); internal loop legs undamped. 'aniso' falls back to 'iso' with 'with_exact_tree_tripoSH' (no angular grid).",
                default="aniso") ,
            "with_bk_ap": Option("with_bk_ap", bool,
                description="Apply Alcock Paczynski effect on the bispectrum. ",
                default=False) ,
            "with_bk_ap_method": Option("with_bk_ap_method", str, ["linear", "tree:integral loop:linear"],
                description="Bispectrum AP: exact isotropic dilation and first-order warping with input L>=4 neglected. The default retains the angular tree integral; 'linear' also applies the linear operator to tree templates.",
                default="tree:integral loop:linear") ,
            "with_bk_binning": Option("with_bk_binning", bool, 
                description="bin or not the bispectrum", 
                default=False) ,    
            "bk_survey_mask_mono_only": Option("bk_survey_mask_mono_only", bool,
                description="If with_bk_survey_mask is True and only monopole is requested, do not expand bk_multipole to include quadrupoles for the survey mask.",
                default=False) ,
            "bk_survey_mask": Option("bk_survey_mask", dict,
                description="Window dictionary (pybird._bk_window): arr_k, arr_p, mat_kp (array, or path of an HDF5 file read lazily), basis ('legendre' or 'tripoSH'), binned, and input/output_multipoles ((l, mu_i) on the labelled legs of arr_p / arr_k). The separate array options are legacy aliases.",
                default=None),
            "bk_survey_mask_pmax": Option("bk_survey_mask_pmax", float,
                description="Legendre window: keep the input triangles with all sides <= pmax (the internal grid then stops at pmax + 0.01); None: the largest output side + 0.1. The neglected weight of a Minerva-like window on a tree-level model is ~1e-4 of B0 at +0.2, ~1e-3 at +0.13 and ~4e-3 at +0.1 (outputs up to k = 0.12).",
                default=None),
            "bk_loop_spline_method": Option("bk_loop_spline_method", str, ["cubic", "linear"],
                description="Interpolation method for internal bispectrum splines.",
                default="cubic") ,
            "bk_accboost": Option("bk_accboost", int,
                description="Accuracy boost of the internal grids. Tree level: Legendre, 1 gives (20, 11, 18) nodes, 3943 triangles (Delta chi^2 ~ 0.13 at the 90th percentile of a Stage IV ensemble), 2 gives (23, 12, 19), 5226 triangles (~ 0.05); TripoSH, (27, 11, 23), 6589 triangles (chain ~ 0.11), or (29, 12, 26), 8748 (~ 0.05). Loops: the default loop matrices (bk_common.LOOP_GRID): Legendre (12, 7, 9) (Delta chi^2 ~ 0.15) or (12, 7, 10) (~ 0.09), TripoSH (13, 6, 12) (~ 0.16) or (14, 6, 12) (~ 0.13).",
                default=1) ,
            "bk_kmin": Option("bk_kmin", float,
                description="Bk kmin in [h/Mpc] of the internal triple grid used for intermediate spline, that of the loop matrices by default (their grid then contains the tree-level one). Default values are fine-tuned for optimal interpolation accuracy with reduced number of grid nodes (hence fast): don't touch this option except if you know what you are doing. ",
                default=1.e-3) ,
            "bk_kmax": Option("bk_kmax", float,
                description="Bk kmax in [h/Mpc] for internal triple grid used for intermediate spline. Default values are fine-tuned for optimal interpolation accuracy with reduced number of grid nodes (hence fast): don't touch this option except if you know what you are doing. ",
                default=0.21) ,
            "bk_dk_intern": Option("bk_dk_intern", float,
                description="Grid spacing in [h/Mpc] controlling the sparsity of the internal spline grid used for the bispectrum tree-level calculation: n = round((bk_kmax - bk_kmin)/bk_dk_intern) (21 by default), times per-axis ratios (bk_common.TREE_GRID, optimised on a Stage IV ensemble: Legendre (20, 11, 18) nodes by default, TripoSH (27, 11, 23), see bk_accboost). Larger values give a coarser grid.",
                default=0.01) ,
            "bk_binsize": Option("bk_binsize", float,
                description="Bk bin size used to infer k123_eff from k123 or for binning. Not strictly neccessary to provide as it can be inferred from k123 (central triples). Shorthand for bk_binning = {'binsize': bk_binsize}.",
                default=None) ,
            "bk_binning": Option("bk_binning", dict,
                description="Bk triangle binning (Legendre; with_bk_binning, and k123_eff; pybird/_binning.py): 'binsize' (default: inferred from k123) or shell 'edges' (Nshell+1,); 'boxsize' [Mpc/h] for the discrete modes of a periodic box; 'scheme': 'smooth' (continuous shells, default without boxsize) or 'radial' (legs 1, 2 on the distinct |q| of the box modes, closure angle continuous; default with boxsize; 'modes' falls back to it). Cached grid-to-bin operator. In a likelihood, the data's bBk/binning takes precedence.",
                default=None) ,
            "with_bk_survey_mask": Option("with_bk_survey_mask", bool,
                description="Apply the bispectrum window mixing matrix (including its output binning).",
                default=False) ,
            "bk_survey_mask_arr_k": Option("bk_survey_mask_arr_k", (list, ndarray, np.ndarray),
                description="Mask convolution outer array for \'output\': \'_Bk\'.",
                default=None) ,
            "bk_survey_mask_arr_p": Option("bk_survey_mask_arr_p", (list, ndarray, np.ndarray),
                description="Mask convolution inner array for \'output\': \'_Bk\'.",
                default=None) ,
            "bk_survey_mask_mat_kp": Option("bk_survey_mask_mat_kp", (list, ndarray, np.ndarray),
                description="Mask convolution matrix for \'output\': \'_Bk\'.",
                default=None) ,
            "with_bk_irsub": Option("with_bk_irsub", bool,
                description="subtract IR pieces from individual bispectrum diagrams. Benign (ie. no effect) on the full loop due to IR cancellation. ",
                default=False) ,
            "with_bk_uvsub_tadpole": Option("with_bk_uvsub_tadpole", bool,
                description="Apply the tadpole UV subtraction at O(k^0) (ie. zero-lag fields) to every bispectrum multipole. Keep it to True for consistent renormalisation. ",
                default=True) ,
            "with_fnl": Option("with_fnl", bool,
                description="with non-Gaussianity. To provide in the bias dict: \'fnl_(fnl_shape)\', \'Bg1_(fnl_shape)\', where \'fnl_shape\' is an option to specify to : \'eq\', \'or\', or \'lo\'",
                default=False) ,
            "fnl_shape": Option("fnl_shape", list,
                description="Type of non-Gaussianity: \'eq\' (equilateral), \'or\' (orthogonal), or \'lo\' (local)",
                default=["eq"]) ,
            "with_bfnl_from_collapse": Option("with_bfnl_from_collapse", bool,
                description="Get nonlocal biases b1fnl and b2fnl as function of b1, b5 from spherical collapse model. Default: \'True\'",
                default=True) ,
        }

        if config_dict is not None: self.set(config_dict, load_engines=load_engines)


    def info(self, description=True):
        """Print the configuration options (for `set`) and the cosmology inputs (for `compute`), with descriptions and defaults if `description`"""

        for on in ['config', 'cosmo']:

            print ("\n")
            if on == 'config':
                print ("Configuration commands [.set(config_dict)]")
                print ("----------------------")
                catalog = self.c_catalog
            elif on == 'cosmo':
                print ("Cosmology commands [.compute(cosmo_dict)]")
                print ("------------------")
                catalog = self.cosmo_catalog

            for (name, config) in zip(catalog, catalog.values()):
                if config.list is None: print("\'%s\': %s" % (name, typename(config.type)))
                else: print("\'%s\': %s ; options: %s" % (name, typename(config.type), config.list))
                if description:
                    print ('    - %s' % config.description)
                    print ('    * default: %s' % config.default)

    
    def set(self, config_dict, load_engines=True):
        """Read and validate the options, derive the dependent ones, list the required EFT parameters and build the engines.

        Args:
            config_dict: options (see `info()`); unknown keys raise, and values persist across `set()` calls.
            load_engines: build the engines (default True); Bk loop matrices missing from the cache are downloaded.
        """

        # Reading config provided by user
        self.__read_config(config_dict)

        # Setting no-optional config
        self.c["smin"] = 1.
        self.c["smax"] = 1000.

        # Checking for config conflict
        self.__is_config_conflict() 

        # Setting list of EFT parameters required by the user to provide later
        self.__set_eft_parameters_list()

        # Loading PyBird engines
        self.load_engines(load_engines=load_engines)

    
    def load_engines(self, load_engines=True):
        """Build `co` (`bk_Common`) and, if `load_engines`, the engines the options need.

        Pk: NonLinear, Resum, UVSub, Projection (or the emulator); redshift smearing; Bk: bk_Projection, bk_TreeLevel, bk_AP,
        bk_NonLinear, bk_ResumAniso; Fnl. The Bk loop matrices are resolved first (downloaded if missing): they fix the loop grid.
        """
        if load_engines and self.c['with_bk'] and not self.c['with_bk_tree_level']: # the loop grid is read from the matrices, so resolve them first
            from pybird.loop_matrices import ensure_loop_matrix, loop_grid_spec, order_loop_matrices
            self.c['bk_loop_matrix_path'] = [str(ensure_loop_matrix(path)) if isinstance(path, (str, os.PathLike)) else [str(ensure_loop_matrix(p)) for p in path] for path in self.c['bk_loop_matrix_path']] # a list: a file and its extensions
            self.c['bk_loop_matrix_path'] = order_loop_matrices(self.c['bk_loop_matrix_path'], self._bk_matrix_multipoles) # the internal order depends on the options (requested first, then AP/binning; a Legendre window: AP_MULTIPOLES)
            bk_loop_grid = loop_grid_spec(self.c['bk_loop_matrix_path'])
            if bk_loop_grid is None: raise ValueError(f"Bispectrum loop matrices {self.c['bk_loop_matrix_path']} carry no 'pb_loop_grid' attribute: matrices from releases without it are no longer supported.")
            if float(self.c['bk_kmax']) > bk_loop_grid['kmax'] + 1e-9: warnings.warn(f"bk_kmax = {float(self.c['bk_kmax']):g} exceeds the kmax {bk_loop_grid['kmax']:g} of the loop matrices: the one-loop terms are clipped beyond it (not extrapolated).")
        else: bk_loop_grid = None
        self.co = bk_Common(Nl=self.c["multipole_model"], kmin=self.c["kmin"], kmax=self.c["kmax"], km=self.c["km"], kr=self.c["kr"], nd=self.c["nd"], eft_basis=self.c["eft_basis"],
            halohalo=self.c["halohalo"], with_cf=self.c["with_cf"], with_time=self.c["with_time"], accboost=self.c["accboost"], optiresum=self.c["optiresum"],
            exact_time=self.c["with_exact_time"], quintessence=self.c["with_quintessence"], with_uvmatch_k2=self.c["with_uvmatch_k2"],
            with_emu=self.c["with_emu"], with_tidal_alignments=self.c["with_tidal_alignments"], nonequaltime=self.c["with_common_nonequal_time"], keep_loop_pieces_independent=self.c["keep_loop_pieces_independent"],
            with_pk=self.c["with_pk"], 
            with_bk=self.c["with_bk"], 
            bk_basis=self.c['bk_basis'], sh_multipole=self.c['bk_sh_multipole'],
            bk_kmin=self.c['bk_kmin'], bk_kmax=self.c['bk_kmax'], bk_dk=self.c['bk_dk_intern'], # for internal k123 triples / k12 pairs
            bk_multipole=self.c['bk_multipole'], k123_cen=self.c['k123'], k123_eff=self.c['k123_eff'], # legendre multipoles
            with_bk_binning = self.c['with_bk_binning'], 
            with_bk_tripoSH=self.c['with_bk_tripoSH'], tripoSH_multipole=self.c['bk_tripoSH_multipole'], k12_cen=self.c['k12'], k12_eff=self.c['k12_eff'], # TripoSH multipoles
            with_bk_survey_mask=self.c['with_bk_survey_mask'], with_exact_tree_tripoSH=self.c['with_exact_tree_tripoSH'], bk_loop_spline_method=self.c['bk_loop_spline_method'], bk_survey_mask_mono_only=self.c['bk_survey_mask_mono_only'], bk_loop_grid=bk_loop_grid, bk_accboost=self.c['bk_accboost'],
            with_bk_ap=self.c['with_bk_ap'], with_bk_ap_method=self.c['with_bk_ap_method'], with_redshift_smearing=self.c['with_redshift_smearing'], with_bk_resum_aniso=self.c['with_bk_resum_aniso'], with_bk_tree_level=self.c['with_bk_tree_level'], with_fnl=self.c['with_fnl'], with_bk_nnlo=self.c['with_bk_nnlo'], bk_merge_templates=self.c['bk_merge_templates'],
            bk_stoch_loop=self.c['bk_stoch_loop_cubic'] if self.c['with_bk'] and self.c['with_bk_stoch_loop'] else None,
            )
        if self.co.with_bk and self.co.bk_stoch_loop: # the Pk loop rows feed Bstloop (bk_treelevel.STLOOP_ROWS), P2 for the leg quadrupoles (leg coverage: bk_TreeLevel)
            if self.co.Nloop not in (12, 22, 35) or self.c['with_tidal_alignments'] or self.c['keep_loop_pieces_independent']: raise NotImplementedError("'with_bk_stoch_loop' supports the Pk loop layouts Nloop = 12, 22 and 35 (no tidal alignments, no independent loop pieces); got Nloop = %d." % self.co.Nloop)
            if any(m['l'] == 2 for m in self.co.bk_multipole) and self.co.Nl < 2: raise ValueError("'with_bk_stoch_loop': the Bk quadrupoles need the Pk quadrupole loop rows (multipole >= 2).")

        if load_engines:
            self.smearing = None
            if self.c['with_redshift_smearing']: # D_PDF(q) tabulated up to the largest internal (observed) wavenumber
                from pybird.redshift_smearing import RedshiftSmearing
                kmax = max([float(self.co.k[-1])] + ([float(npmax(self.co._k123)), float(npmax(self.co._k123_low))] if self.c['with_bk'] else []))
                self.smearing = RedshiftSmearing(self.c['redshift_smearing_pdf'], aH_fid=100. * self.c['H_fid'] / (1. + self.c['z']), qmax=1.05 * kmax)
            if self.c['with_pk']:
                if self.c["with_emu"]:
                    from pybird.emulator import Emulator
                    self.emulator = Emulator(self.c["emu_path"], co=self.co)
                else: 
                    self.nonlinear = NonLinear(load_matrix=True, save_matrix=True, NFFT=256*self.c["fftaccboost"], fftbias=self.c["fftbias"], co=self.co) 
                    self.resum = Resum(co=self.co)
                if self.c['with_uvmatch_k2']: self.uvsub = UVSub(self.nonlinear, renorm_cutoff=self.c['renorm_cutoff'], co=self.co)
                self.projection = Projection(self.c["xdata"],
                    with_ap=self.c["with_ap"], H_fid=self.c["H_fid"], D_fid=self.c["D_fid"], n_GL=self.c["ap_n_GL"], smearing=self.smearing,
                    with_survey_mask=self.c["with_survey_mask"], survey_mask_arr_p=self.c["survey_mask_arr_p"], survey_mask_mat_kp=self.c["survey_mask_mat_kp"],
                    with_binning=self.c['binning_spec'] is not None, binning=self.c['binning_spec'],
                    fibcol=self.c["with_fibercol"],
                    with_wedge=self.c["with_wedge"], wedge_mat_wl=self.c["wedge_mat_wl"],
                    with_redshift_bin=self.c["with_redshift_bin"], redshift_bin_zz=self.c["redshift_bin_zz"], redshift_bin_nz=self.c["redshift_bin_nz"],
                    co=self.co)
                # if self.c["with_nnlo_counterterm"]: self.nnlo_counterterm = NNLO_counterterm(co=self.co)
            if self.co.with_bk and self.co.bk_stoch_loop and not self.c['with_pk']: # Bk-only: an internal Pk loop table for Bstloop
                self.nonlinear = NonLinear(load_matrix=True, save_matrix=True, NFFT=256*self.c["fftaccboost"], fftbias=self.c["fftbias"], co=self.co)
                if self.c['with_uvmatch_k2']: self.uvsub = UVSub(self.nonlinear, renorm_cutoff=self.c['renorm_cutoff'], co=self.co)
            if self.c["with_bk"]:
                # Projection sets effective coordinates before the other Bk engines use co.
                self.bk_projection = bk_Projection(
                    k123_cen=self.c['k123'], k12_cen=self.c['k12'], dk=self.c['bk_binsize'],
                    keff_def='k1-k2' if self.c['with_bk_tripoSH'] else 'k1-k2-k3',
                    precompute_high_grid_binning=True, precompute_tripoSH=True, co=self.co,
                    with_bk_survey_mask=self.c['with_bk_survey_mask'],
                    survey_mask=self.c['bk_survey_mask'], binning=self.c.get('bk_binning_spec'))
                self.bk_treelevel = bk_TreeLevel(with_ap=self.c["with_bk_ap"] and not self.co.linear_ap_tree, H_fid=self.c["H_fid"], D_fid=self.c["D_fid"], tree_level=self.c["with_bk_tree_level"],
                    smearing=None if self.co.linear_ap_tree else self.smearing, resum_aniso=self.c['with_bk_resum_aniso'], co=self.co) # tree level: exact smearing on its angular grid (unless the tree takes the linear AP)
                if self.c['with_bk_ap']: self.bk_ap = bk_AP(self.co, self.c['H_fid'], self.c['D_fid'])
                if self.c['with_redshift_smearing']: # other templates: L <= 2 operator on their triangle grids
                    from pybird.redshift_smearing import BispectrumSmearing
                    grids = {k.shape[-1]: k for k in [self.bk_treelevel.k123, self.bk_treelevel.k123_stoch] + ([] if self.c['with_bk_tree_level'] else [self.co.k123_loop, self.co._k123])}
                    self.bk_smearing = BispectrumSmearing(self.smearing, list(grids.values()), self.co)
                if not self.c['with_bk_tree_level']: self.bk_nonlinear = bk_NonLinear(matrix_path=self.c["bk_loop_matrix_path"], renorm_cutoff=self.c['renorm_cutoff'], uvsub_tadpole=self.c['with_bk_uvsub_tadpole'], co=self.co)
                if self.c['with_bk_resum_aniso']: # templates multiplying the external legs: on the loop and stochastic grids
                    from pybird.bk_resum import bk_ResumAniso
                    self.bk_resum = bk_ResumAniso(list({k.shape[-1]: k for k in [self.bk_treelevel.k123_stoch] + ([] if self.c['with_bk_tree_level'] else [self.co.k123_loop])}.values()), self.co)
                self.bk_projection.set_output(
                    tree_level=self.c['with_bk_tree_level'], with_fnl=self.c['with_fnl'],
                    with_nnlo=self.c['with_bk_nnlo'])
                if self.c['with_bk_resum'] and not hasattr(self, 'resum'): self.resum = Resum(co=self.co)
                # if self.c["with_bk_survey_mask"]: self.bk_survey_mask = {'k': self.c['bk_survey_mask_arr_k'], 'p': self.c['bk_survey_mask_arr_p'], 'mat_lmkp': self.c['bk_survey_mask_mat_kp']}
                
            if self.c["with_fnl"]: 
                self.fnl = [Fnl(fnl_shape, co=self.co) for fnl_shape in self.c["fnl_shape"]]
        return 
        
    def bk_loops(self, bird):
        """one-loop templates multiplying the external legs bird.P1, P2, P3: loops and their subtractions, counterterms, NNLO"""
        self.bk_nonlinear.multiply(bird)
        if self.c["with_bk_irsub"]: self.bk_nonlinear.IRsub(bird)
        if self.c["with_bk_uvsub_tadpole"]: self.bk_nonlinear.UVsub_tadpole(bird)
        if self.c["with_bk_uvmatch_k2"]: self.bk_nonlinear.UVmatch_k2(bird)

    def compute(self, cosmo_dict=None, cosmo_module=None, cosmo_engine=None, do_core=True, do_survey_specific=True):
        """Compute the bias-independent templates at one cosmology (the slow step); results in `bird`.

        Args:
            cosmo_dict: PyBird inputs (`kk`, `pk_lin`, `f`, `H`, `DA`...: see `info()`), or, with `cosmo_module`, the parameters of the Boltzmann code.
            cosmo_module: name of the Boltzmann engine to call (e.g. 'class', 'camb', 'Symbolic', 'bonici': `cosmo.Cosmo.set_cosmo`).
            cosmo_engine: an external engine instance already computed, read through `cosmo_module`.
            do_core: Pk: compute the loops and the IR resummation.
            do_survey_specific: Pk: apply the redshift bin, AP, fibre collisions, window or binning or interpolation to `xdata`, and wedges.

        PyBird-only inputs (`PYBIRD_COSMO`: vsmear2, modified-gravity parameters) are not passed to the Boltzmann code.
        """
        mg = None if self.c["mg"] is None else {"model": self.c["mg"], **{k: (cosmo_dict or {})[k] for k in MG_MODELS[self.c["mg"]] if (cosmo_dict or {}).get(k) is not None}}
        if cosmo_dict:
            if not cosmo_module:
                cosmo_dict_local = Cosmo(config=self.c).add_exact_time(cosmo_dict, mg=mg)
            else: # cosmo parameters to be passed to cosmo_module called internally 
                cosmo_class = Cosmo(config = self.c)
                boltzmann = {k: v for k, v in cosmo_dict.items() if k not in PYBIRD_COSMO or (k in ('alpha_B0', 'alpha_T0') and str(cosmo_module).casefold() == 'hi_class')} # PyBird-only inputs are not Boltzmann parameters (hi_class takes the EFTofDE ones)
                cosmo_dict_local = cosmo_class.set_cosmo(boltzmann, module=cosmo_module, engine=cosmo_engine, mg=mg)
                cosmo_dict_local.update({k: cosmo_dict[k] for k in PYBIRD_COSMO if k in cosmo_dict})
        
        elif cosmo_module and cosmo_engine: 
            cosmo_dict_local = {}
            cosmo_class = Cosmo(config = self.c)
            cosmo_dict_class = cosmo_class.set_cosmo(cosmo_dict, module=cosmo_module, engine=cosmo_engine, mg=mg)
            cosmo_dict_local.update(cosmo_dict_class)
        
        else: raise Exception('provide \'cosmo_dict\' of PyBird inputs or \'cosmo_dict\' of cosmological parameters to be passed either to a \'cosmo_module\' (name of the Boltzmann solver) to be called internally, or to an external \'cosmo_engine\' (Boltzmann solver)')
        
        self.__read_cosmo(cosmo_dict_local)
        self.__is_cosmo_conflict()
        
        if self.c["with_bias"]: 
            self.__is_bias_conflict()
            if self.c['with_emu']: self.c['with_bias'] = False # no such option when emulator is on since there is no speed gain (resummation is already emulated)
        
        if self.c['with_bk'] and self.c['with_bk_resum']:
            if self.cosmo['Pnw'] is None or self.cosmo['Pw'] is None:
                if self.c['bk_resum_smoothing'] == 'dst' and self.cosmo['h'] is None:
                    raise ValueError(
                        "Please provide 'h' to construct the DST smooth/wiggle split, "
                        "or provide 'Pnw' and 'Pw' directly."
                    )
                _, _, self.cosmo['Pnw'], self.cosmo['Pw'] = get_smooth_wiggle(
                    self.cosmo['kk'], self.cosmo['pk_lin'], h=self.cosmo['h'],
                    method=self.c['bk_resum_smoothing'],
                )
            self.cosmo['Sigma2'], self.cosmo['deltaSigma2'] = self.resum.BAOFilters(self.cosmo['kk'], self.cosmo['pk_lin'], G1=self.cosmo.get('G1')) # fftlog
        if self.c['with_fnl']: 
            for j, _ in enumerate(self.c["fnl_shape"]): self.fnl[j].set_cosmo(self.cosmo)

        # self.bird = Bird(self.cosmo, with_bias=self.c["with_bias"], eft_basis=self.c["eft_basis"], with_stoch=self.c["with_stoch"], with_nnlo_counterterm=self.c["with_nnlo_counterterm"], co=self.co)
        self.bird = Bird(cosmology=self.cosmo, with_bias=self.c["with_bias"], eft_basis=self.c["eft_basis"], with_stoch=self.c["with_stoch"], with_nnlo_counterterm=self.c["with_nnlo_counterterm"], 
                            with_bk_tree_level=self.c['with_bk_tree_level'], with_bk_resum=self.c['with_bk_resum'], bk_resum_method=self.c['bk_resum_method'] if self.c['with_bk_resum_aniso'] else 'iso', with_bk_nnlo=self.c['with_bk_nnlo'], # real space (f = 0): Sigma_tot^2(mu) = its average, the iso legs exactly (bk_ResumAniso does not run) 
                            with_fnl=self.c['with_fnl'], fnl_shape=self.c['fnl_shape'], 
                            with_nnlo_stoch=self.c['with_nnlo_stoch'],
                            co=self.co)
        self.bird.vsmear2 = self.cosmo['vsmear2']
        
        if self.c['with_pk']: 
            if do_core:
                if self.c["with_fnl"]: self.bird.Pfnl = array([self.fnl[j].P11fnl() for j, _ in enumerate(self.c["fnl_shape"])]) # this need to be computed before self.bird.setPsCfl()
                if self.c["with_nnlo_counterterm"]: self.bird.Pnnlo = self.co.k**4 * self.bird.P11 # same: used by setPsCf() and setPsCfl()
                if not self.c["with_emu"]:
                    self.nonlinear.PsCf(self.bird)
                    if self.c['with_uvmatch_k2']: self.uvsub.UVPsCf(self.bird)
                    if self.c["with_bias"]: self.bird.setPsCf(self.bias)
                    else: 
                        self.bird.setPsCfl()
                    if self.co.with_bk and self.co.bk_stoch_loop and not self.c['with_bk_resum']: self.bk_treelevel.makeBstloop(self.bird, self.bird.Ploopl, self.co.k) # fixed-order rows
                    if self.c["with_resum"]: self.resum.PsCf(self.bird, setCf=self.c["with_cf"]) 
                    if self.co.with_bk and self.co.bk_stoch_loop and self.c['with_bk_resum']: self.bk_treelevel.makeBstloop(self.bird, self.bird.Ploopl, self.co.k) # the resummed rows, before the survey operations
                else: # with emulator
                    self.bird.setPsCfl(with_loop_and_cf=False) # tree-level and counterterms (no emulator, fast)
                    if not self.c["with_resum"]: self.emulator.setPsCfl(bird=self.bird, kk=self.cosmo["kk"], pk=self.cosmo["pk_lin"], time=False, make_params=True) # emulated unresummed loops
                    else: self.emulator.PsCf_resum(self.bird, self.cosmo["kk"], self.cosmo["pk_lin"], f=self.cosmo["f"], time=False, make_params=True) # emulated resummed loops
            
            if do_survey_specific:
                if self.c["with_redshift_bin"]: self.projection.redshift(self.bird, self.cosmo["rz"], self.cosmo["Dz"], self.cosmo["fz"], pk=self.c["output"])
                if self.c["with_ap"] or self.c["with_redshift_smearing"]: self.projection.AP(self.bird, q=None if self.c["with_ap"] else (1., 1.)) # smearing acts on the same observed (k, mu) grid
                if self.c["with_fibercol"]: self.projection.fibcolWindow(self.bird)
                if self.c["with_survey_mask"]: self.projection.Window(self.bird)
                elif self.c['binning_spec'] is not None: self.projection.xbinning(self.bird) # no binning if 'with_survey_mask' since the mask should account for it.
                elif self.c["xdata"] is not None: self.projection.interpolate(self.bird)
                if self.c['multipole_model'] > self.c['multipole']: self.projection.truncate(self.bird, self.c['multipole']) # back to the measured multipoles
                if self.c["with_wedge"]: self.projection.Wedges(self.bird)
            
        if self.c['with_bk']:
            if self.co.bk_stoch_loop and not self.c['with_pk'] and do_core: # Bk-only: the Pk loop rows computed internally (UV-subtracted, resummed with the Bk), for Bstloop only
                self.nonlinear.PsCf(self.bird)
                if self.c['with_uvmatch_k2']: self.uvsub.UVPsCf(self.bird)
                self.bird.setPsCfl()
                if self.c['with_bk_resum']: self.resum.PsCf(self.bird, setCf=False)
                self.bk_treelevel.makeBstloop(self.bird, self.bird.Ploopl, self.co.k)
            self.bk_treelevel.Bisp(self.bird)
            if self.c['with_bk_resum_aniso']:
                lo = self.bk_treelevel.stloop_lo() # with Bstloop: the k^0 legs take the one-loop tree factor (D48 (b))
                if self.co.bk_merge is not None: self.bird.Bstoch2 = self.bk_resum.apply_legs(self.bird, self.bk_treelevel.Mstoch2_kept(), self.bk_treelevel.k123_stoch, lo=lo) # closed form (linear in the legs)
                else: self.bk_resum.apply(self.bird, lambda b: self.bk_treelevel.makeBstoch2(*self.bk_treelevel.k123_stoch, b), ['Bstoch2'], self.bk_treelevel.k123_stoch, lo=lo) # 7 runs (reference)
            if self.c["with_fnl"]:
                for j, _ in enumerate(self.c["fnl_shape"]):
                    self.bk_treelevel.makeB211(self.bird, fnl=self.fnl[j], idx_fnl_shape=j)
            if not self.c["with_bk_tree_level"] and self.co.bk_merge is not None: # merged templates: leg classes once, then the legs (closed-form aniso damping)
                self.bk_nonlinear.loops_merged(self.bird, irsub=self.c['with_bk_irsub'], uvsub_tadpole=self.c['with_bk_uvsub_tadpole'])
                if self.c['with_bk_resum_aniso']: self.bird.Bloop = self.bk_resum.apply_merged(self.bird, self.bk_nonlinear.combine_merged, self.bird.bk_C, self.co.k123_loop)
                else: self.bk_nonlinear.multiply_merged(self.bird)
                del self.bird.bk_C
            elif not self.c["with_bk_tree_level"]:
                self.bk_nonlinear.contract(self.bird)
                if self.c['with_bk_resum_aniso']: self.bk_resum.apply(self.bird, self.bk_loops, ['B222', 'B321_I', 'B321_II', 'B411', 'Bctr1', 'Bctr2'] + (['Bnnlo1', 'Bnnlo2'] if self.c['with_bk_nnlo'] else []), self.co.k123_loop)
                else: self.bk_loops(self.bird)
            if self.c['with_bk_ap']: self.bk_ap.apply(self.bird)
            if self.c['with_redshift_smearing']: self.bk_smearing.apply(self.bird) # after AP: observed coordinates
            if self.c['with_bk_sh']: self.bk_projection.spherical_harmonics(self.bird)
            if self.c['with_bk_tripoSH']: self.bk_projection.tripoSH(self.bird)
            if self.c['with_bk_survey_mask']: self.bk_projection.window(self.bird)
            elif self.c['with_bk_binning']: self.bk_projection.binning(self.bird)
            else: self.bk_projection.output(self.bird)
    
    
    def get(self, bias=None, concatenated=False, what="full"):
        """Model prediction: the templates of the last `compute()` contracted with the bias.

        Args:
            bias: EFT parameters in the basis `eft_basis` (see `info()`); None reuses the last ones. Unused with `with_bias` (bias given at `compute()`).
            concatenated: return a single 1D vector [Pk (or Cf) | Bk].
            what: 'full'; Pk: 'linear' or '1loop'; Bk: a diagram ('211', '222', '321_I', ...; needs `bk_merge_templates=False`).

        Returns:
            fullPs (Nl, Nx) (or fullCf), the bispectrum (Nl_bk, Nbins), or the list [Pk, Bk] for joint outputs.
        """
        if not self.c["with_bias"]:
            self.__is_bias_conflict(bias)
            if "Pk" in self.c["output"]: self.bird.setreducePslb(self.bias, what=what)
            elif "Cf" in self.c["output"]: self.bird.setreduceCflb(self.bias, what=what)
            if "Bk" in self.c["output"]: self.bird.setBisp(self.bias, diagram=what)
        correlator = []
        if "Pk" in self.c["output"]: correlator.append(self.bird.fullPs)
        elif "Cf" in self.c["output"]: correlator.append(self.bird.fullCf)
        if "Bk" in self.c["output"]: 
            correlator.append(self.bird.fullBisp)
            if what == "full" and self.c["with_fnl"]: 
                for j, _ in enumerate(self.c["fnl_shape"]): correlator[-1] += self.fnl[j].setBiasfnl(self.bias, self.bird, idx_fnl_shape=j) 
        if concatenated: 
            return concatenate([c.reshape(-1) for c in correlator])
        else: 
            if correlator.__len__() == 1: correlator = correlator[0]
            return correlator


    def getmarg(self, bias, marg_gauss_eft_parameters_list, diagram="all"):
        """Linear templates of the analytically marginalised EFT parameters: derivatives of the model with respect to them.

        Args:
            bias: EFT parameters (the non-Gaussian ones, e.g. b1, enter the template coefficients).
            marg_gauss_eft_parameters_list: names, each in `gauss_eft_parameters_list` (otherwise raises).
            diagram: 'all'; per-diagram rows: Pk '22' or '13', Bk '222', '321_I', '321_II' or '411' (needs `bk_merge_templates=False`).

        Returns:
            (n_params, Nl*Nx [+ Bk size]): Pk (multipole-major) then Bk (multipole-major) along the last axis.
        """

        for p in marg_gauss_eft_parameters_list:
            if p not in self.gauss_eft_parameters_list:
                raise Exception("The parameter %s specified in getmarg() is not an available Gaussian EFT parameter to marginalize. Check your options. " % p)

        # ---- helpers -----------------------------------
        def _flatten_multipoles(arr): return swapaxes(arr, 0, 1).reshape(arr.shape[1], -1) # arr: (Nl, N?, Nk) -> (N?, Nl*Nk)

        # ---- core routine -------------------------------------------------------
        def _get_marg_pk(loopl, ctl, b1, f, stl=None, nnlol=None, bq=0):
            
            loop = _flatten_multipoles(loopl)
            ct   = _flatten_multipoles(ctl)
            st   = _flatten_multipoles(stl)   if stl   is not None else None
            nnlo = _flatten_multipoles(nnlol) if nnlol is not None else None

            set22, set13 = set(self.gauss_eft_parameters_22_list), set(self.gauss_eft_parameters_13_list)

            rows = []
            for p in marg_gauss_eft_parameters_list:
                keep = 1.0 if diagram == "all" else (1.0 if ("22" in diagram and p in set22) else (1.0 if ("13" in diagram and p in set13) else 0.0))
                
                if p in ['b3', 'bGamma3']:
                    if self.co.Nloop == 12: base = loop[3] + b1 * loop[7]
                    elif self.co.Nloop == 18: base = loop[3] + b1 * loop[7] + bq * loop[16]
                    elif self.co.Nloop == 22: base = f * loop[8] + b1 * loop[16]
                    elif self.co.Nloop == 35: base = f * loop[18] + b1 * loop[29]
                    elif self.co.Nloop == (self.co.N13 + self.co.N22): base = f * loop[32] + b1 * loop[29]
                    else: base = zeros(shape=(loop.shape[1]))
                    val = 6.0 * base if p == 'bGamma3' else base
                elif p == 'cct': val = 2 * (f * ct[3] + b1 * ct[0]) / self.c["km"]**2
                elif p == 'cr1': val = 2 * (f * ct[4] + b1 * ct[1]) / self.c["kr"]**2
                elif p == 'cr2': val = 2 * (f * ct[5] + b1 * ct[2]) / self.c["kr"]**2
                elif p in ['c0', 'c2', 'c4']:
                    ct0, ct2, ct4 = -2 * ct[0], -2 * f * ct[1], -2 * f**2 * ct[2]
                    if p == 'c0': val = ct0
                    elif self.co.eft_basis == 'pbj': val = ct2 if p == 'c2' else ct4 # (2.9) of 2207.14784: no projection onto the multipoles
                    elif p == 'c2': val = -f/3. * ct0 + ct2
                    elif p == 'c4': val = 3/35. * f**2 * ct0 - 6/7. * f * ct2 + ct4
                elif p == 'ce0': val = st[0] / self.c["nd"]
                elif p == 'ce1': val = st[1] / self.c["km"]**2 / self.c["nd"]
                elif p == 'ce2':
                    val = st[2]
                    if self.co.eft_basis == 'eftoflss': val = f * val
                    elif self.co.eft_basis == 'eth': val = val + 0.5 * st[1]
                    val = val / (self.c["kr"]**2 * self.c["nd"])
                elif p in ('s42', 's44'):
                    val = st[3 if p == 's42' else 4] / ((self.c["km"] if p == 's42' else self.c["kr"])**2 * self.c["kr"]**2 * self.c["nd"])
                elif p == 'ct': val = -f**4 * (b1**2 * nnlo[0] + 2. * b1 * f * nnlo[1] + f**2 * nnlo[2])
                elif p in ['Bb3', 'Bb8']:
                    if self.co.Nloop == 12: base = loop[3] + b1 * loop[7]
                    elif self.co.Nloop == 18: base = loop[3] + b1 * loop[7] + bq * loop[16]
                    elif self.co.Nloop == 22: base = f * loop[8] + b1 * loop[16]
                    elif self.co.Nloop == 35: base = f * loop[18] + b1 * loop[29]
                    elif self.co.Nloop == (self.co.N13 + self.co.N22): base = f * loop[32] + b1 * loop[29]
                    else:   base = 0.0
                    val = base * (15.0 if p == 'Bb8' else 1.0)
                elif p == 'Bc1': val = -2 * (f * ct[3] + b1 * ct[0]) / self.c["km"]**2
                elif p == 'Bc2': val = f * 2 * (f * ct[4] + b1 * ct[1]) / self.c["kr"]**2
                elif p == 'Bc3': val = -0.5 * f**2 * 2 * (f * ct[5] + b1 * ct[2]) / self.c["kr"]**2
                elif p == 'Bc4': val = -0.5 * f**2 * 2 * (f * ct[4] + b1 * ct[1]) / self.c["kr"]**2
                elif p == 'Be1': val = st[0] / self.c["nd"]
                elif p == 'Be2': val = st[1] / self.c["km"]**2 / self.c["nd"]
                elif p == 'cr4': val = 0.25 * b1**2 * nnlo[0] / self.c["kr"]**4
                elif p == 'cr6': val = 0.25 * b1 * nnlo[1] / self.c["kr"]**4
                else: val = zeros(shape=(loop.shape[1]))

                rows.append(keep * val)

            return stack(rows, axis=0)  # (n_params, Nl*Nk)

        def get_marg_pk(bird, bias_local):
            self.__is_bias_conflict(bias_local)
            bq = self.bias["bq"] if self.c.get("with_tidal_alignments", False) else 0.

            if "Pk" in self.c["output"]: return _get_marg_pk(bird.Ploopl, bird.Pctl, self.bias["b1"], bird.f, stl=bird.Pstl, nnlol=bird.Pnnlol, bq=bq)
            elif "Cf" in self.c["output"]: return _get_marg_pk(bird.Cloopl, bird.Cctl, self.bias["b1"], bird.f, stl=bird.Cstl, nnlol=bird.Cnnlol, bq=bq)
            else: raise ValueError(f"Unknown output type in config: {self.c['output']}")

        def _get_marg_bk(loop321_I,
                 loop321_II, loop411,
                 ctr1, ctr2, st1, st2, b1, b2, b5, f,
                 nnlo=None):
            """Bk rows (n_params, Ntri) of one output multipole from the unmerged templates, gated by `diagram`"""
            # --- diagram gates (big pieces) ---
            if diagram == "all":
                g_321I = g_321II = g_411 = g_ctr1 = g_ctr2 = 1.0
            elif diagram == "222":
                g_321I = g_321II = g_411 = g_ctr1 = g_ctr2 = 0.0
            elif diagram == "321_I":
                g_321I, g_321II, g_411 = 1.0, 0.0, 0.0
                g_ctr1, g_ctr2         = 0.0, 0.0
            elif diagram == "321_II":
                g_321I, g_321II, g_411 = 0.0, 1.0, 0.0
                g_ctr1, g_ctr2         = 1.0, 0.0
            elif diagram == "411":
                g_321I, g_321II, g_411 = 0.0, 0.0, 1.0
                g_ctr1, g_ctr2         = 0.0, 1.0
            else:
                g_321I = g_321II = g_411 = g_ctr1 = g_ctr2 = 0.0

            # --- stochastic Bd* gates ---
            if diagram == "all":      g_st1_0 = g_st1_1 = g_st1_2 = 1.0
            elif diagram == "222":    g_st1_0, g_st1_1, g_st1_2 = 0.0, 1.0, 1.0
            elif diagram in ("321_I", "321_II", "411"): g_st1_0 = g_st1_1 = g_st1_2 = 0.0
            else:                     g_st1_0 = g_st1_1 = g_st1_2 = 0.0

            # --- semi-stochastic Be* per-name gate (only used for Be*) ---
            def gate_be(name):
                if diagram == "all": return 1.0
                if diagram in ("222", "321_II", "411"): return 0.0
                if diagram == "321_I": return 0.0 if name in ("Be1", "Be5") else 1.0
                return 0.0

            # --- membership keep ---
            set222   = set(self.gauss_eft_parameters_222_list)
            set321I  = set(self.gauss_eft_parameters_321_I_list)
            set321II = set(self.gauss_eft_parameters_321_II_list)
            set411   = set(self.gauss_eft_parameters_411_list)

            def keep_for(p):
                if diagram == "all":    return 1.0
                if diagram == "222":    return 1.0 if p in set222   else 0.0
                if diagram == "321_I":  return 1.0 if p in set321I  else 0.0
                if diagram == "321_II": return 1.0 if p in set321II else 0.0
                if diagram == "411":    return 1.0 if p in set411   else 0.0
                return 0.0

            rows = []
            for p in marg_gauss_eft_parameters_list:
                k = keep_for(p)

                if p == 'Bb3':
                    val  = g_321I  * (b1**2 * loop321_I[3]  + b1 * b2 * loop321_I[8]  + b1 * b5 * loop321_I[13]
                                    + b1**2 * f * loop321_I[22] + b1 * f * loop321_I[31] + b2 * f * loop321_I[36]
                                    + b5 * f * loop321_I[41] + b1 * f**2 * loop321_I[53] + f**2 * loop321_I[62] + f**3 * loop321_I[74])
                    val += g_321II * (b1**2 * loop321_II[3] + b1 * b2 * loop321_II[7] + b1 * b5 * loop321_II[11]
                                    + b1**2 * f * loop321_II[18] + b1 * f * loop321_II[23] + b2 * f * loop321_II[27]
                                    + b5 * f * loop321_II[31] + b1 * f**2 * loop321_II[41] + f**2 * loop321_II[46] + f**3 * loop321_II[57])
                    val += g_411   * (b1**2 * loop411[2] + b1**2 * f * loop411[13] + b1 * f * loop411[18]
                                    + b1 * f**2 * loop411[32] + f**2 * loop411[37] + f**3 * loop411[52])

                elif p == 'Bb4':
                    val = g_411 * (b1**2 * loop411[3] + b1 * f * loop411[19] + f**2 * loop411[38])

                elif p == 'Bb6':
                    val  = g_321I  * (b1**2 * loop321_I[4] + b1 * b2 * loop321_I[10] + b1 * b5 * loop321_I[15]
                                    + b1**2 * f * loop321_I[23] + b1 * f * loop321_I[32] + b2 * f * loop321_I[38]
                                    + b5 * f * loop321_I[43] + b1 * f**2 * loop321_I[54] + f**2 * loop321_I[63] + f**3 * loop321_I[75])
                    val += g_321II * (b1**2 * loop321_II[4] + b1 * b2 * loop321_II[9] + b1 * b5 * loop321_II[12]
                                    + b1**2 * f * loop321_II[19] + b1 * f * loop321_II[24] + b2 * f * loop321_II[29]
                                    + b5 * f * loop321_II[32] + b1 * f**2 * loop321_II[42] + f**2 * loop321_II[47] + f**3 * loop321_II[58])
                    val += g_411   * (b1**2 * loop411[5] + b1**2 * f * loop411[15] + b1 * f * loop411[21]
                                    + b1 * f**2 * loop411[34] + f**2 * loop411[40] + f**3 * loop411[54])

                elif p == 'Bb7':
                    val = g_411 * (b1**2 * loop411[6] + b1 * f * loop411[22] + f**2 * loop411[41])

                elif p == 'Bb8':
                    val  = g_321I  * (b1**2 * loop321_I[5] + b1 * b2 * loop321_I[11] + b1 * b5 * loop321_I[16]
                                    + b1**2 * f * loop321_I[24] + b1 * f * loop321_I[33] + b2 * f * loop321_I[39]
                                    + b5 * f * loop321_I[44] + b1 * f**2 * loop321_I[55] + f**2 * loop321_I[64] + f**3 * loop321_I[76])
                    val += g_321II * (b1**2 * loop321_II[5] + b1 * b2 * loop321_II[10] + b1 * b5 * loop321_II[13]
                                    + b1**2 * f * loop321_II[20] + b1 * f * loop321_II[25] + b2 * f * loop321_II[30]
                                    + b5 * f * loop321_II[33] + b1 * f**2 * loop321_II[43] + f**2 * loop321_II[48] + f**3 * loop321_II[59])
                    val += g_411   * (b1**2 * loop411[7] + b1**2 * f * loop411[16] + b1 * f * loop411[23]
                                    + b1 * f**2 * loop411[35] + f**2 * loop411[42] + f**3 * loop411[55])

                elif p == 'Bb9':
                    val = g_411 * (b1**2 * loop411[8] + b1 * f * loop411[24] + f**2 * loop411[43])

                elif p == 'Bb10':
                    val  = g_321I * (b1**2 * loop321_I[6] + b1 * b2 * loop321_I[12] + b1 * b5 * loop321_I[17]
                                    + b1**2 * f * loop321_I[25] + b1 * f * loop321_I[34] + b2 * f * loop321_I[40]
                                    + b5 * f * loop321_I[45] + b1 * f**2 * loop321_I[56] + f**2 * loop321_I[65] + f**3 * loop321_I[77])

                elif p == 'Bb11':
                    val = g_411 * (b1**2 * loop411[9] + b1 * f * loop411[25] + f**2 * loop411[44])

                elif p.startswith('Bc'):
                    bngvec = array([b1**2, b1 * b2, b1 * b5, b1**2 * f, b1 * f, b2 * f, b5 * f, b1 * f**2, f**2, f**3])
                    bvec1  = array([b1**2, b1**2 * f, b1 * f, b1 * f**2, f**2, f**3])
                    bvec2  = array([b1**2, b1 * f, f**2])
                    if   p == 'Bc1':  val = g_ctr1 * dot(bngvec, ctr1[0:10]) + g_ctr2 * dot(bvec1,         ctr2[0:6])
                    elif p == 'Bc2':  val = g_ctr1 * dot(bngvec * f,   ctr1[10:20]) + g_ctr2 * dot(bvec1 * f,   ctr2[6:12]);  val *= self.c['km']**2 / self.c['kr']**2
                    elif p == 'Bc3':  val = g_ctr1 * dot(bngvec * f**2, ctr1[20:30]) + g_ctr2 * dot(bvec1 * f**2, ctr2[12:18]); val *= self.c['km']**2 / self.c['kr']**2
                    elif p == 'Bc4':  val = g_ctr1 * dot(bngvec * f**2, ctr1[30:40]) + g_ctr2 * dot(bvec1 * f**2, ctr2[18:24]); val *= self.c['km']**2 / self.c['kr']**2
                    elif p == 'Bc5':  val = g_ctr2 * dot(bvec2, ctr2[24:27])
                    elif p == 'Bc6':  val = g_ctr2 * dot(bvec2, ctr2[27:30])
                    elif p == 'Bc7':  val = g_ctr2 * dot(bvec2, ctr2[30:33])
                    elif p == 'Bc8':  val = g_ctr2 * dot(bvec2, ctr2[33:36])
                    elif p == 'Bc9':  val = g_ctr2 * dot(bvec2 * f,    ctr2[36:39]); val *= self.c['km']**2 / self.c['kr']**2
                    elif p in ('Bc10','Bc11','Bc12','Bc13','Bc14'):
                        shift = {'Bc10':39,'Bc11':42,'Bc12':45,'Bc13':48,'Bc14':51}[p]
                        val = g_ctr2 * dot(bvec2 * f**2, ctr2[shift:shift+3]); val *= self.c['km']**2 / self.c['kr']**2
                    else:
                        raise ValueError(f"Unhandled counterterm '{p}' in bispectrum marginalization.")

                elif p == 'Bd1': val = g_st1_0 * st1[0]
                elif p == 'Bd2': val = g_st1_1 * st1[1]
                elif p == 'Bd3': val = g_st1_2 * st1[2]

                elif p.startswith('Be'):
                    gbe    = gate_be(p)
                    bvec1s = array([b1, f, b1 * f, f**2]); bvec2s = array([b1, f])
                    if   p == 'Be1':  val = gbe * dot(bvec1s,        st2[ 0: 4])
                    elif p == 'Be2':  val = gbe * dot(bvec1s,        st2[ 4: 8])
                    elif p == 'Be3':  val = gbe * dot(bvec1s * f**2, st2[ 8:12])
                    elif p == 'Be4':  val = gbe * dot(bvec1s * f**2, st2[12:16])
                    elif p == 'Be5':  val = gbe * dot(bvec2s,        st2[16:18])
                    elif p == 'Be6':  val = gbe * dot(bvec2s,        st2[18:20])
                    elif p == 'Be7':  val = gbe * dot(bvec2s,        st2[20:22])
                    elif p == 'Be8':  val = gbe * dot(bvec2s,        st2[22:24])
                    elif p == 'Be9':  val = gbe * dot(bvec2s * f,    st2[24:26])
                    elif p == 'Be10': val = gbe * dot(bvec2s * f,    st2[26:28])
                    elif p == 'Be11': val = gbe * dot(bvec2s * f,    st2[28:30])
                    elif p == 'Be12': val = gbe * dot(bvec2s * f,    st2[30:32])
                    else:
                        raise ValueError(f"Unhandled semi-stochastic '{p}' in bispectrum marginalization.")

                elif p == 'Bnnlo1':
                    bvecnnlo1 = array([b1**2 * f, b1 * b2 * f, b1 * b5 * f, b1**2 * f**2, b1 * f**2, b2 * f**2, b5 * f**2, b1 * f**3, f**3, f**4])
                    val = b1 * dot(bvecnnlo1, nnlo[0])
                elif p == 'Bnnlo2':
                    bvecnnlo2 = array([b1**2 * f, b1**2 * f**2, b1 * f**2, b1 * f**3, f**3, f**4])
                    val = b1 * dot(bvecnnlo2, nnlo[1])
                else: val = zeros(shape=(loop321_I.shape[1]))

                rows.append(val * k)

            return stack(rows, axis=0)


        def get_marg_bk(bird, bias):
            self.__is_bias_conflict(bias); bias = self.bias # as get(): the matter values (mBk), basis conversions
            if self.co.bk_merge is not None: # merged templates: derivatives of the bias rows
                if diagram != "all": raise ValueError("Per-diagram getmarg (diagram=%r) needs the unmerged templates: set bk_merge_templates=False." % diagram)
                return bird.getmarg_bk(bias, marg_gauss_eft_parameters_list)
            nl, nt = bird.Bstoch1.shape[0], bird.Bstoch1.shape[-1] # nl: number of required multipoles in either legendre or tripoSH basis; Bstoch1 is always rotated if tripoSH is on...
            active = self.co.bk_diagrams
            def _B(name): return getattr(bird, name) if name in active else zeros((nl, getattr(bird, name).shape[1], nt)) # ... which may not be the case, in contrast, loop, counterterm or nnlo contributionsm, that may not be rotated depending whether they are required; if not, we set them to 0 benignly
            Bs = [_B(name) for name in ['B321_I', 'B321_II', 'B411', 'Bctr1', 'Bctr2', 'Bstoch1', 'Bstoch2', 'Bnnlo1', 'Bnnlo2']] # this tricks make sure that zip loop over all required multipoles
            Tg_l = [_get_marg_bk(*B[:7], b1=bias["Bb1"], b2=bias["Bb2"], b5=bias["Bb5"], f=bird.f, nnlo=list(B[7:])) for B in zip(*Bs)] # looping over output multipoles
            Tg_bk = concatenate(Tg_l, axis=-1)
            if 'Bstloop' in active and diagram == "all": Tg_bk = Tg_bk + bird.getmarg_bk(bias, marg_gauss_eft_parameters_list, families=('Bstloop',)) # generic rows (bk_bird.bk_stloop_terms)
            return Tg_bk
        
        Tg = []
        if self.c.get("with_pk"): Tg.append(get_marg_pk(self.bird, bias))
        if self.c.get("with_bk"): Tg.append(get_marg_bk(self.bird, bias))
        return concatenate(Tg, axis=-1)
    

    def __read_cosmo(self, cosmo_dict):
        """Validate the cosmology inputs against `cosmo_catalog` into `self.cosmo` (every value reset first)"""

        # Reset every value on each call, then validate supplied non-null inputs.
        # This also prevents a previous cosmology leaking into a later compute.
        for name, cosmo in self.cosmo_catalog.items():
            value = cosmo_dict.get(name)
            if value is None:
                cosmo.value = cosmo.default
            else:
                cosmo.check(name, value)

        # Translating the catalog to a dict
        self.cosmo = translate_catalog_to_dict(self.cosmo_catalog)


    def __is_cosmo_conflict(self):
        """Check the cosmology inputs the options need (raises); f = 0 in real space; without time, D rescaled by sqrt(A)"""
        if is_jax:
            error_messages = []
            
            # Check for required kk and pk_lin
            if self.cosmo["kk"] is None or self.cosmo["pk_lin"] is None:
                error_messages.append("Please provide a linear matter power spectrum 'pk_lin' and the corresponding 'kk'.")
            
            # Real space is independent of the number of requested multipoles.
            if self.c["real_space"]:
                # We can still do direct assignment here
                self.cosmo["f"] = 0.
            elif not self.c["with_redshift_bin"] and self.cosmo["f"] is None:
                error_messages.append("Please specify the growth rate 'f'.")
            
            # Check redshift bin requirements
            if self.c["with_redshift_bin"] and (self.cosmo["Dz"] is None or self.cosmo["fz"] is None):
                error_messages.append("Please specify 'Dz' and 'fz' for galaxy counts distribution.")
            
            # Check for growth factor if with_time is False
            if not self.c["with_time"] and self.cosmo["D"] is None:
                error_messages.append("Please specify the growth factor 'D'.")
            
            # Check nonequal time requirements
            if self.c["with_nonequal_time"] and (self.cosmo["D1"] is None or self.cosmo["D2"] is None or 
                                                self.cosmo["f1"] is None or self.cosmo["f2"] is None):
                error_messages.append("You asked for nonequal time correlator. Please specify: 'D1', 'D2', 'f1', 'f2'.")
            
            # Check AP effect requirements
            if self.c["with_ap"] and (self.cosmo["H"] is None or self.cosmo["DA"] is None):
                error_messages.append("You asked to apply the AP effect. Please specify 'H' and 'DA'.")
            
            if self.c["with_bk_ap"] and (self.cosmo["H"] is None or self.cosmo["DA"] is None):
                error_messages.append("You asked to apply the AP effect. Please specify 'H' and 'DA'.")
            
            # Handle amplitude scaling (can be moved outside JAX compatibility section if needed)
            if not self.c["with_time"] and self.cosmo["A"] is not None:
                # This will need special handling in a fully JAX context to avoid mutation
                # One approach is to return this as a separate output to be applied by the caller
                scaling_factor = self.cosmo["A"]**0.5
                self.cosmo["D"] = self.cosmo["D"] * scaling_factor
            
            # Return joined error messages (empty string if no errors)
            if len(error_messages) > 0:
                raise Exception("\n".join(error_messages))
        
        else:
            if self.c["with_bias"]: self.__is_bias_conflict()

            if self.cosmo["kk"] is None or self.cosmo["pk_lin"] is None:
                raise Exception("Please provide a linear matter power spectrum 'pk_lin' and the corresponding 'kk'.")

            if self.cosmo["kk"][0] > 1e-4 or self.cosmo["kk"][-1] < 0.5:
                raise Exception("Please provide a linear matter spectrum 'pk_lin' and the corresponding 'kk' with min(kk) < 1e-4 and max(kk) > 0.5")

            if self.c["real_space"]: self.cosmo["f"] = 0.
            elif not self.c["with_redshift_bin"] and self.cosmo["f"] is None:
                raise Exception("Please specify the growth rate 'f'.")
            elif self.c["with_redshift_bin"] and (self.cosmo["Dz"] is None or self.cosmo["fz"] is None):
                raise Exception("You asked to account the galaxy counts distribution. Please specify 'Dz' and 'fz'.")

            if not self.c["with_time"] and self.cosmo["D"] is None:
                raise Exception("Please specify the growth factor 'D'.")

            if self.c["with_nonequal_time"] and (self.cosmo["D1"] is None or self.cosmo["D2"] is None or 
                                                self.cosmo["f1"] is None or self.cosmo["f2"] is None):
                raise Exception("You asked nonequal time correlator. Please specify: 'D1', 'D2', 'f1', 'f2'.")

            if self.c["with_ap"] and (self.cosmo["H"] is None or self.cosmo["DA"] is None):
                raise Exception("You asked to apply the AP effect on the power spectrum. Please specify 'H' and 'DA'.")
            
            if self.c["with_bk_ap"] and (self.cosmo["H"] is None or self.cosmo["DA"] is None):
                raise Exception("You asked to apply the AP effect on the bispectrum. Please specify 'H' and 'DA'.")

            if not self.c["with_time"] and self.cosmo["A"]: self.cosmo["D"] *= self.cosmo["A"]**.5
    
    def __is_bias_conflict(self, bias=None):
        """Check the bias dict against `eft_parameters_list` and build `self.bias`: zero defaults, matter values for 'm' outputs, basis conversions, fNL nonlocal biases"""
        if bias is not None: self.cosmo["bias"] = bias
        if self.cosmo["bias"] is None: raise Exception("Please specify \'bias\'. ")
        if isinstance(self.cosmo["bias"], (list, ndarray)): self.cosmo["bias"] = self.cosmo["bias"][0]
        if not isinstance(self.cosmo["bias"], dict): raise Exception("Please specify bias in a dict. ")

        for p in self.eft_parameters_list:
            if p not in self.cosmo["bias"]:
                raise Exception ("%s not found, please provide (given command 'eft_basis': '%s') %s" % (p, self.c["eft_basis"], self.eft_parameters_list))

        self.bias = {**self.default_eft_parameters, **self.cosmo["bias"]} # fresh copy of the defaults (all zeros): values passed in a previous call do not leak

        if "m" in self.c["output"]:
            self.bias.update({"Bb1": 1., "Bb2": 1., "Bb3": 1., "Bb4": 1., 'Bb5': 0., 'Bb6': 0., 'Bb7': 0., 'Bb8': 0. , 'Bb9': 0., 'Bb10': 0., 'Bb11': 0.})
            self.bias.update({p: 0. for p in ['Bd1', 'Bd2', 'Bd3'] + ['Be%s' % (i+1) for i in range(12)]})
        if self.c["eft_basis"] == "eth":
            self.bias["b1"] = self.bias["Bb1"]
            if self.c["real_space"]: self.bias["ce2"] = 0. # not required: in real space it only shifts Be2

        if self.c["eft_basis"] in ["eftoflss", "westcoast", "eastcoast", "pbj"]:
            if "b" in self.c["output"]:
                if self.c["eft_basis"] == "westcoast":
                    self.bias["b2"] = 2.**-.5 * (self.bias["c2"] + self.bias["c4"])
                    self.bias["b4"] = 2.**-.5 * (self.bias["c2"] - self.bias["c4"])
                elif self.c["eft_basis"] in ["eastcoast", "pbj"]:
                    self.bias["b2"] = self.bias["b1"] + 7/2. * self.bias["bG2"]
                    self.bias["b3"] = self.bias["b1"] + 15. * self.bias["bG2"] + 6. * self.bias["bGamma3"]
                    self.bias["b4"] = 1/2. * self.bias["bt2"] - 7/2. * self.bias["bG2"]
            elif "m" in self.c["output"]:
                self.bias.update({"b1": 1., "b2": 1., "b3": 1., "b4": 0.})
            if self.c["real_space"]:
                self.bias.update({"cr1": 0., "cr2": 0.})
        
        if self.c["with_fnl"]: 
            for j, fnl_shape in enumerate(self.c["fnl_shape"]): 
                self.fnl[j].setBiasfnlNonlocal_from_collapse(self.bias) # filling nonlocal biases b1fnl, b2fnl as functions of Bb1, Bb5 from spherical collapse model
                if not self.c["with_bfnl_from_collapse"]: # the user needs to provide deviations on values of nonlocal biases from spherical collapse
                    self.bias["b1fnl_%s"%fnl_shape] *= self.bias["db1fnl_%s"%fnl_shape]
                    self.bias["b2fnl_%s"%fnl_shape] *= self.bias["db2fnl_%s"%fnl_shape] 

    def __set_eft_parameters_list(self):
        """Required EFT parameters (`eft_parameters_list`), the analytically marginalisable ones (`gauss_eft_parameters_list`) and their per-diagram subsets, given the options"""

        # all parameters that can appear, below we consider a subset gated by options
        self.all_eft_parameters_list = [
            'Bb3','Bb4','Bb6','Bb7','Bb8','Bb9','Bb10','Bb11','Bc1','Bc2','Bc3','Bc4','Bc5','Bc6','Bc7','Bc8','Bc9','Bc10','Bc11','Bc12','Bc13','Bc14',
            'Bd1','Bd2','Bd3','Be1','Be2','Be3','Be4','Be5','Be6','Be7','Be8','Be9','Be10','Be11','Be12','Bnnlo1','Bnnlo2','Bb1','Bb2','Bb5','Bs2','Bs3','Bs3a','Bs5',
            'b1','b2','b3','b4','bt2','bG2','bGamma3','cct','cr1','cr2','cr4','cr6','c0','c2','c4','ct','ce0','ce1','ce2','s42','s44'
        ]
        self.default_eft_parameters = {key: 0. for key in self.all_eft_parameters_list}

        self.gauss_eft_parameters_list = [] # linear parameters
        if self.c["eft_basis"] in ["eftoflss", "westcoast", "eastcoast", "pbj"] and not self.c["with_bk"]:
            if self.c["eft_basis"] in ["eftoflss", "westcoast"]:
                self.gauss_eft_parameters_list = ['cct']
                if not self.c["real_space"]: self.gauss_eft_parameters_list.extend(['cr1', 'cr2'])
            elif self.c["eft_basis"] in ["eastcoast", "pbj"]:
                self.gauss_eft_parameters_list = ['c0']
                if not self.c["real_space"]: self.gauss_eft_parameters_list.extend(['c2', 'c4'])
            if self.c["with_stoch"]:
                self.gauss_eft_parameters_list.extend(['ce0', 'ce1'])
                if not self.c['real_space'] or self.c['eft_basis'] in ['eastcoast', 'pbj']:
                    self.gauss_eft_parameters_list.append('ce2')
            if self.c["with_nnlo_counterterm"]:
                if self.c["eft_basis"] in ["eftoflss", "westcoast"]: self.gauss_eft_parameters_list.extend(['cr4', 'cr6'])
                elif self.c["eft_basis"] in ["eastcoast", "pbj"] and not self.c['real_space']:
                    self.gauss_eft_parameters_list.append('ct')
            self.eft_parameters_list = deepcopy(self.gauss_eft_parameters_list)
            if "b" in self.c["output"]:
                if self.c["eft_basis"] in ["eftoflss", "westcoast"]: self.gauss_eft_parameters_list.append('b3')
                elif self.c["eft_basis"] in ["eastcoast", "pbj"]: self.gauss_eft_parameters_list.append('bGamma3')
                if self.c["eft_basis"] == "eftoflss": self.eft_parameters_list.extend(['b1', 'b2', 'b3', 'b4'])
                elif self.c["eft_basis"] == "westcoast": self.eft_parameters_list.extend(['b1', 'c2', 'b3', 'c4'])
                elif self.c["eft_basis"] in ["eastcoast", "pbj"]: self.eft_parameters_list.extend(['b1', 'bt2', 'bG2', 'bGamma3'])
            if self.c["with_tidal_alignments"]: self.eft_parameters_list.append('bq')
            self.gauss_eft_parameters_22_list = ['ce0', 'ce1', 'ce2']
            self.gauss_eft_parameters_13_list = ['b3', 'bGamma3', 'cct', 'cr1', 'cr2', 'c0', 'c2', 'c4']
            self.gauss_eft_parameters_222_list = []
            self.gauss_eft_parameters_321_I_list = []
            self.gauss_eft_parameters_321_II_list = []
            self.gauss_eft_parameters_411_list = []
            return

        if self.c["with_bk"]:
            if "bBk" in self.c["output"]:
                if not self.c['with_bk_tree_level']:
                    ctr_indices = [1, 5, 6, 7, 8] if self.c['real_space'] else range(1, 15)
                    stoch_indices = [1, 2, 5, 6, 7, 8] if self.c['real_space'] else range(1, 13)
                    self.gauss_eft_parameters_list.extend(
                        ['Bb%s' % i for i in [3, 4, 6, 7, 8, 9, 10, 11]]
                        + ['Bc%s' % i for i in ctr_indices] + ['Bd1', 'Bd2']
                        + ['Be%s' % i for i in stoch_indices])
                    if self.c['with_bk_ap'] or self.c['with_bk_survey_mask'] or self.c['with_redshift_smearing'] or any(multipole['l'] == 2 for multipole in self.c['bk_multipole']): # all mix the quadrupoles (and Bd3) into the monopole
                        self.gauss_eft_parameters_list.append('Bd3')
                    if self.c["with_bk_nnlo"] and not self.c['real_space']:
                        self.gauss_eft_parameters_list.extend(['Bnnlo1', 'Bnnlo2'])
                    if self.c['with_bk_stoch_loop']: self.gauss_eft_parameters_list.extend(['Bs2', 'Bs3', 'Bs5'] + (['Bs3a'] if self.c['bk_stoch_loop_cubic'] == 'linear' else []))
                else:
                    self.gauss_eft_parameters_list.extend(['Bd1', 'Be1', 'Be5'])
            elif "mBk" in self.c["output"]:
                if not self.c['with_bk_tree_level']:
                    # All other Bk counterterms carry at least one power of f.
                    indices = [1, 5, 6, 7, 8] if self.c['real_space'] else range(1, 15)
                    self.gauss_eft_parameters_list.extend(['Bc%s' % i for i in indices])
                if self.c["with_bk_nnlo"] and not self.c['real_space']:
                    self.gauss_eft_parameters_list.extend(['Bnnlo1', 'Bnnlo2'])
        if self.c['with_pk']: 
            if "bPk" in self.c["output"] or "bCf" in self.c["output"]: # Cf: no stochastic or NNLO term (with_stoch off, NNLO refused)
                pk_parameters = (['Bb3', 'Bc1', 'Bb8'] if self.c['real_space']
                                 else ['Bb3', 'Bc1', 'Bc2', 'Bc3', 'Bb8', 'Bc4'])
                for p in pk_parameters:  # those could already be present if 'with_bk' == True
                    if p not in self.gauss_eft_parameters_list: self.gauss_eft_parameters_list.append(p)
                if self.c["with_stoch"]: self.gauss_eft_parameters_list.extend(['Be1', 'Be2'] + ([] if self.c['real_space'] else ['ce2'])) # real space: ce2 only shifts Be2
                if self.c["with_nnlo_stoch"]: self.gauss_eft_parameters_list.extend(['s42', 's44'])
                if self.c["with_nnlo_counterterm"]: self.gauss_eft_parameters_list.extend(['cr4', 'cr6'])
            elif "mPk" in self.c["output"] or "mCf" in self.c["output"]:
                if 'Bc1' not in self.gauss_eft_parameters_list: self.gauss_eft_parameters_list.append('Bc1')
                if not self.c['real_space']:
                    for p in ['Bc2', 'Bc3', 'Bc4']: 
                        if p not in self.gauss_eft_parameters_list: self.gauss_eft_parameters_list.append(p)
            else: pass
        
        self.gauss_eft_parameters_list = list(dict.fromkeys(self.gauss_eft_parameters_list))
        self.eft_parameters_list = deepcopy(self.gauss_eft_parameters_list) # all parameters
        if "b" in self.c["output"]: self.eft_parameters_list.extend(['Bb1', 'Bb2', 'Bb5']) # non-gaussian parameters
        if self.c["with_fnl"]: 
            self.eft_parameters_list.extend(['fnl_%s'%fnl_shape for fnl_shape in self.c["fnl_shape"]]) 
            if not self.c["with_bfnl_from_collapse"]: # the user needs to provide deviations on values of nonlocal biases from spherical collapse
                self.eft_parameters_list.extend(['db1fnl_%s'%fnl_shape for fnl_shape in self.c["fnl_shape"]]) 
                self.eft_parameters_list.extend(['db2fnl_%s'%fnl_shape for fnl_shape in self.c["fnl_shape"]]) 
        
        self.gauss_eft_parameters_22_list = ['Be1', 'Be2', 'ce2']
        self.gauss_eft_parameters_13_list = ['Bb3', 'Bc1', 'Bc2', 'Bc3', 'Bb8', 'Bc4']
        self.gauss_eft_parameters_222_list = ['Bd1', 'Bd2', 'Bd3'] 
        self.gauss_eft_parameters_321_I_list = ['Bb3', 'Bb6', 'Bb8', 'Bb10'] + ['Be%s' % (i+1) for i in range(12)] 
        self.gauss_eft_parameters_321_II_list = ['Bb3', 'Bb8'] + ['Bc%s' % (i+1) for i in range(4)] 
        self.gauss_eft_parameters_411_list = ['Bb%s' % i for i in [3, 4, 6, 7, 8, 9, 10, 11]] + ['Bc%s' % (i+1) for i in range(14)] 

        # legacy pk only
        # if self.c["eft_basis"] in ["eftoflss", "westcoast"]:
        #     self.gauss_eft_parameters_list = ['cct']
        #     if self.c["multipole"] >= 2: self.gauss_eft_parameters_list.extend(['cr1', 'cr2'])
        # elif self.c["eft_basis"] == "eastcoast":
        #     self.gauss_eft_parameters_list = ['c0']
        #     if self.c["multipole"] >= 2: self.gauss_eft_parameters_list.extend(['c2', 'c4'])
        # if self.c["with_stoch"]: self.gauss_eft_parameters_list.extend(['ce0', 'ce1', 'ce2'])
        # if self.c["with_nnlo_counterterm"]:
        #     if self.c["eft_basis"] in ["eftoflss", "westcoast"]: self.gauss_eft_parameters_list.extend(['cr4', 'cr6'])
        #     elif self.c["eft_basis"] == "eastcoast": self.gauss_eft_parameters_list.append('ct')
        # self.eft_parameters_list = deepcopy(self.gauss_eft_parameters_list)
        # if "b" in self.c["output"]:
        #     if self.c["eft_basis"] in ["eftoflss", "westcoast"]: self.gauss_eft_parameters_list.append('b3')
        #     elif self.c["eft_basis"] == "eastcoast": self.gauss_eft_parameters_list.append('bGamma3')
        #     if self.c["eft_basis"] == "eftoflss": self.eft_parameters_list.extend(['b1', 'b2', 'b3', 'b4'])
        #     elif self.c["eft_basis"] == "westcoast": self.eft_parameters_list.extend(['b1', 'c2', 'b3', 'c4'])
        #     elif self.c["eft_basis"] == "eastcoast": self.eft_parameters_list.extend(['b1', 'bt2', 'bG2', 'bGamma3'])
        # if self.c["with_tidal_alignments"]: self.eft_parameters_list.append('bq')

    def __read_config(self, config_dict):
        """Validate the options against `c_catalog` into `self.c` (unknown keys raise; `bk_basis` and `with_bk_tripoSH` kept consistent; unset options take their defaults)"""

        config_dict = dict(config_dict)
        if 'bk_basis' in config_dict:
            basis = config_dict['bk_basis']
            if basis not in ('legendre', 'sh', 'tripoSH'):
                raise ValueError("bk_basis must be 'legendre', 'sh', or 'tripoSH'.")
            if ('with_bk_tripoSH' in config_dict
                    and config_dict['with_bk_tripoSH'] != (basis == 'tripoSH')):
                raise ValueError('Contradictory bk_basis and with_bk_tripoSH options.')
            config_dict['with_bk_tripoSH'] = basis == 'tripoSH'
        elif 'with_bk_tripoSH' in config_dict:
            config_dict['bk_basis'] = 'tripoSH' if config_dict['with_bk_tripoSH'] else 'legendre'
        global _WITH_STOCH_DEPRECATION_WARNED
        if 'with_stoch' in config_dict and not _WITH_STOCH_DEPRECATION_WARNED:
            warnings.warn(
                "'with_stoch' is deprecated; control stochastic contributions "
                "through their EFT coefficients instead.",
                DeprecationWarning,
            )
            _WITH_STOCH_DEPRECATION_WARNED = True

        # Checking if the inputs are consistent with the options
        for config_key in config_dict:
            is_config = False
            for (name, config) in zip(self.c_catalog, self.c_catalog.values()):
                if config_key == name:
                    config.check(config_key, config_dict[config_key])
                    is_config = True
            ### Keep this warning for typos in options that are then unread...
            if not is_config:
                raise Exception("%s is not an available configuration option. Please check correlator.info() for help. " % config_key)

        self._user_options = getattr(self, '_user_options', set()) | set(config_dict) # options given by the user (values persist across set() calls)

        # Setting unspecified configs to default value
        for (name, config) in zip(self.c_catalog, self.c_catalog.values()):
            if config.value is None: config.value = config.default

        # Translating the catalog to a dict
        self.c = translate_catalog_to_dict(self.c_catalog)

        self.c["accboost"] = float(self.c["accboost"])

    def __is_config_conflict(self):
        """Derive and validate the dependent options: model multipoles, windows, binning, kmax, time and UV options, Bk bases, grids and loop-matrix paths"""

        import warnings
        if self.c['multipole'] == 0:
            warnings.warn("multipole=0 is deprecated; use real_space=True instead.",
                          FutureWarning, stacklevel=3)
            self.c['real_space'] = True
        if self.c['with_bk_survey_mask']:
            if self.c['bk_basis'] == 'sh': raise ValueError("Bispectrum windows act on Legendre multipoles (or TripoSH): use bk_basis 'legendre' or 'tripoSH'.")
            basis = self.c['bk_basis']
            window = self.c['bk_survey_mask']
            if window is None: # Normalize the legacy separate-array interface once.
                window = {'arr_k': self.c['bk_survey_mask_arr_k'], 'arr_p': self.c['bk_survey_mask_arr_p'], 'mat_kp': self.c['bk_survey_mask_mat_kp']}
            window = dict(window)
            window.setdefault('basis', basis)
            window.setdefault('binned', True)
            if window['basis'] != basis:
                raise ValueError('Window basis is incompatible with the requested bispectrum basis.')
            if not window['binned']:
                raise ValueError('Bispectrum windows must include output binning.')
            if basis == 'legendre':
                from pybird._bk_window import legendre_window, legendre_modes
                window = legendre_window(window, output_multipoles=[{'l': 0, 'mu_i': 1}] if self.c['real_space'] else self.c['bk_multipole'])
                if window['output_multipoles'] != legendre_modes([{'l': 0, 'mu_i': 1}] if self.c['real_space'] else self.c['bk_multipole']):
                    raise ValueError(f"The Bk window outputs {window['output_multipoles']} must be the requested bk_multipole {self.c['bk_multipole']}, in order.")
                if window.get('arr_k') is None: window['arr_k'] = np.asarray(self.c['k123'], dtype=float)
                pmax = self.c['bk_survey_mask_pmax'] if self.c['bk_survey_mask_pmax'] is not None else float(np.max(window['arr_k'])) + 0.1
                window['columns'] = np.flatnonzero(np.all(window['arr_p'] <= pmax, axis=0))
                if not window['columns'].size: raise ValueError(f'No Bk window input triangle with all sides <= bk_survey_mask_pmax = {pmax}.')
                window['pmax'] = float(np.max(window['arr_p'][:, window['columns']]))
                window['inputs'] = [i for i, m in enumerate(window['input_multipoles']) if m['l'] == 0 or not self.c['real_space']] # real space: no quadrupoles
                self.c['bk_multipole'] = [dict(m) for m in (AP_MULTIPOLES if any(window['input_multipoles'][i]['l'] == 2 for i in window['inputs']) else AP_MULTIPOLES[:1])] # internal components: those the window takes
            self.c['bk_survey_mask'] = window
            self.c['with_bk_binning'] = False # The supplied window already includes it.
        self.c['with_bk_sh'] = self.c['bk_basis'] == 'sh'
        if self.c['real_space']:
            self.c['multipole'] = 1
            self.c['bk_multipole'] = [{'l': 0, 'mu_i': 1}]
            self.c['bk_tripoSH_multipole'] = [{'l1': 0, 'l2': 0, 'L': 0}]
            self.c['bk_sh_multipole'] = [{'l': 0, 'm': 0}]
            self.c['bk_survey_mask_mono_only'] = True
            if self.c['with_redshift_bin']:
                raise ValueError('real_space=True is not supported with with_redshift_bin=True.')

        # Correlation functions use the same Bird/nonlinear/projection engines as Pk.
        self.c["with_pk"] = "Pk" in self.c["output"] or "Cf" in self.c["output"]
        self.c["with_bk"] = True if "Bk" in self.c["output"] else False
        if self.c['with_bk_sh']:
            from pybird.bk_harmonics import SH_MULTIPOLES
            modes = self.c['bk_sh_multipole']
            if not modes or any(m not in SH_MULTIPOLES for m in modes) or len({(m['l'], m['m']) for m in modes}) != len(modes):
                raise ValueError('bk_sh_multipole must contain unique supported (l,m) components.')
            self.c['bk_multipole'] = ([{'l': 0, 'mu_i': 1}] +
                ([{'l': 2, 'mu_i': i} for i in (1, 2, 3)]
                 if any(m['l'] == 2 for m in modes) else []))
        if "m" in self.c["output"]: self.c["with_stoch"] = False
        if self.c["with_nnlo_stoch"] and ("bPk" not in self.c["output"] or self.c["eft_basis"] != "eth" or self.c["real_space"] or not self.c["with_stoch"]):
            raise ValueError("'with_nnlo_stoch' requires redshift-space bPk with the ETH stochastic basis.")

        if (
            isinstance(self.c["renorm_cutoff"], bool)
            or not np.isfinite(self.c["renorm_cutoff"])
            or (self.c["renorm_cutoff"] != -1 and self.c["renorm_cutoff"] < 0)
        ):
            raise ValueError("'renorm_cutoff' must be -1 or a finite non-negative number in [h/Mpc].")
        self.c["with_uvmatch_k2"] = (self.c["with_pk"] or (self.c["with_bk"] and self.c["with_bk_stoch_loop"])) and self.c["renorm_cutoff"] >= 0 # Pk loop rows: also the internal table of a Bk-only Bstloop
        self.c["with_bk_uvmatch_k2"] = self.c["with_bk"] and self.c["renorm_cutoff"] >= 0
        if self.c["with_emu"] and self.c["with_uvmatch_k2"]:
            raise ValueError("A finite 'renorm_cutoff' is not supported with the power-spectrum emulator.")
        
        if "Cf" in self.c["output"]:
            self.c.update({"with_cf": True, "with_survey_mask": False, "with_stoch": False})
            # Cf defaults: NFFT 1024; IR resummation of the BAO peak only, as the full resummation feeds the UV-dominated, NFFT-unconverged Cct at s < 10 Mpc/h into the IR correction (~1% at the BAO peak)
            if 'fftaccboost' not in self._user_options: self.c['fftaccboost'] = 4
            if 'optiresum' not in self._user_options: self.c['optiresum'] = True
        else: self.c["with_cf"] = False
        if "Cf" in self.c["output"] and self.c["with_nnlo_counterterm"]: raise ValueError("'with_nnlo_counterterm' is not supported for correlation-function output (no Cnnlo template).")

        ### output binning (no binning under a survey mask, which includes it)
        self.c['binning_spec'] = None
        if self.c['with_binning'] and not self.c['with_survey_mask'] and ('Pk' in self.c['output'] or 'Cf' in self.c['output']):
            self.c['binning_spec'] = binning_spec({'binsize': self.c['binsize'], **(self.c['binning'] or {})}, self.c['xdata'])
            if self.c['with_cf'] and self.c['binning_spec']['method'] == 'window': raise ValueError("The binning window ('method': 'window', 'radial', 'modes') is for the power spectrum only.")
            if not self.c['with_cf']: self.c['kmax'] = max(self.c['kmax'], float(self.c['binning_spec']['edges'][1, -1]) + 0.01) # the internal grid covers the last bin
        with_binning_modes = self.c['binning_spec'] is not None and self.c['binning_spec']['scheme'] == 'modes'

        ### model multipoles: AP, the window, the 'modes' binning and the IR resummation (Q^{ll'} mixes l' = 0, 2, 4 into every l) need the hexadecapole for the measured l = 0, 2, so it is computed then; outputs keep 'multipole'
        resummed = (self.c['with_pk'] and self.c['with_resum']) or (self.c['with_bk'] and self.c['with_bk_stoch_loop'] and self.c['with_bk_resum']) # Bk-only Bstloop: resummed Pk loop rows
        self.c['multipole_model'] = 1 if self.c['real_space'] else max(self.c['multipole'], 3 if (self.c['with_ap'] or self.c['with_survey_mask'] or self.c['with_redshift_smearing'] or with_binning_modes or resummed) else 0)
        
        if self.c['with_redshift_smearing']:
            if self.c['real_space'] or "Cf" in self.c["output"]: raise ValueError("'with_redshift_smearing' needs redshift-space power spectrum (or bispectrum) multipoles.")
            if self.c['H_fid'] is None or self.c['z'] is None: raise ValueError("'with_redshift_smearing' needs 'H_fid' (fiducial H/H0) and 'z' to convert velocities into distances.")
            if not isinstance(self.c['redshift_smearing_pdf'], dict) or not {'dv', 'pdf'} <= set(self.c['redshift_smearing_pdf']): raise ValueError("'with_redshift_smearing' needs 'redshift_smearing_pdf' = {'dv': [km/s], 'pdf': [(km/s)^-1]}.")
            self.c['ap_n_GL'] = max(self.c['ap_n_GL'], 16) # the damping is narrow in mu for large vsmear
        
        if self.c['with_survey_mask'] and self.c['survey_mask_mat_kp'] is not None and self.c['survey_mask_arr_p'] is not None and self.c['survey_mask_dp']: # coarser arr_p, same ends (kmax unchanged)
            arr_p, mat_kp = resample_window(self.c['survey_mask_arr_p'], self.c['survey_mask_mat_kp'], self.c['survey_mask_dp'])
            if len(arr_p) < len(self.c['survey_mask_arr_p']): self.c['survey_mask_arr_p'], self.c['survey_mask_mat_kp'] = array(arr_p), array(mat_kp)
        if self.c['with_survey_mask'] and self.c['survey_mask_mat_kp'] is not None: # window input axis on the model multipoles (no leakage from multipoles the window does not store)
            W, n = self.c['survey_mask_mat_kp'], self.c['multipole_model']
            self.c['survey_mask_mat_kp'] = W[:, :n] if W.shape[1] >= n else pad(W, ((0, 0), (0, n - W.shape[1]), (0, 0), (0, 0)))

        if 'Pk' in self.c['output']: 
            if self.c['xdata'] is not None: 
                if self.c['kmax'] < self.c['xdata'][-1]: self.c['kmax'] = self.c['xdata'][-1] + 0.05
            
            if self.c["with_survey_mask"] and (self.c["survey_mask_arr_p"] is None or self.c["survey_mask_mat_kp"] is None): raise Exception("Survey mask: on. Please specify 'survey_mask_arr_p' and 'survey_mask_mat_kp'.")
            if self.c["with_redshift_bin"]:
                self.c.update({"with_bias": False, "with_time": False, "with_cf": True}) # even for the Pk, we first do the line-of-sight integral in configuration space, then Fourier transform the integrated Cf to get the integrated Pk
                if self.c["redshift_bin_zz"] is None or self.c["redshift_bin_nz"] is None: raise Exception("You asked to account for the galaxy counts distribution over a redshift bins. Please provide a distribution 'redshift_bin_nz' and corresponding 'redshift_bin_zz'.")
            if self.c["with_wedge"] and self.c["wedge_mat_wl"] is None: raise Exception("Please specify 'wedge_mat_wl'.")

            if self.c['with_emu']: 
                self.c['with_time'] = True
                self.c['with_exact_time'] = True

            if self.c["with_survey_mask"]:
                self.c["kmax"] = self.c["survey_mask_arr_p"][-1] + 0.01

        if "bm" in self.c["output"]: self.c["halohalo"] = False 
        else: self.c["halohalo"] = True
        if self.c["with_uvmatch_k2"] and not self.c["halohalo"]:
            raise ValueError("A finite 'renorm_cutoff' is not supported for tracer-matter cross spectra.")
        if self.c["with_uvmatch_k2"] and self.c["with_tidal_alignments"]:
            raise ValueError("A finite 'renorm_cutoff' is not supported with tidal-alignment loops.")
        
        self.c["with_common_nonequal_time"] = False # this is to pass for the common Class to setup the numbers of loops (22 and 13 gathered by default)
        if self.c["with_nonequal_time"]:
            self.c.update({"with_bias": False, "with_time": False, "with_common_nonequal_time": True}) # with_common_nonequal_time is to pass for the common Class to setup the numbers of loops (22 and 13 seperated since they have different time dependence)
            if self.c["z1"] is None or self.c["z2"] is None: print("Please specify 'z1' and 'z2' for nonequaltime correlator. ")

        if self.c["with_quintessence"]: self.c["with_exact_time"] = True
        if self.c["mg"] is not None:
            for key in ("with_quintessence", "with_nonequal_time", "with_redshift_bin", "with_emu"):
                if self.c.get(key): raise ValueError(f"Modified gravity ('mg') cannot be combined with '{key}'.")
            self.c["with_exact_time"] = True

        if self.c["with_ap"] and (self.c["H_fid"] is None or self.c["D_fid"] is None):
                raise Exception("You asked to apply the AP effect. Please specify 'H_fid' and 'D_fid'.")
        if self.c["ap_n_GL"] < 1:
            raise ValueError("'ap_n_GL' must be a positive integer.")
        
        if self.c['with_bk_tree_level']: 
            self.c['with_bk_irsub'], self.c['with_bk_uvsub_tadpole'], self.c['with_bk_uvmatch_k2'] = False, False, False
            if self.c['with_bk_nnlo']: raise ValueError("'with_bk_nnlo' is beyond tree level: not available with 'with_bk_tree_level'.")
            if self.c['with_bk_stoch_loop']: raise ValueError("'with_bk_stoch_loop' is a one-loop term: not available with 'with_bk_tree_level'.")
        if self.c['with_bk'] and self.c['with_bk_stoch_loop']:
            if self.c['with_bias'] or self.c['with_emu'] or self.c['with_nonequal_time']: raise NotImplementedError("'with_bk_stoch_loop' needs the bias-independent Pk loop templates (with_bias = False, no emulator, equal time).")
            if self.c['with_pk'] and self.c['with_bk_resum'] and not self.c['with_resum']: raise ValueError("'with_bk_stoch_loop' takes the Pk loop rows resummed with the Bk (with_bk_resum): set 'with_resum' as well in a joint run.")

        if self.c['bk_resum_method'] == 'aniso' and self.c['with_exact_tree_tripoSH']: self.c['bk_resum_method'] = 'iso' # the exact analytic tree has no angular grid
        self.c['with_bk_resum_aniso'] = self.c['with_bk'] and self.c['with_bk_resum'] and self.c['bk_resum_method'] == 'aniso' and not self.c['real_space'] # its 4x4 operators need the four L <= 2 components
        if self.c["with_exact_tree_tripoSH"] and (
            self.c["with_bk_ap"] or self.c["with_exact_time"]
        ):
            raise ValueError(
                "'with_exact_tree_tripoSH' is an EdS/no-AP debug path and cannot "
                "be combined with 'with_bk_ap' or 'with_exact_time'."
            )
        if self.c['with_bk_ap'] and (self.c['H_fid'] is None or self.c['D_fid'] is None):
            raise ValueError("Bispectrum AP requires 'H_fid' and 'D_fid'.")
        
        if self.c["with_fnl"] and self.c["fnl_shape"] == None: raise Exception("Please specify \'fnl_shape\' (list of): \'equilateral\', \'orthogonal\', \'local\'")

        if self.c['with_bk']: 
            if self.c["eft_basis"] != "eth":
                raise ValueError(
                    "Bispectrum outputs require 'eft_basis': 'eth'; "
                    f"the legacy '{self.c['eft_basis']}' basis is supported for Pk-only outputs."
                )
            if self.c['with_bk_survey_mask'] and self.c['bk_basis'] == 'legendre': self.c['bk_kmax'] = max(float(self.c['bk_kmax']), self.c['bk_survey_mask']['pmax'] + 0.01) # the grid covers the kept inputs; bk_kmax (0.21, where the node laws were optimised) is a floor
            elif self.c['with_bk_survey_mask']: self.c['bk_kmax'] = float(npmax(self.c['bk_survey_mask']['arr_p'])) + 0.01 # a Python float: grid limits enter Python min/max under jit
            if self.c['bk_accboost'] not in (1, 2): raise ValueError(f"'bk_accboost' must be 1 or 2, not {self.c['bk_accboost']}.")
            if self.c['with_bk_tripoSH']:
                if self.c['k12'] is None: raise Exception("For \'output\': \'_Bk\' in the tripoSH basis (\'with_bk_tripoSH\': True), please specify central pair bins \'k12\'.")
                bk_tripoSH_mono_only = (
                    len(self.c['bk_tripoSH_multipole']) == 1 and
                    self.c['bk_tripoSH_multipole'][0]['l1'] == 0 and
                    self.c['bk_tripoSH_multipole'][0]['l2'] == 0 and
                    self.c['bk_tripoSH_multipole'][0]['L'] == 0
                )
                self.c['bk_survey_mask_mono_only'] = self.c['bk_survey_mask_mono_only'] and self.c['with_bk_survey_mask'] and bk_tripoSH_mono_only
                l0l2 = [{'l': 0, 'mu_i': 1}, {'l': 2, 'mu_i': 1}, {'l': 2, 'mu_i': 2}, {'l': 2, 'mu_i': 3}]
                for bl in self.c['bk_tripoSH_multipole']: 
                    if bl['L'] == 2: self.c['bk_multipole'] = l0l2
                if self.c['with_bk_survey_mask']: self.c['bk_multipole'] = [{'l': 0, 'mu_i': 1}] if self.c['bk_survey_mask_mono_only'] else l0l2
            elif self.c['k123'] is None: raise Exception("For \'output\': \'_Bk\', please specify central triple bins \'k123\'.")
            labelled = self.c['with_bk_tripoSH'] or self.c['bk_basis'] == 'sh' or self.c['with_bk_binning'] or self.c['with_bk_survey_mask'] or self.c['with_bk_ap'] or self.c['with_redshift_smearing'] or self.c['with_bk_resum_aniso']
            if not labelled and not self.c['with_bk_tree_level'] and any(m['l'] == 2 for m in self.c['bk_multipole']): # without the labelled spline (all three quadrupoles, restore_legendre_symmetries), the loops come out in the sorted labels while the tree takes the given legs
                for key in ('k123', 'k123_eff'):
                    k = None if self.c[key] is None else np.asarray(self.c[key], dtype=float).reshape(3, -1)
                    if k is not None and np.any(np.diff(k, axis=0) < -1e-9 * k[1:]): raise ValueError("'%s' must have ascending sides k1 <= k2 <= k3 per triangle at one loop with quadrupoles and no AP, smearing, aniso resummation, binning or window (a quadrupole along the largest side is {'l': 2, 'mu_i': 3}); %d triangles are not." % (key, int(np.sum(np.any(np.diff(k, axis=0) < -1e-9 * k[1:], axis=0)))))
            b = config_binning(self.c, 'bk_')
            if self.c['with_bk_tripoSH'] and b is not None:
                if set(b) - {'binsize'}: raise ValueError("TripoSH Bk binning takes 'binsize' only (continuous shells).")
                self.c['bk_binsize'] = float(b['binsize'])
            self.c['bk_binning_spec'] = bk_binning_spec(b, self.c['k123']) if b is not None and not self.c['with_bk_tripoSH'] else None
            if not self.c['with_bk_survey_mask']: # the splines clamp every query beyond the grid: extend it to the data legs (bin edges included), as for windows; bk_kmax (0.21) is a floor
                if self.c['with_bk_tripoSH']: legs = float(npmax(self.c['k12'])) + (float(self.c['bk_binsize'] or 0.) / 2. if self.c['with_bk_binning'] else 0.)
                else: legs = max([float(npmax(self.c[key])) for key in ('k123', 'k123_eff') if self.c[key] is not None] + ([float(np.max(self.c['bk_binning_spec']['hi']))] if self.c['bk_binning_spec'] is not None else []))
                if legs > float(self.c['bk_kmax']) + 1e-9: self.c['bk_kmax'] = legs + 0.01 # margin for the AP dilation (|q - 1| <~ 4%) and the spline end
            if self.c['with_bk_stoch_loop'] and not self.c['with_bk_tree_level']: # Bstloop splines the Pk loop rows on the internal Pk grid (to max(0.3, kmax)) at the Bk legs: extend it to them
                legs = (2. if self.c['with_bk_tripoSH'] else 1.) * float(self.c['bk_kmax'])
                if self.c['k123'] is not None and not self.c['with_bk_tripoSH']: legs = max(legs, float(npmax(self.c['k123'])) + float(self.c['bk_binsize'] or 0.))
                if legs > 0.3: self.c['kmax'] = max(float(self.c['kmax']), legs + 0.01)

            # Finalize the internal Legendre components before resolving loop
            # matrices. TripoSH L=2 and survey convolution can expand a single
            # requested component to the monopole plus all three quadrupole legs.
            matrix_multipoles = internal_multipoles(
                self.c['bk_multipole'], with_ap=self.c['with_bk_ap'] or self.c['with_redshift_smearing'] or self.c['with_bk_resum_aniso'],
                with_binning=self.c['with_bk_binning'] and not self.c['with_bk_tripoSH'] and not self.c['with_bk_survey_mask'],
            )
            self._bk_matrix_multipoles = matrix_multipoles # load_engines orders the loop matrices accordingly, from their 'l', 'mu_i' attributes
            if not self.c['with_bk_tree_level']:
                if self.c['bk_loop_matrix_path'] is not None:
                    if len(self.c['bk_loop_matrix_path']) < len(matrix_multipoles):
                        raise ValueError(f"Bispectrum loop matrices must cover all internal Legendre components {matrix_multipoles} (any order): got {len(self.c['bk_loop_matrix_path'])} entries.")
                else: # bk_common.LOOP_GRID; beyond its kmax, the default matrices stitched to their extension LOOP_GRID_EXT when there is one
                    tsh, b = self.c['with_bk_tripoSH'], self.c['bk_accboost']; ext = b in LOOP_GRID_EXT.get(bool(tsh), {}) and float(self.c['bk_kmax']) > LOOP_GRID[bool(tsh)][b]['kmax'] + 1e-9
                    labels = ['l%smu%s' % (m['l'], 0 if m['l'] == 0 else m['mu_i']) for m in matrix_multipoles]
                    self.c['bk_loop_matrix_path'] = [[os.path.join(_get_path_cache(), loop_matrix_name(l, tsh, b)), os.path.join(_get_path_cache(), loop_matrix_ext_name(l, tsh, b))] if ext else os.path.join(_get_path_cache(), loop_matrix_name(l, tsh, b)) for l in labels]

class BiasCorrelator(Correlator):
    """`Correlator` that does not build the engines by default (`load_engines=False`)"""
    
    def __init__(self, config_dict=None, load_engines=False):
        Correlator.__init__(self, config_dict, load_engines=load_engines)

def translate_catalog_to_dict(catalog):
    """{name: current value} of an option catalog"""
    newdict = dict.fromkeys(catalog)
    for key, option in zip(catalog, catalog.values()):
        newdict[key] = option.value
    return newdict

def typename(onetype):
    """Names of the allowed type(s) of an option"""
    if isinstance(onetype, tuple): return [t.__name__ for t in onetype]
    else: return [onetype.__name__]

class Option(object):
    """Configuration option or cosmology input: allowed type(s) `type`, allowed values `list` (None: any), `description`, `default` and current `value`"""

    def __init__(self, config_name, config_type, config_list=None, description='', default=None, verbose=False):

        self.verbose = verbose
        self.name = config_name
        self.type = config_type
        self.list = config_list
        self.description = description
        self.default = default
        self.value = None

    def check(self, config_key, config_value):
        """Store `config_value` in `value` if valid (type; allowed value, a string passing if it is a substring of one; 0-d JAX floats for float options); returns whether it passed (a failure only prints and keeps the previous value)"""
        is_config = False
        if self.verbose: print("\'%s\': \'%s\'" % (config_key, config_value))
        allowed_types = self.type if isinstance(self.type, tuple) else (self.type,)
        # Keep JAX scalars intact so eager calls and differentiation accept
        # the same floating-point inputs without converting tracers to float.
        is_jax_scalar = (
            is_jax
            and float in allowed_types
            and isinstance(config_value, (jax.Array, jax.core.Tracer))
            and config_value.ndim == 0
            and np.issubdtype(config_value.dtype, np.floating)
        )
        if isinstance(config_value, self.type) or is_jax_scalar:
            if self.list is None: is_config = True
            elif isinstance(config_value, str):
                if any(config_value in o for o in self.list): is_config = True
            elif isinstance(config_value, (int, float, bool)):
                if any(config_value == o for o in self.list): is_config = True
        if is_config:
            self.value = config_value
        else: 
            self.error(config_value)
        return is_config
    def error(self, config_value):
        """Print (not raise) the input error"""
        if self.list is None:
            try: raise Exception("Input error in '%s'; expecting: %s (but provided: %s). Check Correlator.info() in any doubt." % (self.name, typename(self.type), type(config_value)))
            except Exception as e: print(e)
        else:
            try: raise Exception("Input error in '%s'; expecting: %s (but provided: %s). Check Correlator.info() in any doubt." % (self.name, self.list, type(config_value)))
            except Exception as e: print(e)
