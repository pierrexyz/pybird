"""Data input/output of the likelihood: ReadWrite (HDF5 data files, formatting, best-fit outputs) and deprecated module-level wrappers."""
import os
import warnings

import numpy as np
from pybird.module import *
from pybird.utils import wedge_rotation_matrix
from pybird._binning import config_binning, data_binning, resolve_binning
from pybird._io_hdf5 import (
    get_dict_from_hdf5,
    get_dict_from_hdf5_quantized,
    load_data_file,
    load_hdf5,
    save_dict_to_hdf5,
    save_hdf5,
)
from pybird._io_format import (
    _infer_n_pk_ell,
    _normalize_pk_cuts,
    _outputs_set,
    _parse_multipole_name,
    _resolve_bk_multipole_cuts,
    _resolve_bk_pair_cut,
    _resolve_bk_scalar_cut,
)
from pybird._io_schema import (
    normalize_data_schema,
    resolve_config,
    resolve_data_options,
)
class ReadWrite(object):
    """Reads PyBird data files (P_ell, xi_ell, B, BAO-rec alphas, covariances; one HDF5 group per sky) into the per-sky data and Correlator configs of a
    likelihood, and writes data files (write_common, write_pk, write_cf, write_bk, write_bao_rec) and best-fit outputs (write)."""
    def __init__(self):
        pass

    def read(self, c, verbose=True, return_config=False):
        """Read, check and format the data file of a likelihood config.

        Args:
            c: likelihood config (data_path, data_file, output, sky with per-sky cuts, options); allow_pickle opts in to legacy pickled NumPy files.
            return_config: also return the resolved config (defaults filled, data-dependent options and the default bk_multipole set).

        Returns:
            (raw_data, fc_sky, fd_sky): the file as a dict, and per sky the Correlator config and the formatted data (y, mask, precision p, covariance c, ...);
            with return_config, (resolved, raw_data, fc_sky, fd_sky).
        """
        data = os.path.join(c['data_path'], c['data_file'])
        if not os.path.isfile(data): raise Exception("%s not found" % data)
        elif verbose: print ('reading data file: %s' % data)
        raw_data = load_data_file(data, allow_pickle=bool(c.get('allow_pickle', False))) # legacy pickled NumPy files: explicit opt-in
        d = normalize_data_schema(raw_data)
        resolved = resolve_data_options(resolve_config(c), d, verbose=verbose)
        from pybird._io_format import resolve_bk_multipole
        resolved = resolve_bk_multipole(resolved, d) # the default Bk multipoles, seen by the Correlator, the Likelihood and the fake writer
        from pybird._io_bk_window import format_bk_windows
        d = format_bk_windows(resolved, d, verbose=verbose)
        self._check(resolved, d, verbose=verbose)
        fd_sky = self.format(resolved, d, verbose=verbose) # skylist of formatted data dict for Likelihood
        fc_sky = self.config(resolved, fd_sky)             # skylist of formatted config dict for Correlator
        if return_config:
            return resolved, raw_data, fc_sky, fd_sky
        return raw_data, fc_sky, fd_sky

    def check(self, c, d, verbose=True):
        """Check the data dict d against the likelihood config c (outputs, multipoles, cuts, windows, AP fiducial...); returns the resolved config."""
        normalized = normalize_data_schema(d)
        resolved = resolve_data_options(resolve_config(c), normalized, verbose=verbose)
        self._check(resolved, normalized, verbose=verbose)
        return resolved

    def _check(self, c, d, verbose=True):

        outputs = _outputs_set(c)
        supported = {'bPk', 'bCf', 'bBk'}
        if not outputs <= supported:
            raise Exception("Unsupported outputs in config: %s" % (outputs - supported))
        if 'bCf' in outputs and len(outputs) > 1:
            raise Exception("bCf cannot currently be combined with another output")

        # Per sky checks
        for sky, cuts in c['sky'].items():
            if verbose: print('-----------------------')
            if sky not in d: raise Exception("no sky: %s in data" % sky)
            elif verbose: print('sky: %s' % sky)

            # Make sure requested outputs exist for this sky
            for out in outputs:
                if out not in d[sky]:
                    raise Exception("no output: %s in data for sky %s" % (out, sky))
            if verbose: print('output: %s' % c['output'])

            # Wedge
            if c['with_wedge']:
                def _validate_mu_edges(mu_edges, *, sky=None):
                    mu = np.asarray(mu_edges, dtype=float)
                    if mu.ndim != 1 or mu.size < 2: raise ValueError(f"{'' if sky is None else f'[{sky}] '}mu_edges must be 1D with length >= 2; got shape {mu.shape}.")
                    if not np.all(np.diff(mu) > 0): raise ValueError(f"{'' if sky is None else f'[{sky}] '}mu_edges must be strictly increasing; got {mu}.")
                    if np.any(mu < -1.0) or np.any(mu > 1.0): raise ValueError(f"{'' if sky is None else f'[{sky}] '}mu_edges must lie within [-1,1]; got {mu}.")
                    return mu  
                wt = c['wedge_type']
                if self._is_mu_edges(wt):
                    mu_edges = _validate_mu_edges(wt)  # keep this for later use
                    if verbose: print(f"wedge (mu-edges): {mu_edges.tolist()}")
                else:
                    if wt not in ['PA-w1-w2', 'Q0-w1-w2', 'PA-P0-P2', 'PA-P2', 'P0-P2-P4-Q0']: raise Exception("no wedge_type %s" % wt)
                    if verbose: print(f"wedge (rotation in ℓ-space): {wt}")

            # Pk-specific checks
            if 'bPk' in outputs:
                ddpk = d[sky]['bPk']
                # number of stored multipoles, and requested ones
                n_pk_ell = _infer_n_pk_ell(ddpk)
                if c['multipole'] > n_pk_ell:
                    raise Exception("no %s multipoles in data, but %s" % (c["multipole"], n_pk_ell))
                elif verbose: print('multipole: %s / stored: %s' % (c['multipole'], n_pk_ell))

                # normalize and validate cuts (backward compat)
                pkcuts = _normalize_pk_cuts(cuts, sky, c['multipole'], verbose=verbose)
                if verbose:
                    print('Pk min (per ℓ): %s' % pkcuts['min_pk'])
                    print('Pk max (per ℓ): %s' % pkcuts['max_pk'])

                # BAO-rec presence if enabled
                if c['with_bao_rec']:
                    if 'bao_rec' not in d[sky]: raise Exception("no bao_rec in data")
                    if verbose: print('bao rec: on')

                # AP fiducial if enabled
                if c['with_ap']:
                    if 'fid' not in d[sky]: raise Exception('no fiducial cosmology in data, cannot apply AP')
                    if verbose: print('coordinate (AP) distortion: on')

                # survey mask (Pk only)
                if c['with_survey_mask']:
                    if 'survey_mask' not in ddpk: raise Exception('no survey mask in Pk data')
                    if verbose: print('survey mask (Pk): on')

                # binning (Pk only)
                if c['with_binning'] and not c['with_survey_mask']:
                    if data_binning(ddpk) is None and config_binning(c) is None: raise Exception('no binning information in the Pk data or config (binning, binsize)')
                    if verbose: print('binning (Pk): on')

                # redshift selection (global per sky)
                if c['with_redshift_bin']:
                    if 'redshift' not in d[sky]: raise Exception('no redshift information in data')
                    if verbose: print('redshift selection: on')

            # Cf-specific checks
            if 'bCf' in outputs:
                ddcf = d[sky]['bCf']
                if c['multipole'] > ddcf['multipole']:
                    raise Exception("no %s multipoles in data, but %s" % (c["multipole"], ddcf['multipole']))
                if len(cuts['min']) != c['multipole'] or len(cuts['max']) != c['multipole']:
                    raise Exception("Cf min/max bounds must match the requested multipoles")
                if c['with_binning'] and data_binning(ddcf) is None and config_binning(c) is None:
                    raise Exception('no binning information in the Cf data or config (binning, binsize)')
                if c['with_ap'] and 'fid' not in d[sky]:
                    raise Exception('no fiducial cosmology in data, cannot apply AP')
                if c['with_bao_rec'] and 'bao_rec' not in d[sky]:
                    raise Exception('no bao_rec in data')

            # Bk-specific checks
            if 'bBk' in outputs:
                ddbk = d[sky]['bBk']
                # basic required arrays: accept either triangle-format 'k123' OR pair-format 'k12'
                # also accept stored multipoles in either legendre-style ('l0','l2mu_1',...) or tripoSH-style ('000','202',...)
                import re
                has_k123 = 'k123' in ddbk
                has_k12 = 'k12' in ddbk
                multipole_keys = list(ddbk.keys())
                has_legendre = (('multipoles' in ddbk and 'multipole_meta' in ddbk) or any(_parse_multipole_name(k)[0] is not None for k in multipole_keys))
                has_tripo = any(re.match(r'^\d{3}$', str(k)) for k in multipole_keys)
                if not (has_k123 or has_k12 or has_tripo):
                    raise Exception("missing Bk field 'k123' or 'k12' (or tripoSH multipoles) in data for sky %s" % (sky))
                if not (has_legendre or has_tripo):
                    raise Exception("missing Bk multipoles: expected Legendre-style keys, ('multipoles' and 'multipole_meta'), or tripoSH numeric keys in data for sky %s" % (sky))
                if 'cov' not in d[sky] or 'cov_bk' not in d[sky]['cov']:
                    raise Exception("missing cov_bk in d[%s]['cov']" % sky)
                # AP fiducial if enabled
                if c['with_bk_ap']:
                    if 'fid' not in d[sky]: raise Exception('no fiducial cosmology in data, cannot apply AP')
                    if verbose: print('coordinate (AP) distortion: on')

                # bk survey mask option
                if c['with_bk_survey_mask']:
                    if 'survey_mask' not in ddbk: raise Exception('with_bk_survey_mask=True but no survey_mask in Bk data')
                    if verbose: print('survey mask (Bk): on')

                # bk cuts: allow min_bk/max_bk per sky, else fall back to global kmin_bk/kmax_bk
                raw_kmin_bk = cuts.get('min_bk', c.get('kmin_bk', None))
                raw_kmax_bk = cuts.get('max_bk', c.get('kmax_bk', None))
                is_tripo_format = has_k12 or has_tripo
                if is_tripo_format:
                    is_diag_pairs = False
                    if has_k12:
                        k12 = array(ddbk.get('k12'))
                        if k12.ndim == 2:
                            if k12.shape[0] == 2 and k12.shape[1] >= 1:
                                is_diag_pairs = allclose(k12[0], k12[1])
                            elif k12.shape[1] == 2 and k12.shape[0] >= 1:
                                is_diag_pairs = allclose(k12[:, 0], k12[:, 1])
                    if is_diag_pairs and ('bk_tripoSH_multipole' in c):
                        nmult_bk = len(c['bk_tripoSH_multipole'])
                        kmin_bk = _resolve_bk_multipole_cuts(raw_kmin_bk, nmult_bk, c.get('kmin_bk', None), sky=sky, name='min_bk')
                        kmax_bk = _resolve_bk_multipole_cuts(raw_kmax_bk, nmult_bk, c.get('kmax_bk', None), sky=sky, name='max_bk')
                        if any(v is None for v in [*kmin_bk, *kmax_bk]):
                            if verbose: print('Bk cuts use global kmin_bk/kmax_bk (if set)')
                        else:
                            if verbose: print('Bk diagonal tripoSH k-range per multipole: min=%s, max=%s' % (kmin_bk, kmax_bk))
                    else:
                        kmin_bk = _resolve_bk_pair_cut(raw_kmin_bk, c.get('kmin_bk', None))
                        kmax_bk = _resolve_bk_pair_cut(raw_kmax_bk, c.get('kmax_bk', None))
                        if any(v is None for v in (*kmin_bk, *kmax_bk)):
                            if verbose: print('Bk cuts use global kmin_bk/kmax_bk (if set)')
                        else:
                            if verbose: print('Bk pair k-range: k1 in [%s, %s], k2 in [%s, %s]' % (kmin_bk[0], kmax_bk[0], kmin_bk[1], kmax_bk[1]))
                else:
                    requested_bk = c.get('bk_multipole', None)
                    if isinstance(requested_bk, (list, tuple)):
                        nmult_bk = len(requested_bk)
                    elif requested_bk is None:
                        nmult_bk = 1
                    else:
                        nmult_bk = int(requested_bk)

                    kmin_bk = _resolve_bk_multipole_cuts(
                        raw_kmin_bk, nmult_bk, c.get('kmin_bk', None),
                        sky=sky, name='min_bk',
                    )
                    kmax_bk = _resolve_bk_multipole_cuts(
                        raw_kmax_bk, nmult_bk, c.get('kmax_bk', None),
                        sky=sky, name='max_bk',
                    )
                    if any(v is None for v in [*kmin_bk, *kmax_bk]):
                        if verbose: print('Bk cuts use global kmin_bk/kmax_bk (if set)')
                    elif verbose:
                        print('Bk min (per multipole): %s' % kmin_bk)
                        print('Bk max (per multipole): %s' % kmax_bk)

            # loop prior
            if c.get('with_loop_prior', False):
                if verbose: print('loop prior: on')

            if verbose: print('-----------------------')
        return


    def config(self, c, fd_sky):
        """Per-sky Correlator configs: every Correlator option present in c, then the data-derived values (z, xdata, kmax, masks, binning, k123,
        H_fid, D_fid, bk_loop_matrix_path per sky, redshift smearing...), which take precedence."""
        c = resolve_config(c)
        from pybird.correlator import Correlator
        options_for_correlator = [option for option in Correlator().c_catalog if option != 'bk_loop_matrix_path'] # every Correlator option (a hand-written list silently dropped the others); per-sky data below take precedence; loop matrix paths are resolved per sky below
        outputs = _outputs_set(c)

        fc_sky = []  # skylist of formatted config dict for Correlator

        for i_sky, (sky, fd) in enumerate(zip(c['sky'].keys(), fd_sky)):
            fc = {}

            # copy global options
            for option in options_for_correlator:
                if option in c:
                    fc[option] = c[option]

            # allow per-sky nbar
            if 'nd' in c['sky'][sky]: fc['nd'] = float(c['sky'][sky]['nd'])
            elif 'nd' in c: 
                if isinstance(c['nd'], (list, ndarray)) and len(c['nd']) == len(c['sky']): fc['nd'] = float(c['nd'][i_sky])
                elif np.isscalar(c['nd']): fc['nd'] = float(c['nd'])
            fc['z'] = fd['z']

            # Pk pieces (if present)
            if 'bPk' in outputs:
                if 'x' in fd: fc['xdata'] = array(fd['x'])
                if fd.get('x_arr') is not None and len(fd['x_arr']): # kmax margin (as before)
                    if c.get('with_survey_mask'):
                        fc['kmax'] = float(max(array([k[-1] for k in fd['x_arr']])) + 0.1)
                    else:
                        fc['kmax'] = float(max(array([k[-1] for k in fd['x_arr']])) + 0.05)

                # Survey mask (Pk)
                if c.get('with_survey_mask'):
                    fc.update({
                        'survey_mask_arr_p': fd['survey_mask_arr_p'],
                        'survey_mask_mat_kp': fd['survey_mask_mat_kp'],
                    })
            
                # Binning (Pk): the data's, else the config's
                if c.get('with_binning'): fc.pop('binsize', None); fc['binning'] = resolve_binning(fd.get('binning'), config_binning(c), name='%s: binning' % sky)

                # Wedge (Pk)
                if c.get('with_wedge') and ('wedge_mat_wl' in fd):
                    fc['wedge_mat_wl'] = fd['wedge_mat_wl']

                # Redshift selection
                if c.get('with_redshift_bin'):
                    # accept either naming from formatter
                    if 'redshift_bin_z' in fd and 'redshift_bin_nz' in fd:
                        fc.update({'redshift_bin_zz': fd['redshift_bin_z'],
                                'redshift_bin_nz': fd['redshift_bin_nz']})
                    elif 'redshift_bin_zz' in fd and 'redshift_bin_nz' in fd:
                        fc.update({'redshift_bin_zz': fd['redshift_bin_zz'],
                                'redshift_bin_nz': fd['redshift_bin_nz']})

            if 'bCf' in outputs:
                fc['xdata'] = array(fd['x'])
                if c.get('with_binning'): fc.pop('binsize', None); fc['binning'] = resolve_binning(fd.get('binning'), config_binning(c), name='%s: binning' % sky)
                if c.get('with_wedge') and 'wedge_mat_wl' in fd:
                    fc['wedge_mat_wl'] = fd['wedge_mat_wl']

            # Bk pieces (if requested)
            if 'bBk' in outputs: 
                if fd.get('k123') is not None: fc['k123'] = fd['k123']
                if fd.get('k123_eff') is not None: fc['k123_eff'] = fd['k123_eff']

                # forward pair-format keys when present (tripoSH)
                if fd.get('k12') is not None: fc['k12'] = fd['k12']
                if fd.get('k12_eff') is not None: fc['k12_eff'] = fd['k12_eff']

                # Per-sky loop matrices override the global default.
                if not c.get('with_bk_tree_level'):
                    if 'bk_loop_matrix_path' in c['sky'][sky]:
                        fc['bk_loop_matrix_path'] = c['sky'][sky]['bk_loop_matrix_path']
                    elif 'bk_loop_matrix_path' in c:
                        fc['bk_loop_matrix_path'] = c['bk_loop_matrix_path']
            
                # Survey mask (Bk)
                if c.get('with_bk_survey_mask'):
                    fc['bk_survey_mask'] = fd['bk_survey_mask']

                # Bk binning stored with the data: it wins over the config's
                if fd.get('bk_binning') is not None: fc.pop('bk_binsize', None); fc['bk_binning'] = resolve_binning(fd['bk_binning'], config_binning(c, 'bk_'), name='%s: bk_binning' % sky)

                from pybird._io_bk_trim import configure_bk_output
                configure_bk_output(c, fd, fc)

             # AP fiducial
            if c.get('with_ap') or c.get('with_bk_ap'):
                fc.update({'H_fid': fd['fid']['H'], 'D_fid': fd['fid']['D']})

            # redshift smearing: per sky, only where the data carry a velocity-error PDF (its fiducial H converts velocities)
            fc['with_redshift_smearing'] = bool(c.get('with_redshift_smearing')) and fd.get('redshift_error') is not None
            if fc['with_redshift_smearing']:
                if str(fd['redshift_error'].get('dv_unit', 'km/s')) != 'km/s': raise ValueError(f"[{sky}] redshift_error dv must be in km/s.")
                fc.update({'redshift_smearing_pdf': fd['redshift_error'], 'H_fid': fd['fid']['H'], 'D_fid': fd['fid']['D']})

            fc_sky.append(fc)

        return fc_sky


    def _format_cf(self, c, data, verbose=True):
        from pybird._io_format import format_cf
        normalized = normalize_data_schema(data)
        resolved = resolve_data_options(resolve_config(c), normalized, verbose=False)
        return format_cf(self, resolved, normalized, verbose=verbose)

    def format(self, c, data, verbose=True):
        """Formatted data per sky (data vector [Pk | Bk | alphas] after cuts, masks, precision and covariance): see _io_format.format_data."""
        from pybird._io_format import format_data
        normalized = normalize_data_schema(data)
        resolved = resolve_data_options(resolve_config(c), normalized, verbose=False)
        return format_data(self, resolved, normalized, verbose=verbose)
    def write(self, c, fd_sky, out=None):
        """Write best-fit outputs (out, per sky) or the data alone (out=None) following c['write']: fake HDF5 file, ASCII tables, plots."""
        from pybird._io_output import write_output
        return write_output(self, c, fd_sky, out=out)


    def write_common(self, d_sky, zmin, zmax, zeff, Omega_m_fid, H_fid, D_fid):
        """Store the groups z/{min, max, eff} and fid/{Omega_m, H, D} of a sky (H = H(z)/H0, D = D_A H0/c of the fiducial cosmology)."""
        d_sky.update({ 
           'z': {'min': zmin, 'max': zmax, 'eff': zeff}, 
           'fid': {'Omega_m': Omega_m_fid, 'H': H_fid,  'D': D_fid}, 
        })
        return 
    
    def write_pk(self, d_sky, mult_pk, kk, pk, cov_pk, nsims=0, survey_mask_arr_p=None, survey_mask_mat_kp=None, binsize=None, binning=None):
        """Store bPk/{multipole, x, l0, l2, ..., survey_mask, binsize, binning} and cov/{cov_pk, nsims}: pk (mult_pk, Nk) at kk (h/Mpc),
        cov_pk (mult_pk Nk, mult_pk Nk) multipole-major; nsims <= 0: no Hartlap correction."""
        if 'cov' not in d_sky: d_sky['cov'] = {}
        d_sky['cov']['cov_pk'] = cov_pk
        d_sky['cov']['nsims'] = nsims
        d_sky['bPk'] = {
            'multipole': mult_pk,
            'x': kk,
            'survey_mask': {'arr_p': survey_mask_arr_p, 'mat_kp': survey_mask_mat_kp},
            'binsize': binsize,
            'binning': binning, # {'binsize' or 'edges', 'boxsize', 'scheme'} (pybird/_binning.py)
        }
        for i, l in enumerate(range(0, 2 * mult_pk, 2)): d_sky['bPk']['l%s' % l] = pk[i]
        return
    
    def write_cf(self, d_sky, mult_cf, ss, cf, cov_cf, nsims_cov_cf=0, binsize=None, binning=None):
        """Store bCf/{multipole, x, l0, l2, ..., binsize, binning} and cov/{cov_cf, nsims}: cf (mult_cf, Ns) at ss (Mpc/h)."""
        if 'cov' not in d_sky: d_sky['cov'] = {}
        d_sky['cov']['cov_cf'] = cov_cf
        d_sky['cov']['nsims'] = nsims_cov_cf
        d_sky['bCf'] = {'multipole': mult_cf, 'x': ss, 'binsize': binsize, 'binning': binning}
        for i, l in enumerate(range(0,2*mult_cf,2)): d_sky['bCf']['l%s' % l] = cf[i]
        return 
    
    def write_bk(self, d_sky, bk_arr, k123=None, cov_bk=None, nsims=0,
                 survey_mask_arr_k=None, survey_mask_arr_p=None, survey_mask_mat_kp=None,
                 cov_pkbk=None, bk_multipole=None, k123_eff=None, k12=None, k12_eff=None,
                 survey_mask=None, binning=None):
        """
        Store bispectrum multipoles in d_sky['bBk'] (and cov/{cov_bk, nsims, cov_pkbk}).

        bk_arr is 1D (monopole) or (nmult, M), multipole-major; on k123 (3, M) ascending (Legendre) or the pairs k12 (tripoSH).
        bk_multipole: metadata per row, [{'l', 'mu_i'}] (keys l0, l2mu_1, ...) or [{'code': '202'}] (tripoSH); defaults to an existing bBk/bk_multipole,
        else l = 0, 2, ... with mu_i = 1 (tripoSH: '000', one row only). It is written as bBk/bk_multipole and fixes the stored (covariance block) order. binning is the triangle binning ({'binsize' or 'edges', 'boxsize', 'scheme'}).
        survey_mask stores a complete window dictionary (arr_k, arr_p, mat_kp, input/output Legendre labels (l, mu_i), triangle grids,
        normalisation metadata); its mat_kp may be the path of an HDF5 file (relative to the data file). It cannot be combined with the
        legacy survey_mask_arr_*/mat_kp arguments.
        """
        if 'cov' not in d_sky: d_sky['cov'] = {}
        d_sky['cov']['cov_bk'] = cov_bk
        d_sky['cov']['nsims'] = nsims
        if cov_pkbk is not None: d_sky['cov']['cov_pkbk'] = cov_pkbk

        existing_meta = d_sky.get('bBk', {}).get('bk_multipole')
        bk_a = array(bk_arr)
        if bk_a.ndim == 1: bk_a = bk_a[None, :]
        elif bk_a.ndim != 2:
            raise ValueError('bk_arr must be 1D or 2D array')

        nmult = bk_a.shape[0]
        meta = bk_multipole if bk_multipole is not None else existing_meta
        if meta is None:
            if k12 is not None:
                if nmult != 1:
                    raise ValueError('bk_multipole metadata is required for multi-component tripoSH data')
                meta = [{'code': '000'}]
            else:
                meta = [{'l': 2*i, 'mu_i': 1} for i in range(nmult)]
        if len(meta) != nmult:
            raise ValueError('multipole metadata length does not match bk array first dimension')

        d_sky['bBk'] = {}
        if k12 is not None:
            d_sky['bBk']['k12'] = k12
            if k12_eff is not None: d_sky['bBk']['k12_eff'] = k12_eff
        else:
            d_sky['bBk']['k123'] = k123
            if k123_eff is not None: d_sky['bBk']['k123_eff'] = k123_eff

        normalized_meta = []
        for i, item in enumerate(meta):
            if 'code' in item:
                name = str(item['code'])
                normalized_meta.append({'code': name})
            else:
                l = int(item['l'])
                mu = int(item.get('mu_i', 1))
                name = item.get('name') or (f'l{l}' if l == 0 and mu == 1 else f'l{l}mu_{mu}')
                normalized_meta.append({'name': name, 'l': l, 'mu_i': mu})
            d_sky['bBk'][name] = bk_a[i]
        d_sky['bBk']['bk_multipole'] = normalized_meta
        if binning is not None: d_sky['bBk']['binning'] = dict(binning)

        if survey_mask is not None:
            if any(v is not None for v in (survey_mask_arr_k, survey_mask_arr_p, survey_mask_mat_kp)):
                raise ValueError('Provide survey_mask or legacy window arguments, not both.')
            required = {'arr_k', 'arr_p', 'mat_kp'}
            if not isinstance(survey_mask, dict) or not required <= survey_mask.keys():
                raise ValueError('survey_mask must contain arr_k, arr_p and mat_kp.')
            d_sky['bBk']['survey_mask'] = dict(survey_mask)
        elif (survey_mask_arr_k is not None) or (survey_mask_arr_p is not None) or (survey_mask_mat_kp is not None):
            d_sky['bBk']['survey_mask'] = {
                'arr_k': survey_mask_arr_k,
                'arr_p': survey_mask_arr_p,
                'mat_kp': survey_mask_mat_kp,
            }
        
        return

    
    def write_bao_rec(self, d_sky, bao_rec_rd_fid, bao_rec_H_fid, bao_rec_D_fid, alpha_par, alpha_per, cov_alpha, cov_cross_pk=None, cov_cross_cf=None, cov_cross_bk=None, alpha_iso=None, bao_rec_fid=None):
        """Store bao_rec/{fid, alpha, cov}: post-reconstruction alphas (par, per), or iso with alpha_iso, their covariance and the cross-covariances with
        bPk, bCf, bBk; fid holds rd, H, D (or bao_rec_fid as given)."""
        fid = dict(bao_rec_fid) if bao_rec_fid is not None else {
            'rd': bao_rec_rd_fid, 'H': bao_rec_H_fid, 'D': bao_rec_D_fid}
        if alpha_iso is not None:
            fid['iso'] = True
            alpha = {'iso': alpha_iso}
        else:
            alpha = {'par': alpha_par, 'per': alpha_per}
        d_sky['bao_rec'] = {'fid': fid, 'alpha': alpha,
                    'cov': {'alpha': cov_alpha, 'cross-bPk': cov_cross_pk, 'cross-bCf': cov_cross_cf, 'cross-bBk': cov_cross_bk}}
        return 

    def set_header(self, out): 
        """Header of the ASCII outputs: chi2, cosmological and EFT parameters of out."""
        header = "fit | chi2 = %.2f | parameters: " % out['chi2']
        if 'cosmo' in out: 
            for key, value in out['cosmo'].items(): header += "%s: %.4e, " % (key, value)
        header += "\n"
        if 'eft_parameters' in out:
            for key, value in out['eft_parameters'].items(): header += "%s: %.4f, " % (key, value)
            header += "\n"
        return header

    def _is_mu_edges(self, obj): 
        return isinstance(obj, (list, tuple, ndarray)) 
    
    def get_wedge_rotation_matrix(self, wedge_type='PA-w1-w2', nmult_in=3):
        """Matrix (nout, nmult_in) from the multipoles (P0, P2[, P4]) to the observables of wedge_type: 'PA-w1-w2', 'Q0-w1-w2', 'PA-P0-P2', 'PA-P2',
        'P0-P2-P4-Q0', or mu edges (wedges averaged over each mu bin)."""
        if wedge_type == 'PA-w1-w2': mat = array([[1., -3./7., 11./56.], [1., -3/8., 15/128.], [1., 3/8., -15./128.]])
        elif wedge_type == 'Q0-w1-w2': mat = array([[1., -1./2., 3./8.], [1., -3/8., 15/128.], [1., 3/8., -15./128.]])
        elif wedge_type == 'PA-P0-P2':  # from (P0,P2) -> (PA_02, P0, P2)
            if nmult_in == 2: mat = array([[1., -3./7.],  [1.,  0.],  [0.,  1.]])
            if nmult_in == 3: mat = array([[1., -3./7., 11./56.],  [1.,  0.,  0.],  [0.,  1., 0.]])
        elif wedge_type == 'PA-P2':  # from (P0,P2) -> (PA_02, P0, P2)
            if nmult_in == 2: mat = array([[1., -3./7.],  [0.,  1.]])
            if nmult_in == 3: mat = array([[1., -3./7., 11./56.],  [0.,  1., 0.]])
        elif wedge_type == 'P0-P2-P4-Q0':  # from (P0,P2,P4) -> (P0, P2, P4, Q0 = P(mu = 0) = P0 - P2/2 + 3/8 P4), the real-space proxy of 2110.00006 (used with Q0 beyond the P_l kmax, 2507.22110)
            if nmult_in != 3: raise ValueError("wedge_type 'P0-P2-P4-Q0' needs multipole = 3")
            mat = array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., -1./2., 3./8.]])
        elif self._is_mu_edges(wedge_type): mat = asarray(wedge_rotation_matrix(mu_edges=wedge_type, ells=[2*i for i in range(nmult_in)]))
        else: raise ValueError(f"Unknown wedge_type='{wedge_type}'")
        return mat

    def get_wedge_unrotation_matrix(self, wedge_type, nmult_in):
        """
        Returns a matrix U that maps from wedge/output space back to the input multipoles,
        x_in = U @ x_out, of shape (nmult_in, nout).
        """
        W = self.get_wedge_rotation_matrix(wedge_type, nmult_in=nmult_in)  # (nout, nmult_in)
        nout, nin = W.shape
        if nin != nmult_in: raise ValueError(f"Unrotation: expected {nmult_in} input cols, got {W.shape} for wedge_type={wedge_type}.")
        if nout == nin: return inv(W) # Square / invertible case
        if wedge_type == 'P0-P2-P4-Q0': return eye(nin, nout)  # the multipoles are the first outputs
        if wedge_type == 'PA-P0-P2' and nin == 2 and nout == 3: # Rectangular special case: (P0,P2) -> (PA,P0,P2)
            return array([
                [0., 1., 0.],  # P0 <- output row 1
                [0., 0., 1.],  # P2 <- output row 2
            ])
        raise ValueError(f"Cannot uniquely unrotate wedge_type={wedge_type} with matrix shape {W.shape}.")
    
    
    def _plot_pk_fit(self, c, fdata, out_sky, sky):
        from pybird._io_plot import plot_pk_fit
        return plot_pk_fit(self, c, fdata, out_sky, sky)

    def _plot_bk_fit(self, c, fdata, out_sky, sky):
        from pybird._io_plot import plot_bk_fit
        return plot_bk_fit(self, c, fdata, out_sky, sky)



# Module-level convenience helpers
def read(c, verbose=True):
    """Deprecated module-level wrapper around load_hdf5 or ReadWrite.read."""
    warnings.warn("pybird.io_pb.read is deprecated; use load_hdf5 or ReadWrite.read.",
                  DeprecationWarning, stacklevel=2)
    if isinstance(c, (str, os.PathLike)) and os.path.exists(c):
        return load_hdf5(c)
    return ReadWrite().read(c, verbose=verbose)


def write(c, fd_sky, out=None):
    """Deprecated module-level wrapper around save_hdf5 or ReadWrite.write."""
    warnings.warn("pybird.io_pb.write is deprecated; use save_hdf5 or ReadWrite.write.",
                  DeprecationWarning, stacklevel=2)
    if isinstance(c, dict) and isinstance(fd_sky, dict) and isinstance(out, (str, os.PathLike)):
        save_hdf5(out, c)
        return out
    return ReadWrite().write(c, fd_sky, out=out)


def generate_mock_data(config=None):
    """Deprecated placeholder retained for one release cycle."""
    warnings.warn("generate_mock_data is deprecated and will be removed.",
                  DeprecationWarning, stacklevel=2)
    return {}
