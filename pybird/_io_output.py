import os
import re
from copy import deepcopy

import h5py
import matplotlib.pyplot as plt

from pybird.module import *
from pybird._io_hdf5 import save_dict_to_hdf5
from pybird._io_schema import normalize_data_schema, outputs_set as _outputs_set
from pybird._io_format import _bk_meta_name, _stored_bk_names

def write_output(self, c, fd_sky, out=None):
    """ReadWrite.write: per sky, following c['write'], a fake HDF5 data file from the best fit (fake, needs out), ASCII tables of data, errors
    and theory (save), and plots (plot, show), named after out_name in out_path; out=None writes the data alone."""

    outputs = _outputs_set(c)  # e.g. {'bPk'} or {'bPk','bBk'} or {'bBk'}

    fit = True
    if out is None:
        out, fit = fd_sky, False

    # -----------------------------------------------------------
    # (A) write fake HDF5 from best-fit
    # -----------------------------------------------------------
    if c['write']['fake'] and fit:
        fake_d = {}
        _c = deepcopy(c)
        # read original file so we can copy geometry, triangles, covs, etc.
        raw_data, _, _ = self.read(_c, verbose=False)
        d = normalize_data_schema(raw_data)

        for sky, o in zip(c['sky'].keys(), out):
            fake_d[sky] = {}

            # common header
            self.write_common(
                fake_d[sky],
                d[sky]['z']['min'], d[sky]['z']['max'], d[sky]['z']['eff'],
                d[sky]['fid']['Omega_m'], d[sky]['fid']['H'], d[sky]['fid']['D']
            )

            # -------- P(k), if requested --------
            if 'bPk' in outputs:
                if c['with_survey_mask']:
                    survey_mask_arr_p = d[sky]['bPk']['survey_mask']['arr_p']
                    survey_mask_mat_kp = d[sky]['bPk']['survey_mask']['mat_kp']
                else:
                    survey_mask_arr_p, survey_mask_mat_kp = None, None

                binsize, binning = (d[sky]['bPk'].get('binsize'), d[sky]['bPk'].get('binning')) if c['with_binning'] else (None, None)

                # rotate wedges back to multipoles before saving
                if c['with_wedge']:
                    wedge_inv = self.get_wedge_unrotation_matrix(c['wedge_type'], nmult_in=int(c['multipole']))
                    y_arr_unmasked = einsum('al,lk->ak', wedge_inv, o['y_arr_unmasked'])
                else:
                    y_arr_unmasked = 1. * o['y_arr_unmasked']

                # formatting covariance
                cov_pk_orig = d[sky]['cov']['cov_pk']
                n_use = int(c['multipole'])           # how many multipoles do we WANT to write?
                N = len(o['x_unmasked'])              # number of k bins we are writing
                n_store = cov_pk_orig.shape[0] // N   # stored multipoles in original file
                nsims = d[sky]['cov'].get('nsims', 0)

                if n_store > n_use: # slice the big covariance down to the first n_use multipoles
                    cov4 = cov_pk_orig.reshape(n_store, N, n_store, N)
                    cov4 = cov4[:n_use, :, :n_use, :]
                    cov_pk_to_write = cov4.reshape(n_use * N, n_use * N)
                else:
                    cov_pk_to_write = cov_pk_orig

                self.write_pk(
                    fake_d[sky],
                    c['multipole'],
                    o['x_unmasked'],
                    y_arr_unmasked,
                    cov_pk_to_write,
                    nsims,
                    survey_mask_arr_p=survey_mask_arr_p,
                    survey_mask_mat_kp=survey_mask_mat_kp,
                    binsize=binsize, binning=binning,
                )

            # -------- xi(s), if requested --------
            if 'bCf' in outputs:
                cf_src = d[sky]['bCf']
                binsize = cf_src.get('binsize') if c['with_binning'] else None
                self.write_cf(
                    fake_d[sky],
                    c['multipole'],
                    o['x_unmasked'],
                    o['y_arr_unmasked'],
                    d[sky]['cov']['cov_cf'],
                    d[sky]['cov'].get('nsims', 0),
                    binsize=binsize,
                )

            # -------- B(k), if requested --------
            if 'bBk' in outputs:
                bk_src = d[sky]['bBk']
                nsims = d[sky]['cov'].get('nsims', 0)
                sm_src = bk_src.get('survey_mask', {})

                # prefer best-fit Bk if fitter supplied it, else reconstruct from original data
                if 'bk_unmasked' in o:
                    bk_to_save = o['bk_unmasked']
                    if not np.isfinite(bk_to_save).all():
                        raise ValueError('Full-grid fake Bk data need predictions in every bin; '
                                         'initialize with write.fake=True or with_bk_output_trim=False.')
                    if c.get('with_bk_tripoSH'):
                        meta = [{'code': '%d%d%d' % (m['l1'], m['l2'], m['L']) if isinstance(m, dict) else str(m)} for m in c.get('bk_tripoSH_multipole', [])]
                    else:
                        meta = c.get('bk_multipole')
                else:
                    # prefer explicit new-format multipoles if present
                    if 'multipoles' in bk_src and 'multipole_meta' in bk_src:
                        mm = bk_src['multipole_meta']
                        labels = [m.get('name') for m in mm]
                        bk_to_save = array([bk_src['multipoles'][name] for name in labels])
                        meta = [{'l': int(m.get('l')), 'mu_i': int(m.get('mu_i', 1)), 'name': m.get('name')} for m in mm]
                    else:
                        # detect stored keys like l0, l2mu_1, l2mu_2, ... and preserve ordering
                        entries = []
                        for key in bk_src.keys():
                            m = re.match(r"^l(\d+)(?:mu_?([0-9]+))?$", key)
                            if m:
                                lval = int(m.group(1))
                                muval = int(m.group(2)) if m.group(2) is not None else None
                                entries.append((lval, muval, key))
                        if entries:
                            entries.sort(key=lambda t: (t[0], -1 if t[1] is None else t[1]))
                            labels = [k for (_, _, k) in entries]
                            meta = [{'l': int(l), 'mu_i': int(mu) if (mu is not None) else 1} for (l, mu, _) in entries]
                            bk_to_save = array([bk_src[lbl] for lbl in labels])
                        else:
                            # fallback to monopole
                            bk_to_save = bk_src.get('l0')
                            meta = None

                ### keep only the covariance blocks of the written multipoles, located in the stored order
                cov_bk, cov_pkbk = d[sky]['cov']['cov_bk'], d[sky]['cov'].get('cov_pkbk')
                if meta is not None:
                    stored = _stored_bk_names(bk_src, [k for k in bk_src if re.match(r'^(\d{3}|l\d+(mu_\d+)?)$', str(k))])
                    missing = [_bk_meta_name(m) for m in meta if _bk_meta_name(m) not in stored]
                    if missing: raise ValueError(f'[{sky}] fake Bk multipoles {missing} not found among the stored ones {stored}.')
                    M0 = array(bk_to_save).shape[-1]
                    cols = concatenate([arange(M0) + stored.index(_bk_meta_name(m)) * M0 for m in meta])
                    cov_bk = array(cov_bk)[ix_(cols, cols)]
                    if cov_pkbk is not None: cov_pkbk = array(cov_pkbk)[:, cols]
                window = dict(survey_mask=sm_src) if 'input_multipoles' in sm_src else dict(survey_mask_arr_k=sm_src.get('arr_k'), survey_mask_arr_p=sm_src.get('arr_p'), survey_mask_mat_kp=sm_src.get('mat_kp')) # labelled SH window kept whole
                self.write_bk(
                    fake_d[sky],
                    bk_to_save,
                    bk_src.get('k123'),
                    cov_bk,
                    nsims=nsims,
                    cov_pkbk=cov_pkbk, # include cross-cov if original data had it
                    bk_multipole=meta,
                    k123_eff=bk_src.get('k123_eff'), k12=bk_src.get('k12'), k12_eff=bk_src.get('k12_eff'), # tripoSH pairs
                    **window,
                )

            # -------- BAO rec, if asked --------
            if c.get('with_bao_rec', False):
                br_src = d[sky]['bao_rec']
                if 'bPk' in outputs:
                    cov_cross_pk = br_src['cov'].get('cross-bPk')
                else:
                    cov_cross_pk = None
                cov_cross_cf = br_src['cov'].get('cross-bCf') if 'bCf' in outputs else None
                if bool(br_src['fid'].get('iso', False)):
                    self.write_bao_rec(
                        fake_d[sky], br_src['fid'].get('rd'), br_src['fid'].get('H'), br_src['fid'].get('D'),
                        None, None, br_src['cov']['alpha'], cov_cross_pk=cov_cross_pk,
                        cov_cross_cf=cov_cross_cf, alpha_iso=o['alpha'][0], bao_rec_fid=br_src['fid'])
                else:
                    self.write_bao_rec(
                        fake_d[sky], br_src['fid']['rd'], br_src['fid']['H'], br_src['fid']['D'],
                        o['alpha'][0], o['alpha'][1], br_src['cov']['alpha'],
                        cov_cross_pk=cov_cross_pk, cov_cross_cf=cov_cross_cf)

        # finally save the fake file
        os.makedirs(c['write']['out_path'], exist_ok=True)
        fake_path = os.path.join(c['write']['out_path'], 'fake_%s.h5' % c['write']['out_name'])
        with h5py.File(fake_path, 'w') as hf: save_dict_to_hdf5(hf, fake_d)
        print('fake data from best fit saved to %s.' % c['write']['out_path'])

    # -----------------------------------------------------------
    # (B) ASCII / plots
    # -----------------------------------------------------------
    for fdata, o, sky in zip(fd_sky, out, c['sky']):
        if c['write']['save']:
            header = self.set_header(o)

            # ---- P(k) ASCII ----
            if 'bPk' in outputs:
                if c.get('with_wedge', False):
                    if c['wedge_type'] == 'PA-P0-P2': out_labels = ['PA', 'P0', 'P2']
                    elif c['wedge_type'] == 'PA-P2': out_labels = ['PA', 'P2']
                    elif c['wedge_type'] == 'PA-w1-w2': out_labels = ['PA', 'w1', 'w2']
                    elif c['wedge_type'] == 'Q0-w1-w2': out_labels = ['Q0', 'w1', 'w2']
                    elif c['wedge_type'] == 'P0-P2-P4-Q0': out_labels = ['P0', 'P2', 'P4', 'Q0']
                    else: out_labels = [f"w{i}" for i in range(len(fdata['y_arr']))] # fallback generic labels for wedges
                else:
                    out_labels = [f"l{2*i}" for i in range(int(c['multipole']))]

                for i, lab in enumerate(out_labels):
                    header_ell = deepcopy(header)
                    to_save = vstack([fdata['x_arr'][i], fdata['y_arr'][i], fdata['y_err'][i]])
                    header_ell += f"k [h/Mpc], P_data_{lab} [Mpc/h]^3, sigma_data_{lab} [Mpc/h]^3"
                    fmt = "%.4f %.6e %.6e"
                    if fit:
                        to_save = vstack([to_save, o['y_arr'][i]])
                        header_ell += f", P_theo_{lab} [Mpc/h]^3"
                        fmt += " %.6e"
                    os.makedirs(c['write']['out_path'], exist_ok=True)
                    savetxt(
                        os.path.join(c['write']['out_path'], f'fit_{c["write"]["out_name"]}_{sky}_{lab}.dat'),
                        to_save.T,
                        header=header_ell,
                        fmt=fmt,
                    )

            # ---- xi(s) ASCII ----
            if 'bCf' in outputs:
                for i, ell in enumerate(range(0, 2 * int(c['multipole']), 2)):
                    header_ell = deepcopy(header)
                    to_save = vstack([fdata['x_arr'][i], fdata['y_arr'][i], fdata['y_err'][i]])
                    header_ell += f"s [Mpc/h], C_data_l{ell}, sigma_data_l{ell}"
                    fmt = "%.4f %.6e %.6e"
                    if fit:
                        to_save = vstack([to_save, o['y_arr'][i]])
                        header_ell += f", C_theo_l{ell}"
                        fmt += " %.6e"
                    os.makedirs(c['write']['out_path'], exist_ok=True)
                    savetxt(
                        os.path.join(c['write']['out_path'], f'fit_{c["write"]["out_name"]}_{sky}_l{ell}.dat'),
                        to_save.T,
                        header=header_ell,
                        fmt=fmt,
                    )

            # ---- B(k) ASCII ----
            if 'bBk' in outputs:
                # prefer effective k positions if present, else central k123 or k12
                tri_k = fdata.get('k123')
                if tri_k is None and ('k12' in fdata):
                    k12arr = array(fdata['k12'])
                    if k12arr.shape[0] == 2:
                        tri_k = vstack([k12arr[0], k12arr[1], zeros_like(k12arr[0])])
                    else:
                        tri_k = vstack([k12arr[:,0], k12arr[:,1], zeros_like(k12arr[:,0])])
                if tri_k is None:
                    raise ValueError(f"[{sky}] No k123 or k12 available for Bk ASCII output")
                tri_k = array(tri_k)
                k1, k2, k3 = tri_k[0], tri_k[1], tri_k[2]

                header_bk = deepcopy(header)
                header_bk += "k1 [h/Mpc], k2 [h/Mpc], k3 [h/Mpc]"
                cols = [k1, k2, k3]
                fmt = "%.6e %.6e %.6e"
                
                # use multipole metadata from fdata (set by _build_bk_block) if present, else fall back to c['bk_multipole']
                bk_multipole_meta = fdata.get('bk_multipole', c.get('bk_multipole', []))
                
                for lm, bk_lm, sigma_lm in zip(bk_multipole_meta, fdata['bk_arr'], fdata['bkerr_arr']):
                    # handle both tripoSH format (code key) and Legendre format (l, mu_i keys)
                    if 'code' in lm:
                        # tripoSH format: code is a 3-digit string
                        header_bk += ", B_data_%s, sigma_data_%s" % (lm['code'], lm['code'])
                    else:
                        # Legendre format: l and mu_i keys
                        header_bk += ", B_data_{l%s,mu_%s}, sigma_data_{l%s,mu_%s}" % (lm['l'], lm['mu_i'], lm['l'], lm['mu_i'])
                    cols += [bk_lm, sigma_lm]
                    fmt += " %.6e %.6e"
                for lm, bk_lm in zip(bk_multipole_meta, o['bk_arr_unmasked']):
                    if 'code' in lm:
                        header_bk += ", B_theo_%s" % lm['code']
                    else:
                        header_bk += ", B_theo_{l%s,mu_%s}" % (lm['l'], lm['mu_i'])
                    cols += [bk_lm]
                    fmt += " %.6e"
                os.makedirs(c['write']['out_path'], exist_ok=True)
                savetxt(
                    os.path.join(c['write']['out_path'], 'fit_%s_%s_bk.dat') % (c['write']['out_name'], sky),
                    vstack(cols).T,
                    header=header_bk,
                    fmt=fmt,
                )

            print('data files with best fit saved to %s.' % c['write']['out_path'])

        # ---- PLOTS ----
        if c['write']['plot']:
            # Pk plot
            if 'bPk' in _outputs_set(c):  
                fig = self._plot_pk_fit(c, fdata, o, sky)
                if c['write']['save']:
                    fig.savefig(
                        os.path.join(
                            c['write']['out_path'],
                            'plot_%s_%s.pdf' % (c['write']['out_name'], sky)
                        ),
                        bbox_inches='tight'
                    )
                    print('data plot with best fit saved to %s.' % c['write']['out_path'])
                if c['write']['show']:
                    plt.show()
                else:
                    plt.close(fig)
            # Cf plot
            if 'bCf' in outputs:
                fig, ax = plt.subplots()
                labels = [r'$\ell=%s$' % (2 * i) for i in range(int(c['multipole']))]
                for i, label in enumerate(labels):
                    x_arr = fdata['x_arr'][i]
                    ax.errorbar(
                        x_arr,
                        x_arr**2 * fdata['y_arr'][i],
                        yerr=x_arr**2 * fdata['y_err'][i],
                        fmt='.',
                        label=label,
                    )
                    if fit:
                        ax.plot(x_arr, x_arr**2 * o['y_arr'][i], 'k')
                ax.set_title(sky)
                ax.legend()
                ax.set_xlabel(r'$s \ [{\rm Mpc}/h]$')
                ax.set_ylabel(r'$s^2 \xi_\ell(s) \ [{\rm Mpc}/h]^2$')
                if c['write']['save']:
                    fig.savefig(
                        os.path.join(c['write']['out_path'], f'plot_{c["write"]["out_name"]}_{sky}.pdf'),
                        bbox_inches='tight',
                    )
                    print('data plot with best fit saved to %s.' % c['write']['out_path'])
                if c['write']['show']:
                    plt.show()
                else:
                    plt.close(fig)
            # Bk plot
            if 'bBk' in outputs:
                fig = self._plot_bk_fit(c, fdata, o, sky)
                if c['write']['save']:
                    fig.savefig(
                        os.path.join(c['write']['out_path'],
                                    f'plot_{c["write"]["out_name"]}_{sky}_bk.pdf'),
                        bbox_inches='tight'
                    )
                    print('Bk plot with best fit saved to %s.' % c['write']['out_path'])
            if c['write']['show']:
                plt.show()
            else:
                plt.close(fig)

    return

