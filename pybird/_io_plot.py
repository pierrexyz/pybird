import builtins

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

from pybird.module import *


def plot_pk_fit(self, c, fdata, out_sky, sky):
    """Figure of k P(k), data and theory, for any number of observables (multipoles, wedges, PA combinations), with one residual panel per observable."""
    k_list   = fdata['x_arr']     # list of arrays, one per observable
    pdata    = fdata['y_arr']     # list of arrays, one per observable
    perr     = fdata['y_err']     # list of arrays, one per observable
    pfit     = out_sky['y_arr']   # list of arrays, one per observable

    nm = len(k_list)
    if nm == 0:
        return

    # ---- determine labels for each observable ----
    labels = None
    if c.get('with_wedge', False):
        wt = c.get('wedge_type', None)
        if wt == 'PA-P0-P2': labels = ['PA', 'P_0', 'P_2']  # ordering must match wedge matrix output
        elif wt == 'PA-P2': labels = ['PA', 'P_2']
        elif wt == 'PA-w1-w2': labels = ['PA', 'w_1', 'w_2']
        elif wt == 'Q0-w1-w2': labels = ['Q_0', 'w_1', 'w_2']
        elif wt == 'P0-P2-P4-Q0': labels = ['P_0', 'P_2', 'P_4', 'Q_0']
        else: labels = [f'w_{i}' for i in range(nm)]
    else: labels = [f'P_{2*i}' for i in range(nm)]

    if len(labels) != nm: labels = [f'obs_{i}' for i in range(nm)]  # robust fallback if config/labels mismatch

    # build figure: 1 big + nm small
    height_ratios = [4.] + [1.5] * nm
    fig, axes = plt.subplots(
        nm + 1, 1, figsize=(7, 4. + 1.5 * nm), sharex=True,
        gridspec_kw={'height_ratios': height_ratios},
    )
    plt.subplots_adjust(hspace=0.)

    # make a color cycle
    color_cycle = ['b', 'm', 'darkgreen', 'darkorange', 'purple', 'gray']

    # ---- top panel: all observables overlaid ----
    ax0 = axes[0]
    for i in range(nm):
        k  = np.asarray(k_list[i])
        pd = np.asarray(pdata[i])
        pe = np.asarray(perr[i])
        pf = np.asarray(pfit[i])
        col = color_cycle[i % len(color_cycle)]

        ax0.errorbar(
            k, k * pd, yerr=k * pe,
            elinewidth=2., markersize=2, fmt='-',
            ecolor=col, color=col,
            label=(r'$%s$' % labels[i]),
            zorder=5,
        )
        ax0.plot(k, k * pf, 'k-', markersize=2, zorder=10)

    ax0.set_ylabel(r'$k P \ [h^{-2} \, {\rm Mpc}^2]$', fontsize=14)
    ax0.legend()
    ax0.set_title(sky)

    # ---- ratio panels: one per observable ----
    for i in range(nm):
        ax = axes[i + 1]
        k  = np.asarray(k_list[i])
        pd = np.asarray(pdata[i])
        pe = np.asarray(perr[i])
        pf = np.asarray(pfit[i])

        # avoid division by zero
        mask = pd != 0
        rel_band = np.zeros_like(pd, dtype=float)
        rel_band[mask] = pe[mask] / pd[mask]

        ratio = np.zeros_like(pd, dtype=float)
        ratio[mask] = pf[mask] / pd[mask] - 1.0

        ax.fill_between(k, -rel_band, rel_band, color='darkturquoise')
        # ax.plot(k, ratio, 'ko', markersize=2, zorder=100)
        ax.plot(k, ratio, 'k.') 

        ax.set_ylabel((r'$%s^{\rm fit}/%s^{\rm data}-1$' % (labels[i], labels[i])), fontsize=12)
        
        ####
        # col = color_cycle[i % len(color_cycle)]
        # ax.plot(k, (pf-pd)/pe, color=col)


        # # optional
        if labels[i] in ['PA']:
            if sky in ['ELG2', 'QSO']: ax.set_ylim(-0.8, 0.8)
            else: ax.set_ylim(-0.11, 0.11)
        # if (sky in ['ELG2', 'QSO'] and i == 0) or (i == 2): ax.set_ylim(-0.7, 0.7)
        # else: ax.set_ylim(-0.1, 0.1)
        # if labels[i] in ['P_0', 'PA', 'Q_0', 'w_1']: ax.set_ylim(-0.05, 0.05)
        # elif labels[i] in ['P_2', 'w_2']: ax.set_ylim(-0.53, 0.53)

    # x-label on the last panel
    axes[-1].set_xlabel(r'$k \ [h \, {\rm Mpc}^{-1}]$', fontsize=14)

    fig.align_ylabels(axes)
    return fig

def plot_bk_fit(self, c, fdata, out_sky, sky):
    """Figure of 1e-4 k1 k2 k3 B (tripoSH: k1 k2 B) per multipole, data and theory on the analysed bins, with residual panels; from fdata and out_sky only.

    fdata: 'k123' (3, Nt) or 'k12'; 'bk_data' (nmult, Nt) unmasked, or 'bk_data_flat' (with 'M0', default Nt); 'bk_mask' (one multipole) or
    'bk_mask_arr' (per multipole); optional 'bkerr_masked' (per multipole) or 'bkerr' (monopole), 'bk_multipole' (labels), 'bk_diag_pairs'.
    out_sky: 'bk_arr_unmasked' (Nt,) or (nmult, Nt), the model (the data when absent).
    """

    k123 = fdata.get('k123')
    is_tripo = False  # detect if using tripoSH (k12) format
    
    # Detect tripoSH: either k123 is missing and k12 present, OR check multipole metadata for tripoSH codes
    if k123 is None and ('k12' in fdata):
        k12arr = array(fdata['k12'])
        if k12arr.shape[0] == 2:
            k123 = vstack([k12arr[0], k12arr[1], zeros_like(k12arr[0])])
        else:
            k123 = vstack([k12arr[:,0], k12arr[:,1], zeros_like(k12arr[:,0])])
        is_tripo = True
    else:
        # Also detect tripoSH by checking multipole metadata for 'code' key (tripoSH format)
        bk_mult_meta = fdata.get('bk_multipole', [])
        if bk_mult_meta and isinstance(bk_mult_meta, list) and len(bk_mult_meta) > 0:
            if 'code' in bk_mult_meta[0]:
                is_tripo = True
    
    if k123 is None:
        raise ValueError(f"[{sky}] fdata must contain 'k123' or 'k12' for Bk plotting")
    k123 = array(k123)
    if k123.ndim != 2 or k123.shape[0] != 3:
        raise ValueError(f"[{sky}] 'k123' must have shape (3, Nt); got {k123.shape}.")
    k1, k2, k3 = k123[0], k123[1], k123[2]
    M = len(k1)
    tt = np.arange(M)

    # ---------- build data_arr (nmult, M) ----------
    data_arr = None

    if fdata.get('bk_data', None) is not None:
        data_arr = np.asarray(fdata['bk_data'])
        if data_arr.ndim == 1:
            data_arr = data_arr.reshape(1, -1)

    elif fdata.get('bk_data_flat', None) is not None:
        flat = np.asarray(fdata['bk_data_flat'])
        M0 = fdata.get('M0', None)
        # if not stored explicitly, infer M0 from triangles
        if M0 is None:
            M0 = M
        if flat.size % M0 != 0:
            raise ValueError(f"[{sky}] bk_data_flat size={flat.size} not divisible by M0={M0}.")
        nmult = flat.size // M0
        data_arr = flat.reshape(nmult, M0)

    if data_arr.shape[1] != M:
        # In case triangles are M but data is M0, prefer data length as M and rebuild tt/k arrays?
        # Safer: just error loudly.
        raise ValueError(f"[{sky}] Triangle count M={M} but bk data has M0={data_arr.shape[1]}.")

    nmult = data_arr.shape[0]

    # ---------- bmask handling: allow per-multipole masks ----------
    def _normalize_mask(mask):
        mask = np.asarray(mask)
        if mask.dtype == bool:
            if mask.size != M:
                raise ValueError(f"[{sky}] bk_mask is boolean but size {mask.size} != M={M}.")
            mask = np.where(mask)[0]
        else:
            mask = mask.astype(int)
        return mask

    bmask_arr_raw = fdata.get('bk_mask_arr', None)
    if bmask_arr_raw is None:
        bmask_idx = _normalize_mask(fdata['bk_mask'])
        bmask_arr = [bmask_idx.copy() for _ in range(nmult)]
    else:
        bmask_arr = [_normalize_mask(mask) for mask in bmask_arr_raw]
        if len(bmask_arr) == 1 and nmult > 1:
            bmask_arr = [bmask_arr[0].copy() for _ in range(nmult)]
        elif len(bmask_arr) != nmult:
            raise ValueError(f"[{sky}] bk_mask_arr length {len(bmask_arr)} does not match nmult={nmult}.")

    # ---------- errors ----------
    berr_masked_arr = fdata.get('bkerr_masked', None)  # expected list of per-multipole masked errors
    mono_err_masked = fdata.get('bkerr', None)         # expected (len(bmask_idx),)

    # ---------- model array (nmult, M) ----------
    model_arr = out_sky.get('bk_arr_unmasked', None)
    if model_arr is None:
        model_arr = data_arr.copy()
    model_arr = np.asarray(model_arr)
    if model_arr.ndim == 1:
        model_arr = model_arr.reshape(1, -1)

    # ---------- triangle/pair classes ----------
    if is_tripo:
        # For tripoSH: k1, k2 are pair coordinates (no k3)
        # iso: k1 != k2 (isosceles for pairs = k1-k2 asymmetry)
        # sca: all remaining (scalene for pairs)
        eq = np.array([], dtype=int)  # no equilateral for pairs
        iso = np.where(k1 != k2)[0]
        sca = np.where(k1 == k2)[0]  # diagonal pairs
    else:
        # For triangle-format: standard equilateral, isosceles, scalene classification
        eq = np.where((k1 == k2) & (k1 == k3))[0]
        iso = np.where(((k1 != k2) & (k2 == k3)) | ((k1 == k2) & (k2 != k3)))[0]
        sca = np.where((k1 != k2) & (k2 != k3) & (k1 != k3))[0]

    diag_tripo = is_tripo and bool(fdata.get('bk_diag_pairs', False) or allclose(k1, k2))

    # ---------- figure layout ----------
    if diag_tripo:
        height_ratios = [3.0, 1.5] * nmult
        nrows = 2 * nmult
    else:
        height_ratios = [1.2] + [3.0, 1.5] * nmult
        nrows = 1 + 2 * nmult
    gridspec_kw = {'height_ratios': height_ratios}
    if diag_tripo:
        gridspec_kw['hspace'] = 0.28
    fig, axes = plt.subplots(
        nrows, 1,
        figsize=(14, 1.2 + 3.0 * nmult + 2.0),
        #sharex=(not diag_tripo),
        sharex=False,
        gridspec_kw=gridspec_kw,
    )
    if nrows == 1:
        axes = [axes]

    top_offset = 0
    if not diag_tripo:
        # top: k1, k2 [, k3 if triangle-format]
        ax_k = axes[0]
        bmask_idx = bmask_arr[0]
        x_analyzed = np.arange(len(bmask_idx))
        ax_k.plot(x_analyzed, k1[bmask_idx], '.', color='hotpink', label='k1')
        ax_k.plot(x_analyzed, k2[bmask_idx], '.', color='chartreuse', label='k2')
        if not is_tripo:
            ax_k.plot(x_analyzed, k3[bmask_idx], '.', color='royalblue', label='k3')
        ax_k.set_xlim(-0.5, len(bmask_idx) - 0.5)
        if is_tripo:
            ax_k.set_ylabel(r'$k \, [h \, {\rm Mpc}^{-1}]$ (pair basis)', fontsize=12)
        else:
            ax_k.set_ylabel(r'$k \, [h \, {\rm Mpc}^{-1}]$', fontsize=12)
        ax_k.legend()
        top_offset = 1

    # scale factor and product: k1*k2*k3 for triangles, k1*k2 for pairs
    if is_tripo:
        scale = 1e-4
        kkprod = k1 * k2
    else:
        scale = 1e-4
        kkprod = k1 * k2 * k3

    # prefer multipole metadata from fdata (set by _build_bk_block), else fall back to c['bk_multipole']
    mpl_meta = fdata.get('bk_multipole', c.get('bk_multipole', None))

    for i in range(nmult):
        ax_top = axes[top_offset + 2 * i]
        ax_bot = axes[top_offset + 2 * i + 1]

        dat_full = data_arr[i]
        mod_full = model_arr[i] if i < model_arr.shape[0] else dat_full

        bmask_idx = bmask_arr[i]
        dat_mask = dat_full[bmask_idx]
        mod_mask = mod_full[bmask_idx]

        # errors per multipole if available
        if berr_masked_arr is not None:
            if isinstance(berr_masked_arr, (list, tuple)):
                err_mask = np.asarray(berr_masked_arr[i])
            else:
                err_mask = np.asarray(berr_masked_arr)[i]
        elif mono_err_masked is not None:
            err_mask = np.asarray(mono_err_masked)
        else:
            err_mask = np.zeros_like(dat_mask, dtype=float)

        if err_mask.shape[0] != dat_mask.shape[0]:
            raise ValueError(
                f"[{sky}] Error length mismatch: err_mask={err_mask.shape[0]} vs dat_mask={dat_mask.shape[0]}."
            )

        # label
        if isinstance(mpl_meta, (list, tuple)) and i < len(mpl_meta):
            mm = mpl_meta[i]
            # handle tripoSH format (code key) or Legendre format (l, mu_i keys)
            if 'code' in mm:
                mlabel = rf'B_{{{mm["code"]}}}'
            else:
                lval = int(mm.get('l', 0))
                muval = mm.get('mu_i', None)
                if lval == 0:
                    mlabel = r'B_{0}'
                else:
                    mu_str = f'\\mu_{int(muval)}' if muval is not None else '\\mu'
                    mlabel = rf'B_{{{lval},{mu_str}}}'
        else:
            mlabel = rf'B_{{{i}}}'

        if diag_tripo:
            x_plot = k1[bmask_idx]
            ax_top.errorbar(x_plot, scale * kkprod[bmask_idx] * dat_mask, yerr=scale * kkprod[bmask_idx] * err_mask, elinewidth=1.5, markersize=4, fmt='o', label='data')
            ax_top.plot(x_plot, scale * kkprod[bmask_idx] * mod_mask, 'k-', markersize=2, zorder=100, label='model')
            if x_plot.size:
                dx = 0.02 * (x_plot.max() - x_plot.min()) if x_plot.max() > x_plot.min() else 0.01
                ax_top.set_xlim(float(x_plot.min() - dx), float(x_plot.max() + dx))
        else:
            x_plot = np.arange(len(bmask_idx))
            eq_masked = np.intersect1d(eq, bmask_idx)
            iso_masked = np.intersect1d(iso, bmask_idx)
            sca_masked = np.intersect1d(sca, bmask_idx)

            # --- top: data points (colored by iso/sca for tripoSH, eq/iso/sca for triangles) ---
            if not is_tripo and eq_masked.size:
                eq_pos = np.searchsorted(bmask_idx, eq_masked)
                ax_top.errorbar(eq_pos, scale * kkprod[eq_masked] * dat_full[eq_masked], yerr=scale * kkprod[eq_masked] * err_mask[eq_pos], elinewidth=1.5, markersize=4, fmt='o', label='equilateral')
            if iso_masked.size:
                iso_pos = np.searchsorted(bmask_idx, iso_masked)
                iso_label = 'isosceles' if not is_tripo else 'k1 ≠ k2'
                ax_top.errorbar(iso_pos, scale * kkprod[iso_masked] * dat_full[iso_masked], yerr=scale * kkprod[iso_masked] * err_mask[iso_pos], elinewidth=1.5, markersize=4, fmt='o', label=iso_label)
            if sca_masked.size:
                sca_pos = np.searchsorted(bmask_idx, sca_masked)
                sca_label = 'scalene' if not is_tripo else 'k1 = k2 (diag)'
                ax_top.errorbar(sca_pos, scale * kkprod[sca_masked] * dat_full[sca_masked], yerr=scale * kkprod[sca_masked] * err_mask[sca_pos], elinewidth=1.5, markersize=4, fmt='o', label=sca_label)

            # --- model line only on masked bins ---
            ax_top.plot(x_plot, scale * kkprod[bmask_idx] * mod_mask, 'k-', markersize=2, zorder=100, label='model')
            ax_top.set_xlim(-0.5, len(bmask_idx) - 0.5)

        if is_tripo:
            ax_top.set_ylabel(rf'$10^{{-4}} \, k_1 k_2 \, {mlabel}$', fontsize=12)
        else:
            ax_top.set_ylabel(rf'$10^{{-4}} \, k_1 k_2 k_3 \, {mlabel}$', fontsize=12)
        ax_top.legend()

        # --- bottom: residuals and relative error band ---
        ratio = np.zeros_like(dat_mask, dtype=float)
        band = np.zeros_like(dat_mask, dtype=float)

        good = (dat_mask != 0) & np.isfinite(dat_mask) & np.isfinite(mod_mask)
        ratio[good] = mod_mask[good] / dat_mask[good] - 1.0

        good_band = good & np.isfinite(err_mask)
        band[good_band] = err_mask[good_band] / dat_mask[good_band]

        ax_bot.fill_between(x_plot, -band, band, color='darkturquoise', alpha=0.4)
        ax_bot.plot(x_plot, ratio, 'ko', markersize=3)
        if diag_tripo:
            ax_bot.set_xlim(ax_top.get_xlim())

        # ymin = builtins.max(-1.0, builtins.min(float(np.nanmin(ratio)) - 0.1, -0.17))
        # ymax = builtins.max(0.17, float(np.nanmax(ratio)) + 0.1)
        
        # if sky in ['ELG', 'QSO']: 
        #     if is_tripo: ymin, ymax = -0.2, 0.2
        #     else: ymin, ymax = -0.6, 0.6
        # elif sky in ['LRG', 'BGS']: ymin, ymax = -0.14, 0.14
        # ax_bot.set_ylim(ymin, ymax)

        ax_bot.set_ylabel(rf'${mlabel}^{{\rm fit}}/{mlabel}^{{\rm data}} - 1$', fontsize=10)
        if diag_tripo:
            ax_bot.set_xlabel(r'$k \ [h \, {\rm Mpc}^{-1}]$', fontsize=12, labelpad=8)
        elif 2 * i + 1 == len(axes) - 1:
            ax_bot.set_xlabel('Analyzed bin index', fontsize=12)

    fig.suptitle(sky, y=0.995, fontsize=14)
    fig.align_ylabels(list(axes))
    plt.subplots_adjust(hspace=0.0, top=0.975)
    return fig

