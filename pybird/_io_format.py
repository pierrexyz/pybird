import warnings

import numpy as np
from pybird._binning import data_binning

from pybird.module import *


def _outputs_set(c):
    return set(map(str.strip, c['output'].split(',')))

def _infer_n_pk_ell(ddpk, cfg=None): # infer multipole number by counting l0,l2,l4,...
    if cfg is None: n = ddpk.get('n_pk_ell', None)
    else: n = cfg.get('n_pk_ell', ddpk.get('n_pk_ell', None))
    if n is None:
        cnt = 0
        while f"l{2*cnt}" in ddpk: cnt += 1
        n = cnt if cnt > 0 else 3
    return int(n)

def _parse_multipole_name(name):
    """Legendre Bk key to (l, mu_i): 'l0' -> (0, 1), 'l2mu_1' -> (2, 1), 'l2mu_3' -> (2, 3); (None, None) for any other name."""
    import re
    name = str(name)
    # try: l\d+mu_\d+ (e.g., l2mu_1)
    m = re.match(r'^l(\d+)mu_(\d+)$', name)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    # try: l\d+ (e.g., l0, l2)
    m = re.match(r'^l(\d+)$', name)
    if m:
        return (int(m.group(1)), 1)
    return (None, None)


def _bk_meta_name(item):
    """Stored key of a bk_multipole metadata item: tripoSH code, or Legendre name (as in ReadWrite.write_bk)"""
    if 'code' in item: return str(item['code'])
    if item.get('name'): return str(item['name'])
    l, mu = int(item['l']), int(item.get('mu_i', 1))
    return f'l{l}' if l == 0 and mu == 1 else f'l{l}mu_{mu}'


def _redundant_bk_triangles(k123, entry, requested, q1_isosceles=False, rtol=1e-6):
    """Triangles (k1 <= k2 <= k3, bin centres) where the Legendre quadrupole entry = (l, mu_i) duplicates a requested one: Q1 = Q2 at k1 = k2, Q2 = Q3 at k2 = k3 (Q1 = Q3 at k1 = k2 = k3).
    Q1 + Q2 + Q3: Q1 removed at k1 = k2, Q2 at k2 = k3; a single quadrupole: none. q1_isosceles also removes Q1 at k1 = k2 without Q2, a covariance workaround (Q1 + Q3: not positive definite otherwise)"""
    k1, k2, k3 = k123; e12, e23 = abs(k2 - k1) <= rtol * k2, abs(k3 - k2) <= rtol * k3
    if entry == (2, 1): return e12 & ((2, 2) in requested or q1_isosceles or ((2, 3) in requested) & e23)
    if entry == (2, 2): return e23 & ((2, 3) in requested)
    return zeros(len(k1), dtype=bool)

def _stored_bk_names(dd, names):
    """Stored Bk multipole order, i.e. the covariance block order: that of the bk_multipole metadata written with the data if it matches the stored keys, else sorted keys (legacy files)"""
    meta = dd.get('bk_multipole')
    if isinstance(meta, (list, tuple)) and all(isinstance(m, dict) for m in meta):
        order = [_bk_meta_name(m) for m in meta]
        if sorted(order) == sorted(map(str, names)): return order
    return sorted(map(str, names))


def resolve_bk_multipole(c, data):
    """Default Bk multipoles set on the resolved config itself (so that the Correlator, the Likelihood and the fake writer see them): the monopole
    ('000' in tripoSH) when every sky stores it, else an error; a legacy integer n becomes the first n stored multipoles, which must agree across skies."""
    import re
    if 'bBk' not in _outputs_set(c): return c
    stored = {}
    for sky in c['sky']:
        dd = data[sky]['bBk']; tripo_keys = [k for k in dd.keys() if re.match(r'^\d{3}$', str(k))]
        if tripo_keys or ('k12' in dd and 'k123' not in dd):
            codes = list(dd['multipoles'].keys()) if isinstance(dd.get('multipoles'), dict) else _stored_bk_names(dd, tripo_keys)
            stored[sky] = ('bk_tripoSH_multipole', [{'l1': int(x[0]), 'l2': int(x[1]), 'L': int(x[2])} for x in map(str, codes)], {'l1': 0, 'l2': 0, 'L': 0})
        else:
            names = _stored_bk_names(dd, [k for k in dd.keys() if k not in ['k123', 'k123_eff', 'survey_mask'] and _parse_multipole_name(k)[0] is not None])
            stored[sky] = ('bk_multipole', [dict(zip(('l', 'mu_i'), _parse_multipole_name(n))) for n in names], {'l': 0, 'mu_i': 1})
    for key in {k for k, _, _ in stored.values()}:
        skies = {sky: v for sky, v in stored.items() if v[0] == key}
        req = c.get(key)
        if req is None:
            missing = [sky for sky, (_, m, mono) in skies.items() if mono not in m]
            if missing: raise ValueError(f"'{key}' not given and skies {missing} store no Bk monopole: set '{key}' to the multipoles to fit (the Correlator computes the monopole by default).")
            warnings.warn(f"'{key}' not provided; using the monopole stored in the data.")
            c[key] = [dict(next(iter(skies.values()))[2])]
        elif isinstance(req, (int, np.integer)) and not isinstance(req, bool):
            firsts = [m[:int(req)] for _, m, _ in skies.values()]
            if any(f != firsts[0] for f in firsts): raise ValueError(f"'{key}' = {req} (the first stored multipoles) differs between skies: give the list of multipoles.")
            c[key] = [dict(m) for m in firsts[0]]
    return c


def _normalize_pk_cuts(cuts, sky, nmult, verbose=True):
    """Per-sky Pk cuts {'min_pk': [...], 'max_pk': [...]} from the keys min_pk/max_pk or the legacy min/max (at least nmult values each)."""
    if ('min_pk' in cuts) and ('max_pk' in cuts):
        min_pk, max_pk = cuts['min_pk'], cuts['max_pk']
    elif ('min' in cuts) and ('max' in cuts):
        if verbose:
            print(f"[{sky}] Using legacy 'min'/'max' for Pk cuts; prefer 'min_pk'/'max_pk'.")
        min_pk, max_pk = cuts['min'], cuts['max']
    else:
        raise KeyError(f"[{sky}] Provide Pk cuts via 'min_pk'/'max_pk' or legacy 'min'/'max'.")

    if len(min_pk) < nmult or len(max_pk) < nmult:
        raise ValueError(f"[{sky}] Need ≥{nmult} Pk cut values; got min={len(min_pk)}, max={len(max_pk)}.")
    return {'min_pk': min_pk, 'max_pk': max_pk}

def _as_cut_list(values, fallback=None):
    if values is None:
        values = fallback
    if values is None:
        return []
    if isinstance(values, np.ndarray):
        if values.ndim == 0:
            return [values.item()]
        return values.tolist()
    if isinstance(values, (list, tuple)):
        return list(values)
    return [values]

def _resolve_bk_scalar_cut(values, fallback):
    vals = _as_cut_list(values, fallback=[fallback])
    return vals[0] if len(vals) else fallback

def _resolve_bk_pair_cut(values, fallback):
    vals = _as_cut_list(values, fallback=[fallback])
    if len(vals) == 0:
        return fallback, fallback
    if len(vals) == 1:
        return vals[0], vals[0]
    return vals[0], vals[1]

def _resolve_bk_multipole_cuts(values, nmult, fallback, sky=None, name='cut'):
    vals = _as_cut_list(values, fallback=[fallback])
    if len(vals) == 0:
        return [fallback] * nmult
    if len(vals) == 1:
        return [vals[0]] * nmult
    if len(vals) < nmult:
        loc = "" if sky is None else f"[{sky}] "
        raise ValueError(f"{loc}{name} must provide at least {nmult} values for per-multipole Bk cuts; got {len(vals)}.")
    return vals[:nmult]



def normalize_nsims(value):
    """Scalar nsims as an int (or float), None if absent."""
    if value is None:
        return None
    values = np.asarray(value)
    if values.size != 1:
        raise ValueError(f"nsims must be scalar; got shape {values.shape}")
    scalar = values.reshape(()).item()
    return int(scalar) if float(scalar).is_integer() else float(scalar)


def hartlap_factor(nsims, nbin):
    """Hartlap et al. (2007) factor (nsims - nbin - 2) / (nsims - 1) on the precision matrix; None when nsims is None or <= 0."""
    nsims = normalize_nsims(nsims)
    if nsims is None or nsims <= 0:
        return None
    if nsims <= nbin + 2:
        raise ValueError(
            f"Hartlap correction requires nsims > nbin + 2; got nsims={nsims}, nbin={nbin}."
        )
    return (nsims - nbin - 2.0) / (nsims - 1.0)


def percival_factor(nsims, nbin, n_parameters):
    """Percival et al. (2014) factor (1 + B (nbin - n_parameters)) / (1 + A + B (n_parameters + 1)), by which the precision is divided; None when nsims is None or <= 0."""
    nsims = normalize_nsims(nsims)
    if nsims is None or nsims <= 0:
        return None
    if nsims <= nbin + 4:
        raise ValueError(
            f"Percival correction requires nsims > nbin + 4; got nsims={nsims}, nbin={nbin}."
        )
    n_parameters = int(n_parameters)
    a = 2.0 / ((nsims - nbin - 1.0) * (nsims - nbin - 4.0))
    b = (nsims - nbin - 2.0) / (
        (nsims - nbin - 1.0) * (nsims - nbin - 4.0)
    )
    return (1.0 + b * (nbin - n_parameters)) / (
        1.0 + a + b * (n_parameters + 1.0)
    )


def invert_covariance(covariance, sky, regularization=None):
    """Inverse of the covariance; a singular one raises unless regularization (relative diagonal jitter, in units of the mean diagonal) is given."""
    try:
        return np.linalg.inv(covariance)
    except np.linalg.LinAlgError as error:
        if regularization is None:
            condition = np.linalg.cond(covariance)
            raise ValueError(
                f"[{sky}] covariance is singular (condition number {condition:.3e}). "
                "Set covariance_regularization to an explicit relative diagonal jitter if intended."
            ) from error

        relative_jitter = float(regularization)
        if relative_jitter <= 0:
            raise ValueError("covariance_regularization must be a positive number") from error
        diagonal_scale = float(np.diag(covariance).mean())
        if not np.isfinite(diagonal_scale) or diagonal_scale <= 0:
            raise ValueError(
                f"[{sky}] covariance_regularization requires a positive finite mean diagonal."
            ) from error
        warnings.warn(
            f"[{sky}] regularizing singular covariance with relative diagonal jitter "
            f"{relative_jitter:g}.",
            UserWarning,
            stacklevel=2,
        )
        return np.linalg.inv(
            covariance + relative_jitter * diagonal_scale * np.eye(covariance.shape[0])
        )


def format_cf(self, c, data, verbose=True):
    """Formatted correlation-function data per sky (bCf output): cuts per multipole (min, max), optional wedges and BAO-rec alphas, Hartlap-corrected precision."""
    fd_sky = []
    for sky, cuts in c['sky'].items():
        dsky = data[sky]
        dd = dsky['bCf']
        nmult = int(c['multipole'])
        x = array(dd['x'])
        xmask = [where((x >= cuts['min'][i]) & (x <= cuts['max'][i]))[0] for i in range(nmult)]
        cmask = concatenate([mask + i * len(x) for i, mask in enumerate(xmask)])

        y_arr = array([dd['l%s' % (2 * i)] for i in range(nmult)])
        cov = array(dsky['cov']['cov_cf'])
        if c.get('with_wedge'):
            mat = self.get_wedge_rotation_matrix(c['wedge_type'], nmult_in=nmult)
            y_arr = einsum('al,lk->ak', mat, y_arr)
            cov4 = cov.reshape((nmult, len(x), nmult, len(x)))
            cov = einsum('al,bm,lkmj->akbj', mat, mat, cov4).reshape(cov.shape)

        y_err = sqrt(diag(cov)).reshape(-1, len(x))
        fdata = {
            'z': dsky['z']['eff'],
            'mask_arr': xmask,
            'x_arr': [x[mask] for mask in xmask],
            'y_arr': [y_arr[i, mask] for i, mask in enumerate(xmask)],
            'y_err': [y_err[i, mask] for i, mask in enumerate(xmask)],
            'mask': cmask,
            'x': x,
            'y': y_arr.reshape(-1)[cmask],
        }

        if c.get('with_bao_rec'):
            bao = dsky['bao_rec']
            fdata['bao_rec_fid'] = bao['fid']
            alpha = array([bao['alpha']['par'], bao['alpha']['per']])
            fdata['y'] = concatenate((fdata['y'], alpha))
            cross = bao['cov']['cross-bCf']
            cov = block([[cov, cross], [cross.T, bao['cov']['alpha']]])
            cmask = concatenate((cmask, array([-2, -1])))

        cov_use = cov[ix_(cmask, cmask)]
        fdata['p'] = invert_covariance(cov_use, sky, c.get('covariance_regularization'))
        fdata['p_uncorrected'] = fdata['p'].copy()
        nsims = normalize_nsims(dsky['cov'].get('nsims', 0))
        hartlap = hartlap_factor(nsims, len(cmask))
        if hartlap is not None:
            fdata['p'] *= hartlap
            if verbose: print('%s: Hartlap factor correction on precision matrix estimated from %s mocks for %s bins' % (sky, nsims, len(cmask)))
        fdata['c'] = cov_use
        fdata['nsims'] = nsims
        if c.get('with_ap'): fdata['fid'] = dsky['fid']
        if c.get('with_binning'): fdata['binning'] = data_binning(dd)
        if c.get('with_wedge'): fdata['wedge_mat_wl'] = mat
        fd_sky.append(fdata)
    return fd_sky

def format_data(self, c, data, verbose=True):
    """
    Formatted data per sky for the joint P(k) + B(k) + optional BAO-rec alphas (bCf alone goes to format_cf).
    Data vector (before cuts): [Pk (multipole- or wedge-major) | Bk (multipole-major) | alphas (par, per, or iso)];
    missing cross-covariance blocks are zero-filled with a warning. The precision p carries the Hartlap factor (the Percival one
    is applied later by the Likelihood, with the parameter count); volume_factor rescales the covariance.
    """

    outputs = _outputs_set(c)
    if outputs == {'bCf'}:
        return self._format_cf(c, data, verbose=verbose)

    # ---------- small helpers ----------

    def _pk_labels(n_pk_ell): return [f"l{2*i}" for i in range(n_pk_ell)]

    def _ensure_len(name, seq, want, sky):
        if len(seq) < want:
            raise ValueError(f"[{sky}] '{name}' has length {len(seq)} but needs ≥ {want} (one per included multipole).")

    def _assert_square_mat(name, M, sky):
        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError(f"[{sky}] {name} must be square; got shape {M.shape}.")

    def _assert_shape(name, M, shape, sky):
        if M.shape != shape:
            raise ValueError(f"[{sky}] {name} shape mismatch: expected {shape}, got {M.shape}.")

    def _assert_finite(name, M, sky):
        if not isfinite(M).all():
            raise ValueError(f"[{sky}] {name} contains non-finite entries (NaN/inf).")

    def _warn_not_symmetric(name, M, sky, rtol=1e-6, atol=1e-10):
        if not allclose(M, M.T, rtol=rtol, atol=atol):
            warnings.warn(f"[{sky}] {name} not numerically symmetric; symmetrizing.")

    def _slice_cov_first_multipoles(cov_pk_store, n_pk_ell, nmult, N):
        if nmult == n_pk_ell: return cov_pk_store
        cov4 = cov_pk_store.reshape(n_pk_ell, N, n_pk_ell, N)
        cov4 = cov4[:nmult, :, :nmult, :]
        return cov4.reshape(nmult*N, nmult*N)

    def _summarize_sky(sky, *,
        outputs,
        n_pk_ell=None, nmult_in=None, nout=None, N=None,
        pk_bins_kept=None,
        M=None, bk_bins_kept=None,
        bk_multipoles=None,         # NEW: list[dict] or list[tuple]
        bk_multipoles_store=None,   # NEW (optional): available in file
        alpha_on=False, A=None,
        cross_pkbk_present=None,
        cross_pkal_present=None,
        cross_bkal_present=None,
        wedge_on=False, wedge_type=None,
        nsims=None, nbin=None, hartlap_factor=None, percival_factor=None, cov_vol_factor=1.):
        if not verbose: return

        def _fmt_bk_mps(mps):
            if not mps:
                return None
            out = []
            for m in mps:
                if isinstance(m, dict):
                    l = m.get('l', None)
                    mu = m.get('mu_i', None)
                else:
                    # tuple like (l, mu)
                    l, mu = m
                if mu is None:
                    out.append(f"l{l}")
                else:
                    out.append(f"l{l}mu_{mu}")
            return "[" + ", ".join(out) + "]"

        parts = [f"[{sky}]"]

        if 'bPk' in outputs:
            parts.append(f"Pk: ℓ_in={nmult_in}/{n_pk_ell}, out={nout}, N={N}, kept={pk_bins_kept}")

        if 'bBk' in outputs:
            mp_req = _fmt_bk_mps(bk_multipoles)
            mp_store = _fmt_bk_mps(bk_multipoles_store)
            extra = []
            if mp_req:   extra.append(f"multipoles={mp_req}")
            if mp_store: extra.append(f"avail={mp_store}")
            extra_str = (", " + "; ".join(extra)) if extra else ""
            parts.append(f"Bk: M={M}, kept={bk_bins_kept}{extra_str}")

        if alpha_on:
            parts.append(f"α: A={A}")

        opts = []
        if wedge_on:
            opts.append(f"wedge={wedge_type}")
        if alpha_on:
            opts.append("bao_rec=on")
        if opts:
            parts.append("(" + ", ".join(opts) + ")")

        print("  ".join(parts))

        cross = []
        if 'bPk' in outputs and 'bBk' in outputs:
            cross.append(f"Pk×Bk={'yes' if cross_pkbk_present else 'zero'}")
        if alpha_on and 'bPk' in outputs:
            cross.append(f"Pk×α={'yes' if cross_pkal_present else 'zero'}")
        if alpha_on and 'bBk' in outputs:
            cross.append(f"Bk×α={'yes' if cross_bkal_present else 'zero'}")
        if cross:
            print("   └─ crosses: " + ", ".join(cross))

        if nsims is not None and nbin is not None:
            hf = ("%.4f" % hartlap_factor) if hartlap_factor is not None else "skipped"
            pf = ("%.4f" % percival_factor) if percival_factor is not None else "skipped"
            print(f"   └─ nsims={nsims}, nbin={nbin}, Hartlap={hf}, Percival={pf}")
        
        if cov_vol_factor != 1.: 
            print ('covariance volume factor = %s' % cov_vol_factor)
        return 

    # ---------- block builders ----------
    def _build_pk_block(cfg, dsky, cut_pk, sky):
        dd = dsky['bPk']
        x = dd['x']; N = len(x)

        n_pk_ell = _infer_n_pk_ell(dd, cfg)
        nmult_in = int(cfg['multipole'])  # number of input multipoles read (e.g. 2 for l0,l2)
        if nmult_in > n_pk_ell:
            raise ValueError(f"[{sky}] c['multipole']={nmult_in} exceeds n_pk_ell={n_pk_ell} in Pk files.")

        # --- wedge matrix (may be rectangular) ---
        wedge_mat = None
        if cfg.get('with_wedge'):
            wedge_mat = self.get_wedge_rotation_matrix(cfg['wedge_type'], nmult_in=nmult_in)
            if wedge_mat.ndim != 2:
                raise ValueError(f"[{sky}] wedge matrix must be 2D; got ndim={wedge_mat.ndim}.")
            if wedge_mat.shape[1] != nmult_in:
                raise ValueError(f"[{sky}] wedge matrix must have {nmult_in} input columns; got {wedge_mat.shape}.")
            nout = wedge_mat.shape[0]   # number of output “observables” (e.g. 3 for PA+P0+P2)
        else:
            nout = nmult_in

        # --- k-cuts and masks are defined per *output* observable ---
        min_list = cut_pk['min_pk']; max_list = cut_pk['max_pk']
        _ensure_len('min_pk', min_list, nout, sky); _ensure_len('max_pk', max_list, nout, sky)

        xmask = [where((x >= min_list[i]) & (x <= max_list[i]))[0] for i in range(nout)]
        for i, m in enumerate(xmask):
            if m.size == 0:
                raise ValueError(f"[{sky}] Pk mask for output-index {i} is empty (check min_pk/max_pk).")
            if (m.min() < 0) or (m.max() >= N):
                raise ValueError(f"[{sky}] Pk mask for output-index {i} out of bounds.")
        cmask_pk = concatenate([m + i*N for i, m in enumerate(xmask)])  # now uses nout, not nmult_in

        # --- read input multipoles ---
        labels = _pk_labels(n_pk_ell)
        y_all = array([dd[label] for label in labels])  # (n_pk_ell, N)
        for ell_idx in range(n_pk_ell):
            if len(y_all[ell_idx]) != N:
                raise ValueError(f"[{sky}] Pk {labels[ell_idx]} length {len(y_all[ell_idx])} != len(x) {N}.")
        y_in = y_all[:nmult_in, :]  # (nmult_in, N)

        cov_pk_store = dsky['cov']['cov_pk'] if 'cov' in dsky else dsky['bPk']['cov']
        _assert_square_mat("cov_pk", cov_pk_store, sky)
        _assert_shape("cov_pk", cov_pk_store, (n_pk_ell*N, n_pk_ell*N), sky)
        _assert_finite("cov_pk", cov_pk_store, sky); _warn_not_symmetric("cov_pk", cov_pk_store, sky)

        # --- rotate (data + covariance) ---
        if wedge_mat is not None:
            y_out = einsum('ol,lk->ok', wedge_mat, y_in)  # (nout, N)
            cov4 = cov_pk_store.reshape(n_pk_ell, N, n_pk_ell, N)[:nmult_in, :, :nmult_in, :]
            cov_pk_eff = einsum('ol,pm,lkmj->okpj', wedge_mat, wedge_mat, cov4).reshape(nout*N, nout*N)
        else:
            y_out = y_in  # (nout==nmult_in, N)
            cov_pk_eff = _slice_cov_first_multipoles(cov_pk_store, n_pk_ell, nmult_in, N)  # (nout*N, nout*N)

        _assert_square_mat("cov_pk_eff", cov_pk_eff, sky)
        _assert_shape("cov_pk_eff", cov_pk_eff, (nout*N, nout*N), sky)
        _assert_finite("cov_pk_eff", cov_pk_eff, sky); _warn_not_symmetric("cov_pk_eff", cov_pk_eff, sky)

        y_err = sqrt(diag(cov_pk_eff)).reshape(nout, -1)

        x_arr = array([x for _ in range(nout)])
        plotting = {
            'mask_arr': xmask,
            'x_arr': [x_arr[i, xmask[i]] for i in range(nout)],
            'y_arr': [y_out[i, xmask[i]] for i in range(nout)],
            'y_err': [y_err[i, xmask[i]] for i in range(nout)],
            'x': x,
        }

        extras = {}
        if cfg.get('with_survey_mask'):
            sm = dd['survey_mask']
            mat_kp = sm['mat_kp']
            # output rows: the measured multipoles; input columns: all stored (the Correlator keeps those it models)
            if mat_kp.shape[0] < nmult_in:
                raise ValueError(f"[{sky}] survey_mask.mat_kp has {mat_kp.shape[0]} output multipoles, fewer than nmult={nmult_in}.")
            extras['survey_mask_arr_p'] = sm['arr_p']
            extras['survey_mask_mat_kp'] = mat_kp[:nmult_in]
        if cfg.get('with_binning'):
            extras['binning'] = data_binning(dd)
        if cfg.get('with_redshift_bin'):
            rz = dsky['redshift']
            extras['redshift_bin_z'] = rz['zz']; extras['redshift_bin_nz'] = rz['nz']
        if cfg.get('with_wedge'):
            extras['wedge_mat_wl'] = wedge_mat

        return {
            'y_pk_flat': y_out.reshape(-1),     # length = nout*N
            'cov_pk_eff': cov_pk_eff,           # shape = (nout*N, nout*N)
            'cmask_pk': cmask_pk,               # indices in [0, nout*N)
            'plotting': plotting,
            'extras': extras,
            'n_pk_ell': n_pk_ell,
            'nmult_in': nmult_in,               # input multipoles count
            'nout': nout,                       # output observables count
            'N': N,
            'wedge_mat': wedge_mat,
            'cov_pk_store': cov_pk_store,
        }

    def _build_bk_block(cfg, dsky, cut_bk, sky):
        dd = dsky['bBk']
        # Two possible formats supported:
        # - triangle-format: 'k123' (3, Nt) and multipoles named like 'l0', 'l2mu_1', or 'multipoles' dict
        # - tripoSH/pair-format: 'k12' (2, Npair) and multipoles named as 3-digit codes like '000','202',...
        import re

        # detect tripoSH keys
        tripo_keys = [k for k in dd.keys() if re.match(r'^\d{3}$', str(k))]
        is_tripo = (len(tripo_keys) > 0) or ('k12' in dd and 'k123' not in dd)

        if is_tripo:
            # pair-based tripoSH representation
            k12 = array(dd.get('k12'))
            if k12 is None:
                raise ValueError(f"[{sky}] tripoSH Bk format detected but no 'k12' present in data.")
            # normalize shape to (2, M)
            k12 = array(k12)
            if k12.ndim != 2:
                raise ValueError(f"[{sky}] 'k12' must be 2D; got shape {k12.shape}.")
            if k12.shape[0] == 2 and k12.shape[1] >= 1:
                k12c = k12
            elif k12.shape[1] == 2 and k12.shape[0] >= 1:
                k12c = k12.T
            else:
                raise ValueError(f"[{sky}] 'k12' expected shape (2,N) or (N,2); got {k12.shape}.")

            # stored multipole keys: prefer explicit 'multipoles' dict, else tripo keys
            if 'multipoles' in dd and isinstance(dd.get('multipoles'), dict):
                labels = list(dd['multipoles'].keys())
                stored_codes = labels
                y_list = [dd['multipoles'][name] for name in labels]
            else:
                stored_codes = _stored_bk_names(dd, tripo_keys)
                y_list = [dd[k] for k in stored_codes]

            y_req = array(y_list)
            M0 = y_req.shape[1]

            # requested multipoles from cfg
            mp_bk_cfg = cfg.get('bk_tripoSH_multipole', None)
            if mp_bk_cfg is None:
                warnings.warn(f"[{sky}] cfg['bk_tripoSH_multipole'] not provided; defaulting to available tripoSH entries.")
                requested_codes = stored_codes[:1] if stored_codes else []
                cfg['bk_tripoSH_multipole'] = requested_codes
            else:
                # convert list of dicts into code strings if needed
                if isinstance(mp_bk_cfg, (list, tuple)) and len(mp_bk_cfg) and isinstance(mp_bk_cfg[0], dict):
                    requested_codes = []
                    for d in mp_bk_cfg:
                        try:
                            l1 = int(d.get('l1'))
                            l2 = int(d.get('l2'))
                            L = int(d.get('L'))
                            requested_codes.append(f"{l1}{l2}{L}")
                        except Exception:
                            raise ValueError(f"[{sky}] bk_tripoSH_multipole entries must contain integer 'l1','l2','L'.")
                else:
                    # assume user provided code strings
                    requested_codes = list(mp_bk_cfg)

            n_bk_store = len(stored_codes)
            # validate requested are present
            for code in requested_codes:
                if code not in stored_codes:
                    raise ValueError(f"[{sky}] Requested tripoSH entry {code} not found in data (available: {stored_codes}).")

            # assemble requested arrays
            labels_req_new = requested_codes
            y_req = array([dd[label] for label in labels_req_new])
            M0 = y_req.shape[1]

            # pair counts
            k1 = k12c[0]; k2 = k12c[1]

        else:
            # triangle-based format (existing behavior)
            if 'k123' not in dd:
                raise ValueError(f"[{sky}] Bk data must contain 'k123' array of shape (3, Nt).")
            k123 = array(dd['k123'])
            if k123.ndim != 2 or k123.shape[0] != 3:
                raise ValueError(f"[{sky}] 'k123' must have shape (3, Nt); got {k123.shape}.")
            k123_eff = array(dd.get('k123_eff')) if ('k123_eff' in dd and dd.get('k123_eff') is not None) else None

            # Detect multipoles directly from bBk keys (e.g., 'l0', 'l2mu_1', etc.)
            store_entries = []
            for name in _stored_bk_names(dd, [k for k in dd.keys() if k not in ['k123', 'k123_eff', 'survey_mask'] and _parse_multipole_name(k)[0] is not None]):
                l, mu = _parse_multipole_name(name)
                store_entries.append((l, mu, str(name)))
            if not store_entries:
                raise ValueError(f"[{sky}] bBk has no multipole entries (expected keys like 'l0', 'l2mu_1', etc.).")
            stored_tuples = [(l, mu) for (l, mu, k) in store_entries]
            n_bk_store = len(stored_tuples)
            # Read arrays in stored order directly from bBk keys
            y_list = [dd[k] for (l, mu, k) in store_entries]
            y_req = array(y_list)
            M0 = y_req.shape[1]

        # If tripoSH/pair-format was detected above, handle requested multipoles and covariance slicing here
        if is_tripo:
            # requested_codes and stored_codes / labels_req_new prepared above
            # pair coordinates already set: k1,k2
            if not (len(k1) == len(k2) == M0):
                raise ValueError(f"[{sky}] Inconsistent Bk arrays for tripoSH: len(k1)={len(k1)}, len(k2)={len(k2)}, len(l0)={M0}.")

            is_diag_pairs = allclose(k1, k2)

            raw_min_bk = cut_bk.get('min_bk') if cut_bk is not None else cfg.get('kmin_bk', -1e99)
            raw_max_bk = cut_bk.get('max_bk') if cut_bk is not None else cfg.get('kmax_bk', +1e99)

            S_max = cut_bk.get('S_max', np.inf)
            R_max = cut_bk.get('R_max', np.inf)
            if isinstance(S_max, (list, tuple, np.ndarray)) and len(S_max) > 0:
                S_max = S_max[0]
            if isinstance(R_max, (list, tuple, np.ndarray)) and len(R_max) > 0:
                R_max = R_max[0]
            # pair mask selection: mirror triangle logic conservatively
            S = 0.5 * (k1 + k2)
            # avoid divide-by-zero for pathological pairs; treat k1=0 as R=inf (filtered out by R_max)
            R = where(k1 != 0, k2 / k1, np.inf)

            # indices of requested multipoles in stored ordering
            req_idxs = [stored_codes.index(code) for code in requested_codes]
            nmult_bk = len(requested_codes)

            if is_diag_pairs: # k1 = k2: cuts are per multipole (a (k1, k2) leg reading would be degenerate)
                kdiag = k1
                kmin_by_mult = _resolve_bk_multipole_cuts(raw_min_bk, nmult_bk, cfg.get('kmin_bk', -1e99), sky=sky, name='min_bk')
                kmax_by_mult = _resolve_bk_multipole_cuts(raw_max_bk, nmult_bk, cfg.get('kmax_bk', +1e99), sky=sky, name='max_bk')
                bmask_arr = []
                for j in range(nmult_bk):
                    mask_j = where(
                        (kdiag >= kmin_by_mult[j]) & (kdiag <= kmax_by_mult[j]) &
                        (S <= S_max) & (R <= R_max)
                    )[0]
                    if mask_j.size == 0:
                        raise ValueError(f"[{sky}] Bk mask empty for multipole {requested_codes[j]} with k in [{kmin_by_mult[j]}, {kmax_by_mult[j]}], S_max={S_max}, R_max={R_max}.")
                    if (mask_j.min() < 0) or (mask_j.max() >= M0):
                        raise ValueError(f"[{sky}] Bk mask out of bounds 0..{M0-1} for multipole {requested_codes[j]}.")
                    bmask_arr.append(mask_j)
            else:
                kmin1, kmin2 = _resolve_bk_pair_cut(raw_min_bk, cfg.get('kmin_bk', -1e99))
                kmax1, kmax2 = _resolve_bk_pair_cut(raw_max_bk, cfg.get('kmax_bk', +1e99))
                bmask_tri = where(
                    (k1 >= kmin1) & (k1 <= kmax1) &
                    (k2 >= kmin2) & (k2 <= kmax2) &
                    (S <= S_max) & (R <= R_max)
                )[0]
                if bmask_tri.size == 0:
                    raise ValueError(f"[{sky}] Bk mask empty with k1 in [{kmin1}, {kmax1}], k2 in [{kmin2}, {kmax2}], S_max={S_max}, R_max={R_max}.")
                if (bmask_tri.min() < 0) or (bmask_tri.max() >= M0):
                    raise ValueError(f"[{sky}] Bk mask out of bounds 0..{M0-1}.")
                bmask_arr = [bmask_tri.copy() for _ in range(nmult_bk)]

            # flattened mask across multipoles in the requested ordering
            bmask_flat = concatenate([mask_j + j*M0 for j, mask_j in enumerate(bmask_arr)])

            cov_bk_store = dsky['cov']['cov_bk']
            _assert_square_mat("cov_bk", cov_bk_store, sky)

            # reshape/slice stored covariance to requested multipoles
            n_bk_store_cov = cov_bk_store.shape[0] // M0
            if n_bk_store_cov * M0 != cov_bk_store.shape[0]:
                raise ValueError(f"[{sky}] cov_bk has unexpected shape {cov_bk_store.shape}.")
            if n_bk_store_cov < nmult_bk:
                raise ValueError(f"[{sky}] cov_bk stores {n_bk_store_cov} multipoles but cfg requests {nmult_bk}.")
            if max(req_idxs) >= n_bk_store_cov:
                raise ValueError(f"[{sky}] cov_bk stores {n_bk_store_cov} multipole blocks: none for the requested stored index {max(req_idxs)}.")
            if n_bk_store_cov != n_bk_store: warnings.warn(f"[{sky}] cov_bk stores {n_bk_store_cov} multipole blocks for {n_bk_store} stored Bk multipoles: assuming its blocks follow the stored order.")
            cov4 = cov_bk_store.reshape(n_bk_store_cov, M0, n_bk_store_cov, M0)
            cov4_sub = cov4[req_idxs, :, :][:, :, req_idxs, :]
            cov_bk_eff = cov4_sub.reshape(nmult_bk*M0, nmult_bk*M0)

            _assert_shape("cov_bk", cov_bk_eff, (nmult_bk*M0, nmult_bk*M0), sky)
            _assert_finite("cov_bk", cov_bk_eff, sky); _warn_not_symmetric("cov_bk", cov_bk_eff, sky)

            cov_pkbk_store = dsky['cov'].get('cov_pkbk')
            if cov_pkbk_store is not None:
                if cov_pkbk_store.ndim != 2 or (cov_pkbk_store.shape[1] % M0) != 0:
                    raise ValueError(f"[{sky}] cov_pkbk has unexpected shape {cov_pkbk_store.shape}.")
                col_idxs = concatenate([arange(M0) + idx*M0 for idx in req_idxs])
                cov_pkbk_store = cov_pkbk_store[:, col_idxs]
                _assert_finite("cov_pkbk", cov_pkbk_store, sky)

            bk_extras = {}
            if c.get('with_bk_survey_mask') and 'survey_mask' in dd:
                sm = dd['survey_mask']
                bk_survey_mask_mono_only = c.get('bk_survey_mask_mono_only', False) and (requested_codes == ['000'])
                mat_alkp = sm['mat_kp']
                if bk_survey_mask_mono_only:
                    if verbose: print('Bk survey mask: monopole-only window shortcut on')
                    mat_alkp = mat_alkp[:1, :1]
                bk_extras['bk_survey_mask'] = {**sm, 'mat_kp': mat_alkp, 'basis': 'tripoSH'}
                

            # pick monopole position among requested codes if any correspond to '000'
            mono_pos = 0
            for ii, code in enumerate(requested_codes):
                if code == '000':
                    mono_pos = ii; break

            err_full = sqrt(diag(cov_bk_eff)).reshape(nmult_bk, M0)
            bkerr = err_full[mono_pos, bmask_arr[mono_pos]]
            bkerr_masked = [err_full[i, mask_i] for i, mask_i in enumerate(bmask_arr)]

            y_bk_flat = array([dd[label] for label in labels_req_new]).reshape(nmult_bk*M0)

            bk_multipole_meta = [{'code': str(code)} for code in requested_codes]
            bk_multipole_store_meta = [{'code': str(code)} for code in stored_codes]

            k123_compat = None

            return {
                'y_bk_flat': y_bk_flat,
                'bk_arr': array([dd[label] for label in labels_req_new]),
                'cov_bk': cov_bk_eff,
                'cov_pkbk_store': cov_pkbk_store,
                'bmask_flat': bmask_flat,
                'bmask_tri': bmask_arr[mono_pos],
                'bmask_arr': bmask_arr,
                'k123': k123_compat,
                'k123_eff': None,
                'bkerr': bkerr,
                'bkerr_arr': err_full,
                'bkerr_masked': bkerr_masked,
                'bk_extras': bk_extras,
                'M': nmult_bk * M0,
                'M0': M0,
                'nmult_bk': nmult_bk,
                'n_bk_store': n_bk_store,
                'store_indices': req_idxs,
                'bk_multipole': bk_multipole_meta,
                'bk_multipole_store': bk_multipole_store_meta,
                'k12': k12c,
                'k12_eff': array(dd.get('k12_eff')) if dd.get('k12_eff') is not None else None,
                'diag_pairs': bool(is_diag_pairs),
            }

        # requested multipoles: prefer cfg['bk_multipole'] if provided, else default to monopole
        mp_bk_cfg = cfg.get('bk_multipole', None)
        if mp_bk_cfg is None:
            # extract available multipoles from detected entries; default to monopole if present
            available = [{'l': l, 'mu_i': mu} for (l, mu, k) in store_entries]
            monopole = [m for m in available if m.get('l') == 0]
            if monopole:
                warnings.warn(f"[{sky}] cfg['bk_multipole'] not provided; defaulting to monopole l=0 from file.")
                mp_bk_cfg = monopole
            else:
                warnings.warn(f"[{sky}] cfg['bk_multipole'] not provided and no monopole in file; using first available multipole.")
                mp_bk_cfg = [available[0]] if available else [{'l': 0, 'mu_i': 1}]
            cfg['bk_multipole'] = mp_bk_cfg
        
        if isinstance(mp_bk_cfg, (list, tuple)):
            requested_entries = []
            try:
                for d in mp_bk_cfg:
                    l = int(d.get('l'))
                    mu = d.get('mu_i', None)
                    mu = int(mu) if mu is not None else None
                    requested_entries.append((l, mu))
            except Exception:
                raise ValueError(f"[{sky}] cfg['bk_multipole'] list must contain dicts with integer 'l' and optional 'mu_i' entries.")
        else:
            # legacy integer: take first n components in stored order
            try:
                nreq = int(mp_bk_cfg)
            except Exception:
                raise ValueError(f"[{sky}] cfg['bk_multipole'] must be list or integer.")
            if nreq < 1:
                raise ValueError(f"[{sky}] cfg['bk_multipole'] must request at least 1 multipole.")
            requested_entries = stored_tuples[:min(nreq, n_bk_store)]

        nmult_bk = len(requested_entries)
        if nmult_bk < 1:
            raise ValueError(f"[{sky}] cfg['bk_multipole'] must request at least 1 multipole.")

        # validate requested entries are present in file
        for ent in requested_entries:
            if ent not in stored_tuples:
                raise ValueError(f"[{sky}] Requested Bk multipole entry {ent} not found in data (available: {stored_tuples}).")

        # Get labels/arrays for requested entries (directly from bBk, no wrapper)
        labels_req_new = [next(k for (l, mu, k) in store_entries if (l, mu) == ent) for ent in requested_entries]
        y_req = array([dd[label] for label in labels_req_new])
        M0 = y_req.shape[1]

        if cut_bk is not None and ('min_bk' in cut_bk or 'max_bk' in cut_bk):

            if nmult_bk<2:
                kmin = _resolve_bk_scalar_cut(cut_bk.get('min_bk'), cfg.get('kmin_bk', -1e99))
                kmax = _resolve_bk_scalar_cut(cut_bk.get('max_bk'), cfg.get('kmax_bk', +1e99))
            else:
                kmin_by_mult = _resolve_bk_multipole_cuts(
                    cut_bk.get('min_bk'),
                    nmult_bk,
                    cfg.get('kmin_bk', -1e99),
                    sky=sky,
                    name='min_bk',
                )

                kmax_by_mult = _resolve_bk_multipole_cuts(
                    cut_bk.get('max_bk'),
                    nmult_bk,
                    cfg.get('kmax_bk', +1e99),
                    sky=sky,
                    name='max_bk',
                )

        else:
            kmin = cfg.get('kmin_bk', -1e99); kmax = cfg.get('kmax_bk', +1e99)

        # central coordinates per triangle provided by k123: shape (3, Nt)
        k1, k2, k3 = k123[0], k123[1], k123[2]
        if not (len(k1) == len(k2) == len(k3) == M0):
            raise ValueError(f"[{sky}] Inconsistent Bk arrays: len(k1)={len(k1)}, len(k2)={len(k2)}, len(k3)={len(k3)}, len(l0)={M0}.")

        # triangle mask in original triangle indexing
        requested = [(l, 1 if mu is None else mu) for (l, mu) in requested_entries]
        # bmask_tri = where((np.round(k3-0.195, decimals=6) == 0) & (k2 == k3) & (k1 >= kmin))[0]
        # bmask_tri = where((k3 == 0.195) & (k2 == k3) & (k3 <= kmax) & (k1 >= kmin))[0]
        if nmult_bk < 2:
            bmask_tri = where((k3 <= kmax) & (k1 >= kmin) & ~_redundant_bk_triangles(k123, requested[0], requested, cfg.get('bk_mask_q1_isosceles', False)))[0]
            if bmask_tri.size == 0: raise ValueError(f"[{sky}] Bk mask empty with kmin_bk={kmin}, kmax_bk={kmax}.")
            if (bmask_tri.min() < 0) or (bmask_tri.max() >= M0): raise ValueError(f"[{sky}] Bk mask out of bounds 0..{M0-1}.")

            
            # flattened mask across multipoles in the *requested* ordering (must match y_req / y_bk_flat)
            bmask_flat = concatenate([bmask_tri + j*M0 for j in range(nmult_bk)])
        else:
            bmask_arr = []
            for j in range(nmult_bk):
                redundant = _redundant_bk_triangles(k123, requested[j], requested, cfg.get('bk_mask_q1_isosceles', False)) # exact duplicates among the requested quadrupoles: the covariance is singular with them
                mask_j = where(
                    (k3 <= kmax_by_mult[j]) &
                    (k1 >= kmin_by_mult[j]) & ~redundant)[0]
                bmask_arr.append(mask_j)

            bmask_flat = concatenate([mask_j + j * M0 for j, mask_j in enumerate(bmask_arr)])
        # indices of requested multipoles in the *stored* ordering (needed for covariance slicing)
        req_idxs = [stored_tuples.index(ent) for ent in requested_entries]

        cov_bk_store = dsky['cov']['cov_bk']
        _assert_square_mat("cov_bk", cov_bk_store, sky)

        # reshape/slice stored covariance to requested multipoles
        n_bk_store_cov = cov_bk_store.shape[0] // M0
        if n_bk_store_cov * M0 != cov_bk_store.shape[0]:
            raise ValueError(f"[{sky}] cov_bk has unexpected shape {cov_bk_store.shape}.")
        if n_bk_store_cov < nmult_bk:
            raise ValueError(f"[{sky}] cov_bk stores {n_bk_store_cov} multipoles but cfg requests {nmult_bk}.")
        if max(req_idxs) >= n_bk_store_cov:
            raise ValueError(f"[{sky}] cov_bk stores {n_bk_store_cov} multipole blocks: none for the requested stored index {max(req_idxs)}.")
        if n_bk_store_cov != n_bk_store: warnings.warn(f"[{sky}] cov_bk stores {n_bk_store_cov} multipole blocks for {n_bk_store} stored Bk multipoles: assuming its blocks follow the stored order.")
        cov4 = cov_bk_store.reshape(n_bk_store_cov, M0, n_bk_store_cov, M0)
        cov4_sub = cov4[req_idxs, :, :][:, :, req_idxs, :]
        cov_bk_eff = cov4_sub.reshape(nmult_bk*M0, nmult_bk*M0)

        _assert_shape("cov_bk", cov_bk_eff, (nmult_bk*M0, nmult_bk*M0), sky)
        _assert_finite("cov_bk", cov_bk_eff, sky); _warn_not_symmetric("cov_bk", cov_bk_eff, sky)

        cov_pkbk_store = dsky['cov'].get('cov_pkbk')  # ((n_pk_ell*N), n_bk_store_cov*M0)
        if cov_pkbk_store is not None:
            if cov_pkbk_store.ndim != 2 or (cov_pkbk_store.shape[1] % M0) != 0:
                raise ValueError(f"[{sky}] cov_pkbk has unexpected shape {cov_pkbk_store.shape}.")
            # slice columns to only requested multipoles (in stored ordering)
            col_idxs = concatenate([arange(M0) + idx*M0 for idx in req_idxs])
            cov_pkbk_store = cov_pkbk_store[:, col_idxs]
            _assert_finite("cov_pkbk", cov_pkbk_store, sky)

        bk_extras = {'bk_binning': data_binning(dd)}
        if c.get('with_bk_survey_mask') and 'survey_mask' in dd:
            sm = dd['survey_mask']
            bk_extras['bk_survey_mask'] = sm # Legendre window, its outputs already selected as requested (_io_bk_window)

        # pick monopole position among requested entries for plotting/back-compat
        mono_pos = 0
        for ii, (l, mu) in enumerate(requested_entries):
            if l == 0:
                mono_pos = ii
                break
        err_full = sqrt(diag(cov_bk_eff)).reshape(nmult_bk, M0)
        if nmult_bk < 2:
            # masked monopole (back-compat)
            bkerr = err_full[mono_pos, bmask_tri]
            # per-multipole masked errors
            bkerr_masked = err_full[:, bmask_tri]
        else:
            # Monopole errors, retained for backward compatibility.
            bkerr = err_full[mono_pos, bmask_arr[mono_pos]]
            # Errors selected using each multipole's own mask.
            bkerr_masked = [err_full[i, mask_i]for i, mask_i in enumerate(bmask_arr)]

        # flatten requested multipoles into single vector
        y_bk_flat = y_req.reshape(nmult_bk*M0)

        # construct multipole metadata list-of-dicts (ensure mu_i present)
        bk_multipole_meta = [{'l': int(l), 'mu_i': int(mu) if (mu is not None) else 1} for (l, mu) in requested_entries]
        bk_multipole_store_meta = [{'l': int(l), 'mu_i': int(mu) if (mu is not None) else 1} for (l, mu) in stored_tuples]

        return {
            'y_bk_flat': y_bk_flat,
            'bk_arr': y_req,
            'cov_bk': cov_bk_eff,
            'cov_pkbk_store': cov_pkbk_store,
            'bmask_flat': bmask_flat,
            'bmask_tri': bmask_tri if nmult_bk < 2 else bmask_arr[mono_pos],
            'bmask_arr': [bmask_tri] if nmult_bk < 2 else bmask_arr,
            'k123': k123,
            'k123_eff': k123_eff,
            'bkerr': bkerr,
            'bkerr_arr': err_full,
            'bkerr_masked': bkerr_masked,
            'bk_extras': bk_extras,
            'M': nmult_bk * M0,
            'M0': M0,
            'nmult_bk': nmult_bk,
            'n_bk_store': n_bk_store,
            'store_indices': req_idxs,
            'bk_multipole': bk_multipole_meta,
            'bk_multipole_store': bk_multipole_store_meta,  
        }

    def _build_alpha_block(cfg, dsky, pk_ctx, bk_ctx, sky):
        """Optional BAO-rec α: returns vector/cov and cross-covs; rotates Pk-side of cross if wedge is on."""
        if not cfg.get('with_bao_rec', False): return None
        br = dsky['bao_rec']
        if bool(br['fid'].get('iso', False)):
            alpha_vec = array([br['alpha']['iso']], dtype=float)
        else:
            alpha_vec = array([br['alpha']['par'], br['alpha']['per']], dtype=float)
        A = alpha_vec.size

        cov_alpha = br['cov'].get('alpha', None)
        if cov_alpha is None:
            raise ValueError(f"[{sky}] cov_alpha is required when with_bao_rec=True.")
        _assert_square_mat("cov_alpha", cov_alpha, sky); _assert_shape("cov_alpha", cov_alpha, (A, A), sky)
        _assert_finite("cov_alpha", cov_alpha, sky); _warn_not_symmetric("cov_alpha", cov_alpha, sky)

        cov_pkalpha_store = br['cov'].get('cov_pkalpha', br['cov'].get('cross-bPk', None))  # ((n_pk_ell*N), A)
        cov_bkalpha = br['cov'].get('cov_bkalpha', br['cov'].get('cross-bBk', None))        # (M, A)

        # Prepare effective (nout*N, A) for Pk×alpha.
        C_pkalpha_eff = None
        if pk_ctx is not None:
            C_pkalpha_eff = zeros((pk_ctx['nout'] * pk_ctx['N'], A))
            if cov_pkalpha_store is None:
                warnings.warn(f"[{sky}] cov_pkalpha missing; assuming zero Pk–α cross-covariance.")
            else:
                if cov_pkalpha_store.ndim != 2 or cov_pkalpha_store.shape[1] != A:
                    raise ValueError(f"[{sky}] cov_pkalpha expected (_, {A}); got {cov_pkalpha_store.shape}.")
                _assert_finite("cov_pkalpha", cov_pkalpha_store, sky)
                n_pk_ell_store = cov_pkalpha_store.shape[0] // pk_ctx['N']
                use_nell = min(n_pk_ell_store, pk_ctx['n_pk_ell'], pk_ctx['nmult_in'])
                C_resh = cov_pkalpha_store.reshape(n_pk_ell_store, pk_ctx['N'], A)[:use_nell, :, :]
                if use_nell != pk_ctx['nmult_in']:
                    pad = pk_ctx['nmult_in'] - use_nell
                    if pad > 0: C_resh = concatenate([C_resh, zeros((pad, pk_ctx['N'], A))], axis=0)
                if pk_ctx['wedge_mat'] is not None:
                    # C_resh: (nmult_in, N, A); wedge_mat: (nout, nmult_in) -> (nout, N, A)
                    C_pkalpha_eff = einsum('ol,lna->ona', pk_ctx['wedge_mat'], C_resh).reshape(pk_ctx['nout']*pk_ctx['N'], A)
                else:
                    C_pkalpha_eff = C_resh.reshape(pk_ctx['nout']*pk_ctx['N'], A)

        # Bk×α: ensure shape (M, A), zero-fill if missing
        if bk_ctx is not None:
            M = bk_ctx['M']
            if cov_bkalpha is None:
                warnings.warn(f"[{sky}] cov_bkalpha missing; assuming zero Bk–α cross-covariance.")
                C_bkalpha = zeros((M, A))
            else:
                M0 = bk_ctx['M0']
                expected_rows = bk_ctx['n_bk_store'] * M0
                _assert_shape(
                    "cov_bkalpha (stored)", cov_bkalpha, (expected_rows, A), sky
                )
                row_indices = concatenate([
                    arange(M0) + index * M0
                    for index in bk_ctx['store_indices']
                ])
                C_bkalpha = cov_bkalpha[row_indices]
                _assert_shape("cov_bkalpha (requested)", C_bkalpha, (M, A), sky)
                _assert_finite("cov_bkalpha", C_bkalpha, sky)
        else:
            C_bkalpha = None

        return {
            'alpha_vec': alpha_vec,
            'cov_alpha': cov_alpha,
            'cov_pkalpha_eff': C_pkalpha_eff,
            'cov_bkalpha': C_bkalpha,
            'A': A,
            'bao_rec_fid': br.get('fid', None),
        }

    # ---------- main ----------
    outputs = _outputs_set(c)
    supported = {'bPk', 'bBk'}
    if not outputs <= supported:
        raise ValueError(f"Unsupported outputs in c['output']: {outputs - supported}")

    fd_sky = []

    for sky, cuts in c['sky'].items():
        dsky = data[sky]

        # scale cuts
        cut_pk = None
        if 'bPk' in outputs:
            nmult_for_sky = int(c['multipole'])  # how many ℓ you’ll include
            cut_pk = _normalize_pk_cuts(cuts, sky, nmult_for_sky, verbose=verbose)
        cut_bk = {
            'min_bk': cuts.get('min_bk', c.get('kmin_bk', -1e99)),
            'max_bk': cuts.get('max_bk', c.get('kmax_bk', +1e99)),
            'S_max': cuts.get('S_max', np.inf),
            'R_max': cuts.get('R_max', np.inf),
        }

        fdata = {'z': dsky['z']['eff']}
        if c.get('with_ap') or c.get('with_bk_ap') or c.get('with_redshift_smearing'): fdata['fid'] = dsky['fid']
        if c.get('with_redshift_smearing') and 'redshift_error' in dsky: fdata['redshift_error'] = dsky['redshift_error'] # velocity-error PDF: only skies that carry one are smeared

        y_blocks, masks, offset = [], [], 0

        # ---- Pk ----
        pk_ctx = None
        if 'bPk' in outputs:
            pk_ctx = _build_pk_block(c, dsky, cut_pk, sky)
            y_blocks.append(pk_ctx['y_pk_flat'])
            masks.append(offset + pk_ctx['cmask_pk']); offset += pk_ctx['y_pk_flat'].size
            fdata.update({
                'mask_arr': pk_ctx['plotting']['mask_arr'],
                'x_arr': pk_ctx['plotting']['x_arr'],
                'y_arr': pk_ctx['plotting']['y_arr'],
                'y_err': pk_ctx['plotting']['y_err'],
                'x': pk_ctx['plotting']['x'],
            })
            fdata.update(pk_ctx['extras'])

        # ---- Bk ----
        bk_ctx = None
        if 'bBk' in outputs:
            bk_ctx = _build_bk_block(c, dsky, cut_bk, sky)
            y_blocks.append(bk_ctx['y_bk_flat'])
            masks.append(offset + bk_ctx['bmask_flat']); offset += bk_ctx['y_bk_flat'].size
            # include per-multipole error arrays alongside legacy monopole 'bkerr'
            fdata.update({
                'k123': bk_ctx['k123'],
                'k123_eff': bk_ctx.get('k123_eff'),
                'bkerr': bk_ctx['bkerr'],
                'bk_arr': bk_ctx['bk_arr'],
                'bkerr_arr': bk_ctx.get('bkerr_arr'),           # shape = (nmult, M0)
                'bkerr_masked': bk_ctx.get('bkerr_masked'),     # list of per-multipole masked errors
                'bk_mask': bk_ctx.get('bmask_tri'),
                'bk_mask_arr': bk_ctx.get('bmask_arr'),
                'k12': bk_ctx.get('k12'),
                'k12_eff': bk_ctx.get('k12_eff'),
                'bk_multipole': bk_ctx.get('bk_multipole'),     # multipole metadata (tripoSH code or Legendre l/mu_i)
                'bk_diag_pairs': bk_ctx.get('diag_pairs', False),
            })
            fdata.update(bk_ctx['bk_extras'])
            # ---- store all multipoles for plotting ----
            try:
                M0 = bk_ctx.get('M0', None)
                meta = bk_ctx.get('bk_multipole', None)

                # always keep the full flattened vector
                fdata['bk_data_flat'] = bk_ctx['y_bk_flat']

                if M0 is not None and isinstance(meta, list):
                    nmult = len(meta)
                    # reshape to (nmult, M0)
                    fdata['bk_data'] = bk_ctx['y_bk_flat'].reshape(nmult, M0)

                    # optional: also keep monopole separately for back-compat
                    mono_idx = next((ii for ii, m in enumerate(meta) if int(m.get('l', 0)) == 0), 0)
                    fdata['bk_data_mono'] = fdata['bk_data'][mono_idx].copy()

                elif M0 is not None:
                    # if metadata missing, infer nmult from length
                    nmult = bk_ctx['y_bk_flat'].size // M0
                    fdata['bk_data'] = bk_ctx['y_bk_flat'][:nmult * M0].reshape(nmult, M0)
                    fdata['bk_data_mono'] = fdata['bk_data'][0].copy()

                else:
                    # no M0 info: fall back to flat only
                    fdata['bk_data'] = bk_ctx['y_bk_flat']
                    fdata['bk_data_mono'] = bk_ctx['y_bk_flat']  # best-effort

            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"[{sky}] Could not prepare Bk plotting arrays.") from error

        # ---- α (BAO-rec) optional ----
        model_mask = concatenate(masks) if len(masks) > 1 else masks[0]
        alpha_ctx = _build_alpha_block(c, dsky, pk_ctx, bk_ctx, sky)
        if alpha_ctx is not None:
            y_blocks.append(alpha_ctx['alpha_vec'])
            masks.append(offset + arange(alpha_ctx['A'], dtype=int)); offset += alpha_ctx['A']
            if alpha_ctx['bao_rec_fid'] is not None: fdata['bao_rec_fid'] = alpha_ctx['bao_rec_fid']

        # concat y + mask
        y_all = concatenate(y_blocks) if len(y_blocks) > 1 else y_blocks[0]
        cmask = concatenate(masks) if len(masks) > 1 else masks[0]
        if (cmask.min() < 0) or (cmask.max() >= y_all.size):
            raise ValueError(f"[{sky}] Joint mask out of bounds 0..{y_all.size-1}.")
        if (array(sorted(set(cmask.tolist()))) != array(sorted(cmask.tolist()))).any():
            raise ValueError(f"[{sky}] Joint mask has repeated indices; check offsets.")

        # ---- assemble covariance blocks ----
        # Diagonals
        C_pk = pk_ctx['cov_pk_eff'] if pk_ctx else None
        C_bk = bk_ctx['cov_bk']     if bk_ctx else None
        C_al = alpha_ctx['cov_alpha'] if alpha_ctx is not None else None

        # Cross: Pk×Bk
        C_pkbk = None
        if pk_ctx and bk_ctx:
            C_pkbk_store = bk_ctx['cov_pkbk_store']
            nout, N, n_pk_ell, W = pk_ctx['nout'], pk_ctx['N'], pk_ctx['n_pk_ell'], pk_ctx['wedge_mat']
            if C_pkbk_store is None:
                warnings.warn(
                    f"[{sky}] cov_pkbk missing; assuming zero Pk-Bk cross-covariance.",
                    UserWarning,
                    stacklevel=2,
                )
                C_pkbk = zeros((nout * N, C_bk.shape[0]))
            else:
                # reshape/slice in input-multipole space
                n_pk_ell_store = C_pkbk_store.shape[0] // N
                use_nell = min(n_pk_ell_store, n_pk_ell, pk_ctx['nmult_in'])
                C_resh = C_pkbk_store.reshape(n_pk_ell_store, N, -1)[:use_nell, :, :]
                if use_nell != pk_ctx['nmult_in']:
                    pad = pk_ctx['nmult_in'] - use_nell
                    if pad > 0: C_resh = concatenate([C_resh, zeros((pad, N, C_resh.shape[2]))], axis=0)
                if W is not None: C_pkbk = einsum('ol,lnm->onm', W, C_resh).reshape(nout*N, -1)
                else: C_pkbk = C_resh.reshape(nout*N, -1)
                _assert_shape("cov_pkbk (eff)", C_pkbk, (nout*N, C_bk.shape[0]), sky)
        
        # Cross: Pk×α
        C_pkal = alpha_ctx['cov_pkalpha_eff'] if alpha_ctx is not None else None
        # Cross: Bk×α
        C_bkal = alpha_ctx['cov_bkalpha'] if alpha_ctx is not None else None

        # Build C_full by case
        if pk_ctx and not bk_ctx and alpha_ctx is None:
            C_full = C_pk
        elif bk_ctx and not pk_ctx and alpha_ctx is None:
            C_full = C_bk
        elif pk_ctx and alpha_ctx is not None and not bk_ctx:
            C_full = block([[C_pk,      C_pkal],
                            [C_pkal.T,  C_al  ]])
        elif bk_ctx and alpha_ctx is not None and not pk_ctx:
            C_full = block([[C_bk,      C_bkal],
                            [C_bkal.T,  C_al  ]])
        elif pk_ctx and bk_ctx and alpha_ctx is None:
            C_full = block([[C_pk,   C_pkbk],
                            [C_pkbk.T, C_bk]])
        else:
            # Pk + Bk + α
            if C_pkal is None:
                warnings.warn(f"[{sky}] cov_pkalpha missing; zero-filling.")
                C_pkal = zeros((pk_ctx['nout']*pk_ctx['N'], alpha_ctx['A']))
            if C_bkal is None:
                warnings.warn(f"[{sky}] cov_bkalpha missing; zero-filling.")
                C_bkal = zeros((bk_ctx['M'], alpha_ctx['A']))
            C_full = block([
                [C_pk,      C_pkbk,     C_pkal],
                [C_pkbk.T,  C_bk,       C_bkal],
                [C_pkal.T,  C_bkal.T,   C_al  ],
            ])

        # subset + checks
        C_use = C_full[ix_(cmask, cmask)]
        _assert_square_mat("C_use", C_use, sky); _assert_shape("C_use", C_use, (cmask.size, cmask.size), sky)
        _assert_finite("C_use", C_use, sky); _warn_not_symmetric("C_use", C_use, sky)
        C_use = 0.5*(C_use + C_use.T)

        # covariance volume factor
        cov_vol_factor = 1.
        if 'volume_factor' in c: 
            cov_vol_factor = c['volume_factor']
            C_use *= cov_vol_factor

        # Invert and apply the data-only Hartlap factor. Percival depends on
        # the fitted parameter count and is applied later by Inference.
        P_uncorrected = invert_covariance(C_use, sky, c.get('covariance_regularization'))
        P = P_uncorrected.copy()

        nsims = normalize_nsims(dsky.get('cov', {}).get('nsims', None))
        hartlap, percival = None, None
        hartlap = hartlap_factor(nsims, len(cmask))
        if hartlap is not None:
            P *= hartlap

        # verbose summary
        _summarize_sky(
            sky,
            outputs=outputs,
            n_pk_ell=(pk_ctx['n_pk_ell'] if pk_ctx else None),
            nmult_in=(pk_ctx['nmult_in'] if pk_ctx else None),
            nout=(pk_ctx['nout'] if pk_ctx else None),
            N=(pk_ctx['N'] if pk_ctx else None),
            pk_bins_kept=(pk_ctx['cmask_pk'].size if pk_ctx else None),
            M=(bk_ctx['M'] if bk_ctx else None),
            bk_bins_kept=(bk_ctx['bmask_tri'].size if bk_ctx else None),
            bk_multipoles=(bk_ctx.get('bk_multipole') if bk_ctx else None),                 
            bk_multipoles_store=(bk_ctx.get('bk_multipole_store') if bk_ctx else None),  
            alpha_on=(alpha_ctx is not None),
            A=(alpha_ctx['A'] if alpha_ctx is not None else None),
            cross_pkbk_present=(bk_ctx is not None and bk_ctx['cov_pkbk_store'] is not None),
            cross_pkal_present=(alpha_ctx is not None and alpha_ctx['cov_pkalpha_eff'] is not None),
            cross_bkal_present=(alpha_ctx is not None and alpha_ctx['cov_bkalpha'] is not None),
            wedge_on=bool(pk_ctx and pk_ctx['wedge_mat'] is not None),
            wedge_type=c.get('wedge_type'),
            nsims=nsims,
            nbin=cmask.size,
            hartlap_factor=hartlap,
            percival_factor=percival,
            cov_vol_factor=cov_vol_factor,
        )

        # payload
        fdata.update({'mask': model_mask, 'data_mask': cmask, 'y': y_all[cmask], 'p': P, 'p_uncorrected': P_uncorrected, 'c': C_use, 'nsims': nsims})
        if bk_ctx is not None:
            from pybird._io_bk_trim import trim_bk_output
            trim_bk_output(c, fdata, pk_ctx['y_pk_flat'].size if pk_ctx else 0, bk_ctx)
        fd_sky.append(fdata)

    return fd_sky
