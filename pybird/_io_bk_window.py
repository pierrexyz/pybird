"""Pre-binned Legendre Bk windows in the main data file and the matching measurement rows.

The bBk/survey_mask group holds arr_k (3, Nk, ascending sides), arr_p (3, Np, labelled sides), input_multipoles / output_multipoles ((N, 2) pairs (l, mu_i)),
and mat_kp (No, Ni, Nk, Np), all weights included (integration, normalisation and bin averaging), or the path of an HDF5 file holding it (relative to the
data file), read lazily (pybird._bk_window). TripoSH windows are formatted in _io_format.
"""
import numpy as np

from pybird._io_format import _resolve_bk_scalar_cut
from pybird._bk_window import legendre_modes, legendre_window, select_window


def format_bk_windows(config, data, verbose=True):
    """Return shallow data views restricted to the stored window's coverage (rows within the cuts and the window's output bins), with the window outputs
    selected in the order of the requested bk_multipole. Selection never changes the source data, and the matrix is not read."""
    if not config.get('with_bk_survey_mask') or config.get('with_bk_tripoSH') or config.get('bk_basis') == 'tripoSH': return data
    result = dict(data)
    requested = legendre_modes(config.get('bk_multipole') or [{'l': 0, 'mu_i': 1}])
    for sky, cuts in config['sky'].items():
        original = data[sky]
        bk = original['bBk']
        if 'input_multipoles' not in bk.get('survey_mask', {}): continue # legacy radial windows without mode labels are left unchanged
        window = legendre_window(bk['survey_mask'], base=config.get('data_path'))
        kin, kout = window['arr_p'], window['arr_k']
        for name, grid in [('arr_k', kout), ('arr_p', kin)]:
            if grid is None or grid.ndim != 2 or grid.shape[0] != 3 or not grid.shape[1] or not np.isfinite(grid).all() or np.any(grid <= 0):
                raise ValueError(f'Window {name} must be finite positive (3,N) triangles.')
        if np.any(np.diff(kout, axis=0) < 0): raise ValueError('Window output sides must follow k1 <= k2 <= k3.')
        missing = [m for m in requested if m not in window['output_multipoles']]
        if missing: raise ValueError(f'[{sky}] The Bk window does not produce the requested multipoles {missing}.')
        outputs = [window['output_multipoles'].index(m) for m in requested]
        centres = np.asarray(bk['k123'])
        # Integer-like bin centres have stable keys despite decimal file roundoff.
        keys = [tuple(k) for k in np.round(kout.T, 12)]
        if len(set(keys)) != len(keys): raise ValueError('Duplicate output triangles in window.')
        lookup = dict(zip(keys, range(len(keys))))
        kmin = _resolve_bk_scalar_cut(cuts.get('min_bk'), config.get('kmin_bk', -np.inf))
        kmax = _resolve_bk_scalar_cut(cuts.get('max_bk'), config.get('kmax_bk', np.inf))
        in_cut = np.all((centres >= kmin) & (centres <= kmax), axis=0)
        rows = [i for i, k in enumerate(np.round(centres.T, 12)) if in_cut[i] and tuple(k) in lookup]
        if not rows: raise ValueError(f'[{sky}] No measured triangles within the cuts and window coverage.')
        window = select_window(window, [lookup[tuple(k)] for k in np.round(centres[:, rows].T, 12)], outputs)
        window['arr_k'] = centres[:, rows]

        n = centres.shape[1]
        subset = dict(bk)
        for name, value in bk.items():
            if name in ('k123', 'k123_eff') and value is not None:
                subset[name] = np.asarray(value)[:, rows]
            elif isinstance(value, np.ndarray) and value.shape == (n,):
                subset[name] = value[rows]
        # The canonical schema can also retain an explicit multipoles dictionary.
        if isinstance(bk.get('multipoles'), dict):
            subset['multipoles'] = {name: np.asarray(v)[rows] for name, v in bk['multipoles'].items()}
        covariance = dict(original['cov'])
        cov = covariance['cov_bk']
        if cov.shape[0] % n: raise ValueError('Bk covariance does not match the measured triangle count.')
        idx = np.concatenate([np.asarray(rows) + i*n for i in range(cov.shape[0] // n)])
        covariance['cov_bk'] = cov[np.ix_(idx, idx)]
        if 'cov_pkbk' in covariance: covariance['cov_pkbk'] = covariance['cov_pkbk'][:, idx]
        subset['survey_mask'] = window
        result[sky] = {**original, 'bBk': subset, 'cov': covariance}
        if verbose:
            print(f'[{sky}] Bk window: {len(rows)}/{int(in_cut.sum())} cut triangles covered; {len(window["input_multipoles"])} input multipoles at '
                  f'{kin.shape[1]} labelled triangles, {len(outputs)} outputs (already binned).')
    return result
