"""Select Bk theory output bins without changing the data/covariance indexing."""
import numpy as np
from pybird.module import array


def _window(config, formatted):
    """The Bk window of formatted, as a dictionary (bk_survey_mask) or separate arrays (bk_survey_mask_arr_k, _arr_p, _mat_kp); None without a window."""
    if not config.get('with_bk_survey_mask'):
        return None
    if formatted.get('bk_survey_mask') is not None:
        return formatted['bk_survey_mask']
    if formatted.get('bk_survey_mask_mat_kp') is not None:
        return {key: formatted.get('bk_survey_mask_' + key)
                for key in ('arr_k', 'arr_p', 'mat_kp')}
    return None


def trim_bk_output(config, formatted, pk_size, bk_context):
    """Restrict the Bk theory output to the union of the bins kept by the cuts of every multipole (formatted['bk_model_indices']) and remap the theory masks onto it.

    Data arrays, covariance masks and plotting indices keep their original coordinates; the internal grids and the window input grids are untouched. Skipped when
    writing fake data (predictions needed on the full grid) and for legacy windows whose rows do not map one-to-one onto the measured triangles.
    """
    if not config.get('with_bk_output_trim', True) or config.get('write', {}).get('fake', False):
        return
    window = _window(config, formatted)
    if window is not None:
        grid = formatted.get('k123')
        if grid is None:
            grid = formatted['k12']
        # Some legacy files contain radial windows, without a one-to-one
        # correspondence between their rows and the measured triangles.
        # Keep their existing output path rather than guessing that mapping.
        nrows = len(window['rows']) if 'rows' in window else np.shape(window['mat_kp'])[-2] # Legendre windows select their rows by index (lazy matrix)
        window_grid = np.asarray(window.get('arr_k'))
        diagonal_radial = (np.shape(grid)[0] == 2 and window_grid.ndim == 1
                           and np.array_equal(grid[0], grid[1])
                           and np.array_equal(window_grid, grid[0]))
        if (np.ndim(window['mat_kp']) not in (0, 4) or nrows != bk_context['M0']
                or (window_grid.shape != np.shape(grid) and not diagonal_radial)):
            return
    masks = [np.asarray(mask, dtype=int) for mask in bk_context['bmask_arr']]
    rows = np.unique(np.concatenate(masks))
    n = bk_context['M0']
    if len(rows) == n:
        return
    model_masks = [np.searchsorted(rows, mask) for mask in masks]
    formatted['bk_model_indices'] = rows
    formatted['bk_model_mask_arr'] = model_masks
    pk_mask = np.asarray(formatted['mask'])
    pk_mask = pk_mask[pk_mask < pk_size]
    formatted['mask'] = np.concatenate([
        pk_mask,
        *[pk_size + i*len(rows) + mask for i, mask in enumerate(model_masks)],
    ])


def configure_bk_output(config, formatted, correlator_config):
    """Pass the output selection of trim_bk_output to the Correlator config: k123/k12 (and their _eff) and the window rows restricted to the kept bins, the bin width
    inferred from the original grid when needed; window input columns unchanged."""
    rows = formatted.get('bk_model_indices')
    if rows is None:
        return
    grid_key = 'k12' if formatted.get('k123') is None else 'k123'
    grid = np.asarray(formatted[grid_key])
    effective = formatted.get(grid_key + '_eff')
    window = _window(config, formatted)
    # Match the projection's inference on the original grid, before its last
    # two bins can change (or collapse to a single bin) under the cuts.
    needs_geometry = (config.get('with_bk_binning') and window is None) or effective is None
    binning = correlator_config.get('bk_binning')
    if needs_geometry and correlator_config.get('bk_binsize') is None and not {'binsize', 'edges'} & set(binning or {}):
        if grid.shape[-1] < 2 or grid[0, -1] <= grid[0, -2]:
            raise ValueError('Specify bk_binsize: cannot infer a positive width from the original Bk grid.')
        if binning is None: correlator_config['bk_binsize'] = float(grid[0, -1] - grid[0, -2])
        else: correlator_config['bk_binning'] = {**binning, 'binsize': float(grid[0, -1] - grid[0, -2])}
    for key in ('k123', 'k123_eff', 'k12', 'k12_eff'):
        if formatted.get(key) is not None:
            correlator_config[key] = array(np.asarray(formatted[key])[:, rows])
    if window is not None:
        if 'rows' in window: # Legendre window: row indices into its (lazy) matrix
            if len(window['rows']) != grid.shape[-1]: raise ValueError('Bk window output rows must match the original Bk output grid.')
            from pybird._bk_window import select_window
            selected = select_window(window, rows)
        else:
            matrix = np.asarray(window['mat_kp'])
            if matrix.ndim != 4 or matrix.shape[-2] != grid.shape[-1]:
                raise ValueError('Bk window output rows must match the original Bk output grid.')
            selected = dict(window)
            selected['mat_kp'] = matrix[:, :, rows, :]
            if window.get('arr_k') is not None:
                selected['arr_k'] = np.asarray(window['arr_k'])[..., rows]
        if 'bk_survey_mask' in formatted:
            correlator_config['bk_survey_mask'] = selected
        else:
            correlator_config.update({'bk_survey_mask_' + key: selected[key]
                                      for key in ('arr_k', 'arr_p', 'mat_kp')})


def expand_bk_output(formatted, values):
    """Restore original plotting/ASCII positions; uncomputed bins contain NaN."""
    values = np.asarray(values)
    rows = formatted.get('bk_model_indices')
    if rows is None:
        return values
    expanded = np.full((values.shape[0], formatted['bk_data'].shape[1]), np.nan,
                       dtype=np.result_type(values.dtype, float))
    expanded[:, rows] = values
    return expanded
