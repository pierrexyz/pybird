"""Legendre bispectrum windows (binned 6D mixing matrices), shared by I/O, Correlator and bk_Projection.

A window is a dictionary: arr_k (3, Nk) output bin centres (ascending sides), arr_p (3, Np) labelled input triangles, input_multipoles (B0, Q1, Q2, Q3 on the
labelled legs of arr_p, as {'l', 'mu_i'}) and output_multipoles (on the legs of arr_k), and mat_kp (No, Ni, Nk, Np), all weights included:
B_out[o, k] = sum_{i, p} mat_kp[o, i, k, p] B_in[i](arr_p[:, p]). mat_kp is an array or the path of an HDF5 file with a dataset 'mat_kp', read lazily by row
chunks (the matrix can be larger than memory); 'outputs' and 'rows' index its first and third axes (default: all).
"""
import hashlib
import os

import numpy as np

DATASET = 'mat_kp'


def legendre_modes(values):
    """[{'l', 'mu_i'}] from dictionaries or (l, mu_i) pairs; l = 0 (mu_i = 1) or 2 (mu_i = 1, 2, 3), unique."""
    pairs = [(int(m['l']), int(m.get('mu_i', 1))) if isinstance(m, dict) else tuple(int(v) for v in m) for m in values]
    if not pairs or len(set(pairs)) != len(pairs) or any(p not in ((0, 1), (2, 1), (2, 2), (2, 3)) for p in pairs):
        raise ValueError(f'Bk window modes must be unique Legendre components (l, mu_i) in (0, 1), (2, 1), (2, 2), (2, 3), not {pairs}.')
    return [{'l': l, 'mu_i': mu} for l, mu in pairs]


def stored_shape(window):
    """Shape (No, Ni, Nk, Np) of the stored matrix (array or file)."""
    if isinstance(window['mat_kp'], str):
        import h5py
        with h5py.File(window['mat_kp'], 'r') as f: return tuple(f[DATASET].shape)
    return np.shape(window['mat_kp'])


def legendre_window(window, base=None, output_multipoles=None):
    """Normalised Legendre window: modes as dictionaries, the matrix path made absolute (relative to base), 'outputs' and 'rows' indices, shapes checked."""
    w = dict(window)
    if w.setdefault('basis', 'legendre') != 'legendre': raise ValueError("Triangle-space Bk windows are Legendre windows (basis 'legendre'); SH windows are no longer supported.")
    if not w.setdefault('binned', True): raise ValueError('Bispectrum windows must include output binning.')
    if isinstance(w['mat_kp'], bytes): w['mat_kp'] = w['mat_kp'].decode()
    if isinstance(w['mat_kp'], str) and base is not None and not os.path.isabs(w['mat_kp']): w['mat_kp'] = os.path.normpath(os.path.join(base, w['mat_kp']))
    if isinstance(w['mat_kp'], str) and not os.path.isfile(w['mat_kp']): raise FileNotFoundError(f"Bk window matrix {w['mat_kp']} not found.")
    No, Ni, Nk, Np = shape = stored_shape(w)
    if len(shape) != 4: raise ValueError('Bk window mat_kp must have shape (No, Ni, Nk, Np).')
    w['input_multipoles'] = legendre_modes(w['input_multipoles']) if w.get('input_multipoles') is not None else ([{'l': 0, 'mu_i': 1}] if Ni == 1 else legendre_modes([(0, 1), (2, 1), (2, 2), (2, 3)]))
    if w.get('output_multipoles') is None: w['output_multipoles'] = output_multipoles
    if w['output_multipoles'] is None: raise ValueError('Bk window output_multipoles are required.')
    w['output_multipoles'] = legendre_modes(w['output_multipoles'])
    w['outputs'] = np.arange(No) if w.get('outputs') is None else np.asarray(w['outputs'], dtype=int)
    w['rows'] = np.arange(Nk) if w.get('rows') is None else np.asarray(w['rows'], dtype=int)
    w['arr_p'] = np.asarray(w['arr_p'], dtype=float)
    if w.get('arr_k') is not None: w['arr_k'] = np.asarray(w['arr_k'], dtype=float)
    if len(w['input_multipoles']) != Ni or len(w['output_multipoles']) != len(w['outputs']):
        raise ValueError('Bk window mode lists must match the matrix axes (No, Ni).')
    if w['arr_p'].shape != (3, Np) or (w.get('arr_k') is not None and w['arr_k'].shape != (3, len(w['rows']))):
        raise ValueError('Bk window triangles must be arr_k (3, Nk) and arr_p (3, Np), matching the matrix.')
    if w['outputs'].max() >= No or w['rows'].max() >= Nk: raise ValueError('Bk window output or row index beyond the stored matrix.')
    return w


def select_window(window, rows=None, outputs=None):
    """Window restricted to output bins rows (positions in arr_k) and output multipoles outputs (positions in output_multipoles); the matrix is not read."""
    w = dict(window)
    if rows is not None:
        w['rows'] = np.asarray(w['rows'])[rows]
        if w.get('arr_k') is not None: w['arr_k'] = np.asarray(w['arr_k'])[:, rows]
    if outputs is not None: w['outputs'], w['output_multipoles'] = np.asarray(w['outputs'])[outputs], [w['output_multipoles'][i] for i in outputs]
    return w


def read_window(window, columns=None, chunk=256):
    """Yield (positions in arr_k, matrix block (len(outputs), Ni, n, Ncolumns)) by contiguous chunks of the stored rows (any order of 'rows')."""
    rows, outputs = np.asarray(window['rows']), np.asarray(window['outputs'])
    columns = slice(None) if columns is None else np.asarray(columns)
    order = np.argsort(rows, kind='stable')
    f = None
    if isinstance(window['mat_kp'], str):
        import h5py
        f = h5py.File(window['mat_kp'], 'r'); M = f[DATASET]
    else: M = window['mat_kp']
    try:
        for start in range(0, len(order), chunk):
            pos = order[start:start + chunk]; lo, hi = rows[pos[0]], rows[pos[-1]] + 1
            block = np.asarray(M[:, :, lo:hi, :]) # contiguous stored rows (h5py reads slices fast)
            yield pos, block[outputs][:, :, rows[pos] - lo][..., columns]
    finally:
        if f is not None: f.close()


def window_digest(digest, window):
    """Feed the matrix identity to a cache digest: an array's bytes, or for a file the window's 'sha256' (from the data file), the dataset's 'sha256' attribute
    (write_window_matrix), or else its bytes, hashed at every call (slow for large matrices)."""
    if isinstance(window['mat_kp'], str) and window.get('sha256') is not None:
        digest.update(str(stored_shape(window)).encode() + str(window['sha256']).encode()); return
    if not isinstance(window['mat_kp'], str):
        m = np.ascontiguousarray(np.asarray(window['mat_kp'])); digest.update(str(m.shape).encode() + m.dtype.str.encode() + m.tobytes()); return
    import h5py
    with h5py.File(window['mat_kp'], 'r') as f:
        d = f[DATASET]; checksum = d.attrs.get('sha256')
        shape = d.shape
    if checksum is None: checksum = matrix_sha256(window['mat_kp'])
    digest.update(str(shape).encode() + (checksum.decode() if isinstance(checksum, bytes) else str(checksum)).encode())


def matrix_sha256(path):
    """sha256 of a window matrix file's dataset, in the order of write_window_matrix (row chunks of 128)."""
    import h5py
    h = hashlib.sha256()
    with h5py.File(path, 'r') as f:
        d = f[DATASET]
        for i in range(0, d.shape[2], 128): h.update(np.ascontiguousarray(np.asarray(d[:, :, i:i + 128, :], dtype='f8')).tobytes())
    return h.hexdigest()


def write_window_matrix(path, mat_kp, **attrs):
    """Write a (large) window matrix to its own HDF5 file, chunked by rows, with its sha256 (the cache key read by window_digest)."""
    import h5py
    h = hashlib.sha256()
    with h5py.File(path, 'w') as f:
        d = f.create_dataset(DATASET, mat_kp.shape, dtype='f8', chunks=(1, 1, min(mat_kp.shape[2], 128), mat_kp.shape[3]))
        for i in range(0, mat_kp.shape[2], 128):
            block = np.ascontiguousarray(np.asarray(mat_kp[:, :, i:i + 128, :], dtype='f8')); d[:, :, i:i + 128, :] = block; h.update(block.tobytes())
        d.attrs['sha256'] = h.hexdigest()
        for k, v in attrs.items(): f.attrs[k] = v
