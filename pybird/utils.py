import numpy as np
from itertools import permutations, combinations_with_replacement
from pathlib import Path
import os
import sysconfig


def _get_path_cache():        
    """Cache directory of the loop matrices and bispectrum operators, user_cache_dir/loop_matrices (created if missing)"""
    try:
        import platformdirs
        cache_dir = platformdirs.user_cache_dir("pybird", "pybird")
    except ImportError:
        # Fallback if platformdirs somehow not available
        import tempfile
        cache_dir = os.path.join(tempfile.gettempdir(), "pybird_cache")
    
    path = os.path.join(cache_dir, 'loop_matrices')
    # Create directory if it doesn't exist
    os.makedirs(path, exist_ok=True)
    return path

def clear_cache(days=None, dry_run=False, path=None):
    """Remove the cached bispectrum operators (Mbisp_grid_to_*.h5, rebuilt when needed) unused for more than days (all if None); returns (files, bytes)"""
    import time
    files = [f for f in Path(path or _get_path_cache()).glob('Mbisp_grid_to_*.h5') if days is None or time.time() - f.stat().st_mtime > 86400 * days] # a cache hit refreshes the mtime
    size = sum(f.stat().st_size for f in files)
    if not dry_run:
        for f in files: f.unlink()
    return files, size

def clear_cache_main(argv=None):
    """pybird-clear-cache: remove the cached bispectrum operators"""
    import argparse
    parser = argparse.ArgumentParser(description=clear_cache.__doc__)
    parser.add_argument("--days", type=float, help="Only the operators unused for more than this many days")
    parser.add_argument("--dry-run", action="store_true", help="List them without removing them")
    args = parser.parse_args(argv)
    files, size = clear_cache(args.days, args.dry_run)
    print('%s %d cached operators (%.2f GB) in %s' % ('Would remove' if args.dry_run else 'Removed', len(files), size / 1e9, _get_path_cache()))

def get_data_path(directory="emu_data"):
    """Path of the packaged data directory `directory` (in the package, the repository's data/, or share/pybird); the first candidate if none exists"""
    # Emulator data directory is now included in the package
    package_dir = Path(__file__).parent
    candidates = [
        package_dir / directory,
        package_dir.parent / "data" / directory,
        Path(sysconfig.get_path("data")) / "share" / "pybird" / directory,
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def diff_all(f, x, max_order=4, epsilon=2.e-3):
    """Derivatives of f: R^n -> R^m at x up to `max_order` (<= 4) by central finite differences, evaluations memoised.

    `epsilon`: a scalar is a relative step, max(3e-3, epsilon abs(x)); an array (n,) gives absolute steps per axis.
    Returns [f(x) (m,), Jacobian (m, n), Hessian (m, n, n), ...] up to order `max_order`.
    """

    x = np.atleast_1d(x).astype(float)
    fx = np.atleast_1d(f(x))
    m, n = fx.size, x.size
    eye = np.eye(n)

    # --- Handle epsilon: relative (scalar) or per-dimension (array) ---
    if np.isscalar(epsilon):
        eps_rel = epsilon
        eps_abs = 3.e-3 
        epsilon = np.maximum(eps_abs, eps_rel * np.abs(x)) 
    else:
        epsilon = np.broadcast_to(epsilon, x.shape)

    # Cache to store function evaluations
    cache = {}
    def d(dx):
        key = tuple((x + dx).round(12))
        if key not in cache:
            cache[key] = np.atleast_1d(f(x + dx))
        return cache[key]

    def s(*dirs):
        return np.sum(dirs, axis=0) * epsilon # step epsilon[i] along axis i

    results = [fx.copy()] # 0th-order

    if max_order >= 1:
        J = np.stack([(d(s(e)) - d(s(-e))) / (2 * epsilon[i]) for i, e in enumerate(eye)], axis=-1)
        results.append(J)

    if max_order >= 2:
        H = np.zeros((m, n, n))
        for i, j in combinations_with_replacement(range(n), 2):
            ei, ej = eye[i], eye[j]
            val = (
                d(s(ei, ej)) - d(s(ei, -ej)) - d(s(-ei, ej)) + d(s(-ei, -ej))
            ) / (4 * epsilon[i] * epsilon[j])
            H[:, i, j] = val
            if i != j: H[:, j, i] = val
        results.append(H)

    if max_order >= 3:
        T = np.zeros((m, n, n, n))
        for i, j, k in combinations_with_replacement(range(n), 3):
            ei, ej, ek = eye[i], eye[j], eye[k]
            val = (
                d(s(ei, ej, ek)) - d(s(ei, ej, -ek)) - d(s(ei, -ej, ek)) + d(s(ei, -ej, -ek))
              - d(s(-ei, ej, ek)) + d(s(-ei, ej, -ek)) + d(s(-ei, -ej, ek)) - d(s(-ei, -ej, -ek))
            ) / (8 * epsilon[i] * epsilon[j] * epsilon[k])

            for a, b, c in set(permutations((i, j, k))):
                T[:, a, b, c] = val
        results.append(T)

    if max_order >= 4:
        Q = np.zeros((m, n, n, n, n))
        for i, j, k, l in combinations_with_replacement(range(n), 4):
            ei, ej, ek, el = eye[i], eye[j], eye[k], eye[l]
            val = (
                d(s(ei, ej, ek, el)) - d(s(ei, ej, ek, -el))
              - d(s(ei, ej, -ek, el)) + d(s(ei, ej, -ek, -el))
              - d(s(ei, -ej, ek, el)) + d(s(ei, -ej, ek, -el))
              + d(s(ei, -ej, -ek, el)) - d(s(ei, -ej, -ek, -el))
              - d(s(-ei, ej, ek, el)) + d(s(-ei, ej, ek, -el))
              + d(s(-ei, ej, -ek, el)) - d(s(-ei, ej, -ek, -el))
              + d(s(-ei, -ej, ek, el)) - d(s(-ei, -ej, ek, -el))
              - d(s(-ei, -ej, -ek, el)) + d(s(-ei, -ej, -ek, -el))
                        ) / (16 * epsilon[i] * epsilon[j] * epsilon[k] * epsilon[l])

            for a, b, c, d_ in set(permutations((i, j, k, l))):
                Q[:, a, b, c, d_] = val
        results.append(Q)

    return results



def reshape_bird(array, L):
    """Split a 1D concatenated array into (f, H, DA, P11l, Pctl, Ploopl, Pstl) per sky, shapes from the birds of the likelihood `L`"""
    original_arrays = []
    idx = 0
    
    for i in range(L.nsky):
        # Get the original shapes of the arrays
        shape_P11l = L.correlator_sky[i].bird.P11l.shape
        shape_Pctl = L.correlator_sky[i].bird.Pctl.shape
        shape_Ploopl = L.correlator_sky[i].bird.Ploopl.shape
        shape_Pstl = L.correlator_sky[i].bird.Pstl.shape
        
        size_cosmo = 3 # f, H, DA
        size_P11l = np.prod(shape_P11l)  # Flattened length of P11l
        size_Pctl = np.prod(shape_Pctl)  # Flattened length of Pctl
        size_Ploopl = np.prod(shape_Ploopl)  # Flattened length of Ploopl
        size_Pstl = np.prod(shape_Pstl)  # Flattened length of Pstl

        # Reshape the 1D original array
        f, H, DA = array[idx:idx + size_cosmo]
        idx += size_cosmo
        P11l = array[idx:idx + size_P11l].reshape(shape_P11l)
        idx += size_P11l
        Pctl = array[idx:idx + size_Pctl].reshape(shape_Pctl)
        idx += size_Pctl
        Ploopl = array[idx:idx + size_Ploopl].reshape(shape_Ploopl)
        idx += size_Ploopl
        Pstl = array[idx:idx + size_Pstl].reshape(shape_Pstl)
        idx += size_Pstl
        
        # Store the reshaped arrays
        original_arrays.append((f, H, DA, P11l, Pctl, Ploopl, Pstl))
    
    return original_arrays


def gauss_lobatto(n):
    """Gauss–Lobatto nodes and weights on [-1, 1] (superseded by the definition below)"""
    if n < 2:
        raise ValueError("Gauss-Lobatto rule requires at least 2 nodes")

    

    # Endpoints are always -1 and 1
    x = zeros(n)
    x[0], x[-1] = -1.0, 1.0

    # Interior nodes are the roots of the derivative of P_{n-1}(x)
    if n > 2:
        Pn1 = legendre(n - 1)
        dPn1 = polyder(Pn1)
        x[1:-1] = legroots(dPn1)

    # Compute weights
    w = zeros(n)
    w[0] = w[-1] = 2 / (n * (n - 1))
    for i in range(1, n - 1):
        xi = x[i]
        L = legval(xi, Pn1)
        w[i] = 2 / (n * (n - 1) * (L ** 2))

    return x, w

def gauss_lobatto(n):
    """Gauss–Lobatto nodes and weights on [-1, 1], n >= 2 points (endpoints included)"""
    if n < 2:
        raise ValueError("Need at least 2 points")
        
    from numpy import array, concatenate
    from numpy.polynomial.legendre import Legendre

    # Interior nodes: roots of the derivative of P_{n-1}(x)
    Pn1 = Legendre.basis(n - 1)
    dPn1 = Pn1.deriv()
    x = concatenate(([-1.], dPn1.roots(), [1.]))

    w = array([2 / (n * (n - 1) * Pn1(xi)**2) for xi in x])
    
    return x, w

def gauss_lobatto_interval(n, a=-1., b=1.):
    """Gauss–Lobatto nodes and weights on [a, b]"""
    xhat, what = gauss_lobatto(n)
    x = 0.5*(b - a)*xhat + 0.5*(a + b)
    w = 0.5*(b - a)*what
    return x, w

from numpy.polynomial.legendre import leggauss

def gauss_legendre_interval(n, a=-1., b=1.):
    """Gauss–Legendre nodes and weights on [a, b]"""
    xhat, what = leggauss(n)          # nodes/weights on [-1,1]
    x = 0.5*(b-a)*xhat + 0.5*(a+b)
    w = 0.5*(b-a)*what
    return x, w



from numpy.polynomial.legendre import Legendre

def wedge_rotation_matrix(mu_edges=[0, 0.5, 1.], ells=(0, 2), normalize=True):
    """Matrix A (n_wedge, n_ell) from multipoles to mu wedges, w_i = sum_l A_il P_l(k).

    A_il is the integral of L_l(mu) over [mu_i, mu_i+1] (strictly increasing `mu_edges` in [-1, 1]),
    divided by the wedge width if `normalize` (mu average).
    """
    mu_edges = np.asarray(mu_edges, dtype=float)
    if mu_edges.ndim != 1 or mu_edges.size < 2:
        raise ValueError("mu_edges must be a 1D array with length >= 2.")
    if not np.all(np.diff(mu_edges) > 0):
        raise ValueError("mu_edges must be strictly increasing.")
    if np.any(mu_edges < -1.0) or np.any(mu_edges > 1.0):
        raise ValueError("mu_edges must lie within [-1, 1].")

    ells = tuple(int(l) for l in ells)
    if any(l < 0 for l in ells):
        raise ValueError("All ells must be non-negative integers.")

    n_wedge = mu_edges.size - 1
    n_ell = len(ells)
    A = np.zeros((n_wedge, n_ell), dtype=float)

    for j, ell in enumerate(ells):
        # Legendre polynomial L_ell(μ) and its antiderivative
        L = Legendre.basis(ell)
        F = L.integ()  # antiderivative in Legendre basis
        for i in range(n_wedge):
            a, b = mu_edges[i], mu_edges[i + 1]
            val = F(b) - F(a)  # ∫_a^b L_ell(μ) dμ
            if normalize:
                val /= (b - a)
            A[i, j] = val

    return A
