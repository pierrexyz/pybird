"""Array namespace: NumPy/SciPy or jax.numpy names (``from pybird.module import *``), chosen once at import by `pybird.config`."""
import os, sys
from pybird.config import get_jax_enabled, set_jax_enabled, get_jax_x64
global is_jax
is_jax = get_jax_enabled()

from pathlib import Path 
global path_script
path_script = Path(__file__).parent

if is_jax:
    print("jax: on")
    import jax
    from jax import vmap, disable_jit, grad, hessian, value_and_grad, jacfwd, jacrev, linearize
    from equinox import filter_jit as jit # https://docs.kidger.site/equinox/api/transformations/
    from jax import clear_caches as jax_clear_caches
    from equinox import clear_caches as eqn_clear_caches
    def clear_caches(): eqn_clear_caches(); jax_clear_caches()
    from jax.experimental.jet import jet
    from jax.lax import stop_gradient, cond, scan
    jax.config.update("jax_enable_x64", get_jax_x64())
    from jax.numpy import isnan, savez, load, array, ndarray, asarray, conj, ones, tan, log, log10, logspace, swapaxes, empty, linspace, arange, delete, where, argwhere, pi, cos, sin, log, exp, sqrt, concatenate, linalg, eye, einsum, einsum_path, zeros, sum, pad, diag, block, meshgrid, geomspace, moveaxis, ones_like, empty_like, real, zeros_like, float32, float64, dot, multiply, add, subtract, unique, hstack, isin, newaxis, ix_, transpose, interp, moveaxis, rollaxis, logical_or, atleast_1d, digitize, diff, clip, stack, printoptions, vstack, power, array_equal, heaviside, prod, inf, nan_to_num, sort, argsort, isfinite, mean, tile, ceil, floor, append, sign, nan, maximum, repeat, allclose, finfo, searchsorted, minimum, maximum, median, column_stack, broadcast_to, conjugate, arccos, ceil, tensordot, matmul, tanh
    from jax.numpy import min as npmin
    from jax.numpy import max as npmax
    from jax.numpy import e as euler_constant
    from jax.scipy.integrate import trapezoid as trapz
    from jax.numpy.fft import rfft
    from jax.numpy.linalg import slogdet, cholesky, svd, solve, inv
    from numpy.linalg import LinAlgError
    from jax.scipy.linalg import block_diag, det
    from pybird.jax_special import legendre, interp1d, dst
    from contextlib import contextmanager
    @contextmanager
    def float64_setup(): # set-up-time closed forms in float64 when jax_enable_x64 is off (float32 runs: k^-16 at k ~ 1e-3 underflows), on the CPU (GPU backends such as jax-mps have no float64); cast back with as_float
        with jax.enable_x64(True), jax.default_device(jax.devices('cpu')[0]): yield
    def as_float(x): return asarray(np.asarray(x).astype(jax.numpy.result_type(float))) # cast on the host: a float64 device array cannot reach a float32-only device
    

    def array_equal(data, none_flag):
        if isinstance(data, str):
            # Handle the case where data is a string
            return data == none_flag
        elif isinstance(data, jax.numpy.ndarray):
            # Handle the case where data is a JAX array
            return jax.numpy.array_equal(data, none_flag)
        else:
            return False

else:
    from numpy import isnan, savez, load, array, ndarray, asarray, conj, ones, tan, log, log10, logspace, swapaxes, empty, linspace, arange, delete, where, argwhere, pi, cos, sin, log, exp, sqrt, concatenate, linalg, eye, einsum, einsum_path, zeros, sum, pad, diag, block, array_equal, meshgrid, geomspace, moveaxis, ones_like, empty_like, real, zeros_like, float32, float64, dot, multiply, add, subtract, unique, hstack, isin, newaxis, ix_, transpose, interp, rollaxis, atleast_1d, digitize, diff, clip, stack, printoptions, vstack, power, array_equal, heaviside, prod, inf, nan_to_num, sort, argsort, isfinite, mean, tile, ceil, floor, append, sign, nan, maximum, repeat, allclose, finfo, searchsorted, minimum, maximum, median, column_stack, broadcast_to, conjugate, arccos, ceil, tensordot, matmul, tanh
    try:
        import numpy as np
        trapz = np.trapz
    except (ImportError, AttributeError):
        from scipy.integrate import trapezoid as trapz
    from numpy import min as npmin
    from numpy import max as npmax
    from numpy.fft import rfft
    from numpy.linalg import slogdet, cholesky, svd, solve, LinAlgError, inv
    from scipy.linalg import block_diag, det
    from scipy.special import legendre
    from scipy.interpolate import interp1d
    from scipy.fftpack import dst
    from contextlib import nullcontext as float64_setup
    def as_float(x): return x

import h5py, yaml
import numpy as np
from numpy import savetxt
from scipy.special import spherical_jn, j1, gamma, hyp2f1
from scipy.integrate import quad
from scipy.constants import c as c_light
from copy import copy, deepcopy
