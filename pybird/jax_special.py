from jax.numpy import swapaxes, moveaxis, transpose, ones_like, zeros, asarray, where, arange, flip
from jax.scipy.fft import dct, idct
from interpax import Interpolator1D
from fftlog.jax_special import NotAKnot # scipy's not-a-knot cubic spline (fftlog-lss >= 0.1.4)
from jax import vmap

"""
JAX-compatible special functions
Syntax chosen such as it matches scipy
"""

def dst(x, type=2, norm='ortho'):
    """JAX DST of types 2 and 3 of a 1D array, through the DCT-II and its inverse (scipy-like arguments)."""
    x = asarray(x)
    n = x.shape[0]
    if type == 2:
        # Make alternating sign copy and DCT-II, then flip
        signs = where(arange(n) % 2 == 0, 1.0, -1.0)
        dct_result = dct(x * signs, type=2, norm=norm)
        return flip(dct_result)
    elif type == 3:
        # DST-III via IDCT-II on reversed input, then alternate signs
        dct_result = idct(flip(x), type=2, norm=norm)
        signs = where(arange(n) % 2 == 0, 1.0, -1.0)
        return dct_result * signs
    else:
        raise ValueError("Only DST types 2 and 3 implemented.")
    

def legendre(n): 
    """Legendre polynomial of order n <= 8 as a function of x, as ``scipy.special.legendre(n)``."""
    match n:
        case 0: return lambda x: ones_like(x) 
        case 1: return lambda x: x
        case 2: return lambda x: (-1 + 3*x**2)/2.
        case 3: return lambda x: (-3*x + 5*x**3)/2.
        case 4: return lambda x: (3 - 30*x**2 + 35*x**4)/8.
        case 5: return lambda x: (15*x - 70*x**3 + 63*x**5)/8.
        case 6: return lambda x: (-5 + 105*x**2 - 315*x**4 + 231*x**6)/16.
        case 7: return lambda x: (-35*x + 315*x**3 - 693*x**5 + 429*x**7)/16.
        case 8: return lambda x: (35 - 1260*x**2 + 6930*x**4 - 12012*x**6 + 6435*x**8)/128.
        case _: raise Exception('Legendre of order >= %s not implemented' % n)



class Interpolator1D_:
    """Preserve the user's data axis (``interp_axis``). Vectorised over ND ``new_x``.

    Backend expects k on axis 0 and takes 1D queries only.
    We vmap over all batch axes of `new_x` (everything except its last axis).
    The whole `new_x` block is inserted at `interp_axis` in the final tensor.
    Output shape = f.shape[:axis] + new_x.shape + f.shape[axis+1:].
    """
    def __init__(self, backend_I1D, *, values_shape, interp_axis):
        self.I1D = backend_I1D
        self.values_shape = tuple(values_shape)
        self.axis_norm = interp_axis if interp_axis >= 0 else len(values_shape) + interp_axis

    def __call__(self, new_x):
        # Always treat the last axis of new_x as the sampling axis.
        if new_x.ndim == 1:
            # Backend returns sample axis at position 0 in its output block; place it at interp_axis.
            y = self.I1D(new_x)  # shape: (S', *vals_wo_axis)
            # Build permutation to: vals_prefix, S', vals_suffix
            R = len(self.values_shape)
            A = 0
            vals_prefix = list(range(A + 1, A + 1 + self.axis_norm))       # [1 .. axis_norm]
            vals_suffix = list(range(A + 1 + self.axis_norm, A + 1 + (R - 1)))
            perm = vals_prefix + [A] + vals_suffix
            return transpose(y, perm)

        # ND path: move sample axis to end (no-op; we define it as last), vmap over batch dims.
        x_last = new_x                                 # (*batch, S)
        batch_nd = x_last.ndim - 1
        fcall = self.I1D
        for _ in range(batch_nd):
            fcall = vmap(fcall, in_axes=0, out_axes=0)

        y = fcall(x_last)                              # (*batch, S', *vals_wo_axis)

        # Reorder to: vals_prefix, *batch, S', vals_suffix
        R = len(self.values_shape)
        A = batch_nd
        vals_prefix = list(range(A + 1, A + 1 + self.axis_norm))
        vals_suffix = list(range(A + 1 + self.axis_norm, A + 1 + (R - 1)))
        perm = vals_prefix + list(range(0, A)) + [A] + vals_suffix
        return transpose(y, perm)


def interp1d(x, f, *, axis=0, kind='linear', bounds_error=False, fill_value='extrapolate'):
    """JAX 1D interpolator of ``f`` along ``axis`` on knots ``x``, with SciPy-like flags. Preserves the input layout.

    ``kind='cubic'``: scipy's not-a-knot spline (``fftlog.jax_special.NotAKnot``); other kinds: interpax. Unlike scipy, the
    default extrapolates (``fill_value='extrapolate'``); a number fills both sides; ``bounds_error=True`` returns NaN outside (no error).
    Final shape: f.shape[:axis] + new_x.shape + f.shape[axis+1:].
    """
    # Map SciPy-like flags → backend extrap
    if bounds_error:
        extrap = False
    else:
        if fill_value == 'extrapolate':
            extrap = True
        elif isinstance(fill_value, (int, float)):
            extrap = (fill_value, fill_value)
        else:
            raise ValueError(f"Unsupported fill_value: {fill_value!r}")

    values_shape = tuple(f.shape)
    axis_norm = axis if axis >= 0 else f.ndim + axis

    # Backend wants k on axis 0; do NOT pass `axis=` into Interpolator1D (avoids approx_df() clash).
    f_front = moveaxis(f, axis_norm, 0)
    if len(x) != f_front.shape[0]:
        raise ValueError(
            f"len(x)={len(x)} must equal f.shape[axis]={values_shape[axis_norm]} "
            f"(f.shape={values_shape}, axis={axis})"
        )

    backend = NotAKnot(x, f_front, extrap) if kind == 'cubic' else Interpolator1D(x, f_front, method=kind, extrap=extrap) # scipy's 'cubic' is the not-a-knot spline (interpax 'cubic2' is natural, 'cubic' local C1)
    return Interpolator1D_(backend, values_shape=values_shape, interp_axis=axis)
