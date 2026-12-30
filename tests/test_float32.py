"""Float32 support and backend consistency (accuracy in units of sigma)."""
import numpy as np
import pytest


def test_nnlo_quadrupoles_relabelled_legs():
    """B NNLO quadrupoles: Q2 = Q3 at k2 = k3 and Q1 = Q2 at k1 = k2, per template row (Q1, Q2 were zero placeholders, which broke both)"""
    from pybird.bk_functions import getBnnlo1_l2mu1, getBnnlo1_l2mu2, getBnnlo1_l2mu3, getBnnlo2_l2mu1, getBnnlo2_l2mu2, getBnnlo2_l2mu3
    a, b = np.array([0.02, 0.05, 0.1, 0.03]), np.array([0.07, 0.11, 0.13, 0.15]) # k1 <= k2 = k3 = b, and k1 = k2 = a <= k3 = b
    P = lambda k: k**-1.3 * (1 + 0.3 * np.sin(30 * k))
    for mu1, mu2, mu3 in [(getBnnlo1_l2mu1, getBnnlo1_l2mu2, getBnnlo1_l2mu3), (getBnnlo2_l2mu1, getBnnlo2_l2mu2, getBnnlo2_l2mu3)]:
        Q = lambda f, k1, k2, k3: np.asarray(f(k1, k2, k3, P, kr=0.25))
        q2, q3 = Q(mu2, a, b, b), Q(mu3, a, b, b)
        assert np.abs(q2 - q3).max() <= 1e-12 * np.abs(q3).max()
        q1, q2 = Q(mu1, a, a, b), Q(mu2, a, a, b)
        assert np.abs(q1 - q2).max() <= 1e-12 * np.abs(q2).max() and np.abs(q1).max() > 0


@pytest.mark.jax
def test_jax_cubic_interpolation_is_scipy_not_a_knot():
    """pybird.jax_special.interp1d(kind='cubic') is scipy's not-a-knot spline (interpax 'cubic2' is natural, 'cubic' local C1): NumPy and JAX templates then agree"""
    pytest.importorskip('jax')
    import jax; jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from scipy.interpolate import interp1d as sp_interp1d
    from pybird.jax_special import interp1d
    x = np.geomspace(1e-3, 0.3, 40); f = np.stack([np.sin(30 * x) * x**-1.5, np.cos(7 * x)]); xq = np.linspace(5e-4, 0.35, 300)
    for fill in ['extrapolate', 0.]:
        ref = sp_interp1d(x, f, axis=-1, kind='cubic', bounds_error=False, fill_value=fill)(xq)
        out = np.asarray(interp1d(jnp.asarray(x), jnp.asarray(f), axis=-1, kind='cubic', bounds_error=False, fill_value=fill)(jnp.asarray(xq)))
        assert np.abs(out - ref).max() <= 1e-12 * np.abs(ref).max()


@pytest.mark.jax
def test_fftlog_jax_cubic_interpolation_is_scipy_not_a_knot():
    """fftlog's FFTLog.Coef(extrap='padding') interpolates with kind='cubic': its JAX backend must be scipy's spline (fftlog-lss >= 0.1.4), or the IR resummation differs by up to 2e-1 between backends"""
    pytest.importorskip('jax')
    import jax; jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from scipy.interpolate import interp1d as sp_interp1d
    from fftlog.jax_special import interp1d
    x = np.geomspace(1e-3, 0.3, 40); f = np.sin(30 * x) * x**-1.5; xq = np.linspace(5e-4, 0.35, 300)
    ref = sp_interp1d(x, f, kind='cubic', bounds_error=False, fill_value=0.)(xq)
    out = np.asarray(interp1d(jnp.asarray(x), jnp.asarray(f), axis=-1, kind='cubic', bounds_error=False, fill_value=0.)(jnp.asarray(xq)))
    assert np.abs(out - ref).max() <= 1e-12 * np.abs(ref).max()


@pytest.mark.jax
@pytest.mark.slow
def test_float32_against_numpy_float64(run_check):
    """JAX float32 against NumPy float64 on P0 + P2 + B0 + Q3 with aniso resummation, AP and B NNLO: get() and every getmarg() template (jax_checks/float32.py)"""
    run_check('float32', timeout=900)


@pytest.mark.jax
@pytest.mark.slow
def test_float32_tadpole_table(run_check):
    """The B321_I tadpole table under float32 equals NumPy float64 to 1e-5 per multipole (jax_checks/tadpole_float32.py)"""
    run_check('tadpole_float32', timeout=900)
