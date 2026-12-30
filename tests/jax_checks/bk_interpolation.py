"""Bispectrum interpolation under JAX: the 2D pair spline against SciPy's not-a-knot spline, the chunked boundary gradients against the direct ones, and the
per-multipole Legendre/SH splines against the full spline followed by selection; values, vmap, JVPs, gradients and Hessians, jitted. Run by tests/test_bk_grid.py."""
import numpy as np
from pybird.config import set_jax_enabled
set_jax_enabled(True)

import jax
import jax.numpy as jnp
from pybird.bk_ap import _boundary_gradient, _finite_gradient
from pybird.bk_common import bk_Common, AP_MULTIPOLES, restore_legendre_symmetries
from pybird.bk_harmonics import SH_MULTIPOLES, sh_permutation_matrix


def compare_derivatives(old, new, parameters):
    direction = jnp.ones_like(parameters)*.013
    for transform in [lambda fn: fn,
                      lambda fn: lambda p: jax.vmap(fn)(jnp.stack([p, p*1.001])),
                      lambda fn: lambda p: jax.jvp(fn, (p,), (direction,))[1],
                      lambda fn: jax.grad(lambda p: jnp.sum(fn(p))),
                      lambda fn: jax.hessian(lambda p: jnp.sum(fn(p)))]:
        expected = jax.jit(transform(old))(parameters)
        actual = jax.jit(transform(new))(parameters)
        np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=2e-8)


def check_fallback():
    # Empty, short, exact-block and padded grids, including all-bad grids.
    for n in [0, 3, 8, 19]:
        k = jnp.stack([jnp.linspace(.02, .04, n), jnp.linspace(.04, .06, n), jnp.linspace(.06, .08, n)])
        for mask in ['none', 'sparse', 'all']:
            bad = jnp.array(np.zeros(n, bool) if mask == 'none' else
                            np.ones(n, bool) if mask == 'all' else np.arange(n) % 7 == 0)
            def evaluate(p, chunked):
                query = k/p[1]
                def fn(q):
                    # Extra template axes, including one-sided physical stencils.
                    return p[0]*jnp.arange(1, 13).reshape(2, 2, 3, 1)*(1+jnp.sum(q**3, axis=0))
                grad = jnp.broadcast_to(p[0]*p[1], (3, 2, 2, 3, n))
                if chunked:
                    return _boundary_gradient(fn, query, bad, grad, chunk_size=8)
                return jnp.where(bad, _finite_gradient(fn, query), grad)
            compare_derivatives(lambda p: evaluate(p, False), lambda p: evaluate(p, True), jnp.array([1.1, .97]))
    print('Boundary chunks: values, JVPs, reverse gradients and Hessians agree', flush=True)


def check_sectors():
    for basis in ['legendre', 'sh']:
        co = bk_Common(with_bk=True, with_bk_ap=True, bk_basis=basis,
                       bk_multipole=AP_MULTIPOLES, sh_multipole=SH_MULTIPOLES,
                       bk_kmin=.01, bk_kmax=.13, bk_dk=.03)
        modes = AP_MULTIPOLES if basis == 'legendre' else SH_MULTIPOLES
        for k in [co._k123, co._k123_low]:
            values = jnp.stack([(i+1)*(1+k[0]+k[1]**2+k[2]**3) for i in range(8)]).reshape(4, 2, -1)
            for requested in [[0], [3], [3, 0]]:
                outputs = [modes[i] for i in requested]
                query = jnp.array([[.08, .06], [.04, .07], [.06, .10]])
                def evaluate(p, selected):
                    v = values*p[0]
                    q = query/p[1]
                    if selected:
                        return getattr(co, 'get_spline_3d_' + basis)(v, output_multipoles=outputs)(q)
                    raw = co.get_spline_3d(v)
                    if basis == 'legendre':
                        return restore_legendre_symmetries(raw, modes, outputs)(q)
                    return jnp.einsum('abk,b...k->a...k', sh_permutation_matrix(q), raw(jnp.sort(q, axis=0)))[jnp.array(requested)]
                compare_derivatives(lambda p: evaluate(p, False), lambda p: evaluate(p, True), jnp.array([1.1, .97]))
    print('Legendre/SH interpolation: values, JVPs, reverse gradients and Hessians agree', flush=True)


def check_pair_spline():
    """The JAX 2D spline is the not-a-knot spline of the mirrored (k1, k2) square, with each multipole's own value on the diagonal"""
    from pybird.bk_common import grid_spline
    common = bk_Common(with_bk=True, with_bk_tripoSH=True, k12_cen=np.array([[.05], [.06]]), bk_kmin=.01, bk_kmax=.11)
    k1, k2 = np.asarray(common._k12)
    values = np.stack([np.sin(40.*k1) + k2, np.cos(30.*k2)*k1])
    n, (i, j) = common.n_k12, common.k12_triu
    full = np.zeros((2, n, n)); full[:, j, i] = values[::-1]; full[:, i, j] = values
    query = np.random.default_rng(3).uniform(.01, .11, (2, 200))
    expected = grid_spline((np.asarray(common.k12_nodes),) * 2, np.moveaxis(full, 0, -1))(query.T).T
    actual = jax.jit(lambda v, q: common.get_spline_2d(v, partner=[1, 0])(q))(jnp.asarray(values), jnp.asarray(query))
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


if __name__ == '__main__':
    check_pair_spline()
    check_fallback()
    check_sectors()
