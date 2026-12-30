"""The B321_I k^0 tadpole table (bk_NonLinear.Mtadpole, geometry only) under JAX float32 against NumPy float64: built in float64 (it lost ~4e-3 on the
quadrupole rows of squeezed triangles with k1 = kmin). Run by tests/test_float32.py (the backend switch is one-way per process)."""
import sys
import numpy as np
CFG = dict(output='bBk', z=0.6, k123=np.array([[0.02, 0.05], [0.05, 0.06], [0.06, 0.1]]), with_bk_tree_level=False, with_bk_resum=False, with_resum=False,
           bk_multipole=[{'l': 0, 'mu_i': 1}, {'l': 2, 'mu_i': 1}, {'l': 2, 'mu_i': 2}, {'l': 2, 'mu_i': 3}], eft_basis='eth', with_exact_time=False)

def tadpole(cast):
    from pybird.correlator import Correlator
    return np.asarray(Correlator({k: cast(v) for k, v in CFG.items()}).bk_nonlinear.Mtadpole, dtype=np.float64)

ref = tadpole(lambda v: v)
from pybird.config import set_jax_enabled; set_jax_enabled(True, x64=False)
import jax.numpy as jnp
M = tadpole(lambda v: jnp.asarray(v, dtype=jnp.float32) if isinstance(v, np.ndarray) else v)
err = np.max(np.abs(M - ref), axis=(1, 2, 3)) / np.max(np.abs(ref), axis=(1, 2, 3)) # per internal multipole, relative to its maximum
print('Mtadpole float32 error per multipole:', err)
sys.exit(0 if np.all(err < 1e-5) else 1)
