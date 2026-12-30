"""Bispectrum output cuts under JAX: trimmed and full-grid predictions, getmarg templates and their JVPs agree, through the concatenate/unravel packing of the
Taylor surrogate. Arguments: a likelihood config (YAML) and a linear cosmology (.npz). Run by tests/test_bk_output_trim.py."""
import sys

import numpy as np
import yaml

from pybird.config import set_jax_enabled
set_jax_enabled(True)

import jax
import jax.numpy as jnp
from pybird.correlator import Correlator
from pybird.io_pb import ReadWrite
from pybird.bk_common import bk_Common

original_common_init = bk_Common.__init__
def compact_common_init(self, *args, **kwargs):
    kwargs['bk_dk'] = .03
    original_common_init(self, *args, **kwargs)
bk_Common.__init__ = compact_common_init


def main():
    cfg = yaml.safe_load(open(sys.argv[1]))
    cosmo = {key: jnp.asarray(value) for key, value in np.load(sys.argv[2]).items()}
    cosmo['pk_lin_2'] = None
    rw = ReadWrite()
    engines, masks = [], []
    for trim in (False, True):
        _, fc, fd = rw.read(dict(cfg, with_bk_output_trim=trim), verbose=False)
        engines.append(Correlator(dict(fc[0], bk_kmin=.01, bk_kmax=.18)))
        masks.append(fd[0]['mask'])
    bias = {name: 0. for name in engines[0].eft_parameters_list}
    bias.update(Bb1=1.95, Bb2=.41, Bb5=.41, Bd1=.2, Be1=.3, Be5=.2)
    values, derivatives = [], []
    for engine, mask in zip(engines, masks):
        def evaluate(amplitude):
            engine.compute(dict(cosmo, pk_lin=jnp.asarray(cosmo['pk_lin'])*amplitude))
            # Exercise the same concatenate/unravel path used by Taylor models.
            packed = engine.bird.concatenate()
            engine.bird.unravel(packed)
            model = engine.get(bias, concatenated=True)[mask]
            templates = engine.getmarg(bias, ['Bd1', 'Be1', 'Be5'])[:, mask]
            return jnp.concatenate([model, templates.ravel()])
        compiled = jax.jit(evaluate)
        value, derivative = jax.jvp(compiled, (jnp.array(1.),), (jnp.array(.1),))
        values.append(np.asarray(value))
        derivatives.append(np.asarray(derivative))
    np.testing.assert_allclose(values[1], values[0], rtol=2e-10, atol=1e-5)
    np.testing.assert_allclose(derivatives[1], derivatives[0], rtol=2e-10, atol=1e-5)
    print('Trimmed/full JAX predictions, templates, JVPs and Taylor packing agree')


if __name__ == '__main__':
    main()
