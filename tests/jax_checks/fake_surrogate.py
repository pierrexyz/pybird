"""set_fake(sample_fake=True) with a cached Taylor surrogate: the rebuilt Likelihood's correlators must hold a bird for the surrogate to fill
(AttributeError before); on the noiseless fake, with the EFT priors centred on the best fit, log p at the mode is 0. Run by tests/test_inference.py."""
import sys, tempfile
from pathlib import Path
import numpy as np
from pybird.config import set_jax_enabled; set_jax_enabled(True)
sys.path.insert(0, str(Path(__file__).parents[1]))
import conftest
from pybird.inference import Inference

tmp = Path(tempfile.mkdtemp())
config, *_ = conftest.likelihood_dataset.__wrapped__(tmp)
config.update(write={'fake': False, 'save': False, 'plot': False, 'show': False, 'out_path': str(tmp), 'out_name': 't'},
              eft_prior={**config['eft_prior'], **{k: {'type': 'marg_gauss', 'mean': [0.], 'range': [2.]} for k in ['Bb3', 'Bc1', 'Bc2', 'Bc3', 'Bb8', 'Bc4']}})
I = Inference(['h'], {'omega_b': 0.02235, 'omega_cdm': 0.12, 'h': 0.675, 'ln10^{10}A_s': 3.044, 'n_s': 0.965}, config, boltzmann='Symbolic', verbose=False)
I.set_sampler('fisher', taylor=True, taylor_order=1, verbose=False)
x0 = np.array(list(I.l['maxp_pos'].values()))
I.set_fake(sample_fake=True, verbose=False)
logp = float(I.set_logp(taylor=True, verbose=False)(x0))
assert abs(logp) < 1e-8, logp
print('ok', logp)
