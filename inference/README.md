# Cosmological inference notebooks

These notebooks run cosmological analyses end to end: best fits, posteriors and
checks of their accuracy. They take longer than the [tutorials](../demo)
(each states its cost; the long ones have a `QUICK` switch for a short run). The
general [Run tutorial](../demo/run.ipynb) and [Inference tutorial](../demo/inference.ipynb)
are in `demo/`.

| Notebook | Analysis |
| --- | --- |
| [Stage IV forecast](stage4.ipynb) | Seven redshift bins of $P_0, P_2, B_0, Q_3$ at one loop (synthetic, known truth): staged Chebyshev minimisation with `minuit_jax`, vectorised NUTS, importance reweighting with the exact model. Also as a script: [`data/stage4/run_stage4.py`](../data/stage4/run_stage4.py) with the all-in-one configuration [`run_stage4.yaml`](../data/stage4/run_stage4.yaml). |
| [DESI DR1 + P-ACT, signed neutrino mass](desi_dr1_pact_mnu.ipynb) | DESI DR1 full shape + BAO (six tracers) with Planck and ACT CMB likelihoods, Bonici emulators for both, ΛCDM + an effective neutrino mass allowed to be negative (`mnu_eff`); same pipeline. |
| [Fast surrogates](fast_surrogates.ipynb) | Taylor against Chebyshev surrogates on DESI DR1 LRG2, in ΛCDM and with free $m_\nu$ (Chebyshev along $m_\nu$), checked against the exact model. |
| [Sampler comparison](sampler_comparison.ipynb) | Wall time, ESS per second and posteriors of the samplers on a BOSS CMASS NGC likelihood (needs [CosmoPower-JAX](#cosmopower-jax-cpj_custom)). |

## Running locally

From the repository root:

```bash
pip install -e ".[jax,cmb]"
pip install jupyter getdist
jupyter notebook inference/
```

The notebooks locate the source checkout and read the data and configurations
under [`data/`](../data); their outputs go to temporary folders. The one-loop
bispectrum loop matrices are downloaded into the PyBird cache on first use
(`pybird-download-matrices`), and the Bonici emulators likewise. The DESI + P-ACT
notebook needs the CMB likelihood data of the cobaya packages
(`cobaya-install planck_2018_lowl.TT planck_2018_lowl.EE_sroll2 planck_2018_highl_plik.TTTEEE_lite act_dr6_cmbonly act_dr6_lenslike`),
found through `$PYBIRD_CMB_DATA` or `$COBAYA_PACKAGES_PATH/data`.

<a id="cosmopower-jax-cpj_custom"></a>

## Custom CosmoPower-JAX

`boltzmann="CPJ_custom"` requires CosmoPower-JAX and the custom
massive-neutrino `mnu` models, including growth and distances. Install PyBird's
JAX extra as described [above](#running-locally), and use the same Python
environment as your notebook kernel.

From the directory where you want to keep the CosmoPower-JAX checkout, run once:

```bash
git clone https://github.com/dpiras/cosmopower-jax.git
python -m pip install -e ./cosmopower-jax
git clone https://github.com/cosmopower-organization/mnu.git cosmopower-jax/cosmopower_jax/trained_models/mnu
```

Keep the editable checkout and the models at this location. If you already have
these repositories, reuse their existing checkouts instead of cloning again.
TensorFlow may also be needed to load the custom model files:

```bash
python -m pip install tensorflow
```

Restart the notebook kernel after installation. Of these notebooks, only the
[sampler comparison](sampler_comparison.ipynb) uses `CPJ_custom`.
