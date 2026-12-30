# Cobaya interface

`pybird.cobaya.PyBirdLikelihood` is a [Cobaya](https://cobaya.readthedocs.io) likelihood component: it reads a PyBird likelihood configuration, takes the linear power spectrum of cold dark matter and baryons, the growth rate and the distances from Cobaya's theory code (e.g. CLASS), samples the EFT parameters listed in `input_params`, and marginalises the others analytically.

```bash
pip install -e ".[cobaya]"      # from the repository root; CLASS: cobaya-install classy, or pip install classy
cobaya-run cobaya/input/pybird_desi_dr1_kp_fs_bao_ALL.yaml
```

| Input file | Likelihood |
| --- | --- |
| [`pybird_boss_dr12_pk.yaml`](input/pybird_boss_dr12_pk.yaml) | BOSS DR12 LRG power spectrum, four skies (`data/eftboss/likelihood_config/boss_pk_eth_4sky.yaml`) |
| [`pybird_desi_dr1_kp_fs_bao_ALL.yaml`](input/pybird_desi_dr1_kp_fs_bao_ALL.yaml) | DESI DR1 full shape + BAO, six tracers (`data/desi_dr1/likelihood_config_v1/ALL.yaml`) |
| [`pybird_desi_dr1_kp_fs_bao_LRG2.yaml`](input/pybird_desi_dr1_kp_fs_bao_LRG2.yaml) | DESI DR1 full shape + BAO, LRG2 only |

Options of the component:

* `config_file`: the likelihood configuration, as a path, or relative to the bundled data sets (`desi_dr1`, `eftboss`, installed with the package);
* `input_params`: the EFT parameters sampled by Cobaya, named `<name>_<sky>` with several skies (`Bb1_cmass_ngc`, `b1_LRG2`, ...);
* `n_cosmo_params`: the number of sampled cosmological parameters, which enters the finite-mock correction of the covariance (keep it in step with `params`);
* `jax_jit`, `emulate`: the JAX backend, and the PyBird emulator of the one-loop power spectrum;
* `config_overrides`: entries that replace those of the likelihood configuration.

[`run_desi_dr1_fs_bao.ipynb`](run_desi_dr1_fs_bao.ipynb) evaluates the LRG2 posterior at one point. `check_boss_dr12.py` and `check_desi_dr1_fs_bao.py` compare the Cobaya likelihoods with PyBird's own `Run` at the same cosmology.
