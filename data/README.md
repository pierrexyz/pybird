# Data and likelihood configurations

Each folder holds one data set in PyBird's HDF5 format, with the likelihood configurations that analyse it (`likelihood_config*/`, or `config/`) and, for some, run configurations.

| Folder | Data | Skies | Configurations |
| --- | --- | --- | --- |
| [`eftboss`](eftboss) | BOSS DR12 LRG: $P_0, P_2, P_4$ with the survey window, $\xi_0, \xi_2, \xi_4$, post-reconstruction BAO, patchy covariances | `cmass_ngc`, `cmass_sgc`, `lowz_ngc`, `lowz_sgc` | `boss_pk_eth_4sky.yaml` (power spectrum, four skies, `eth` basis; used by the tutorials and Cobaya), and variants: one or two skies, correlation function (`cf`), other EFT bases (`_wc`: westcoast, `_ec`: eastcoast, `_eft` or no suffix: eftoflss); `run_config/run_fast.yaml` |
| [`efteboss`](efteboss) | eBOSS DR16 QSO: $P_0, P_2, P_4$ with the survey window, EZmock covariances | `ngc`, `sgc` | `config/eboss_pk_wc.yaml` |
| [`desi_dr1`](desi_dr1) | DESI DR1: $P_0, P_2$ (and $P_4$) with the window functions, post-reconstruction BAO | `BGS`, `LRG1`–`LRG3`, `ELG2`, `QSO` | `likelihood_config_v1/ALL.yaml` (six tracers), `LRG2.yaml`; `run_desi_bonici.yaml` (Bonici emulators), `run_desi_pact.yaml` (with Planck and ACT) |
| [`stage4`](stage4) | Synthetic Stage IV survey (20 000 deg², minimal neutrino mass; noiseless one-loop EFT predictions with a Gaussian covariance): $P_0, P_2$ and $B_0, Q_3$ ($Q_3$: quadrupole along the largest side) | `z1`–`z7` ($0.2 < z < 1.75$) | `likelihood_config/stage4.yaml`; `run_stage4.yaml`, the whole analysis of [`inference/stage4.ipynb`](../inference/stage4.ipynb) in one file, launched by `run_stage4.py` |

The references for the measurements, catalogues and covariances are listed in the [main README](../README.md#attribution). The notebooks of [`demo/`](../demo/README.md) and [`inference/`](../inference/README.md) run several of them.

## Likelihood configuration

A likelihood configuration (YAML) names the data file (`data_path`, `data_file`), the skies, the observables and their scale cuts, the model options (any `Correlator` option, e.g. `with_resum`, `km`, `kr`, `nd`), and the EFT priors (`eft_prior`: per parameter, a type `flat`, `gauss`, `lognormal` or `marg_gauss`, the latter marginalised analytically, with a mean and a range per sky). The run configuration (free cosmological parameters, Boltzmann engine, surrogate, samplers) is separate; see the [inference guide](https://pierrexyz.github.io/pybird/inference.html).

## All-in-one configuration

[`stage4/run_stage4.yaml`](stage4/run_stage4.yaml) puts an analysis in one commented file: `run_config`, `likelihood_config` and `run` (what to run: minimiser, sampler and its options), plus a `quick` section of overrides for a short test. Launch it from the repository root:

```bash
python data/stage4/run_stage4.py --quick     # one redshift bin, fewer nodes and chains: a few minutes
python data/stage4/run_stage4.py             # seven bins: ~2.4 h on an Apple M4 Max, ~20 GB of memory
```

Options: `--skies z1 z2` (a subset of the skies), `--out <folder>` (default `./stage4_run`: `stage4.h5`, `stage4_summary.json`), `-v`, or another configuration file as first argument. In the file, `data_path` is relative to the file, and an EFT prior `mean` or `range` given as a number applies to every sky (a list has one entry per sky).

## File format

One HDF5 group per sky:

| Group | Content |
| --- | --- |
| `z/` | `eff`, `min`, `max`: effective and edge redshifts |
| `fid/` | the fiducial cosmology of the measurement: `H` $= H(z)/H_0$, `D` $= D_A(z)\,H_0/c$, `Omega_m` |
| `bPk/` | power spectrum: `x` ($k$ in $h/{\rm Mpc}$), the multipoles `l0`, `l2` (, `l4`) in $({\rm Mpc}/h)^3$, `multipole`; optionally `binsize` or `binning`, and the window `survey_mask/` (`arr_p`, `mat_kp`) |
| `bCf/` | correlation function: `x` ($s$ in ${\rm Mpc}/h$), `l0`, `l2` (, `l4`), `multipole` |
| `bBk/` | bispectrum: `k123` (3, $N_{\rm tri}$), with $k_1 \le k_2 \le k_3$, optionally `k123_eff`; the multipoles `l0` ($B_0$) and `l2mu_i` ($Q_i$, quadrupole along the side $k_i$), with their order in `bk_multipole`; or, in the TripoSH basis, `k12` and keys such as `'000'`, `'202'` |
| `cov/` | `cov_pk`, `cov_bk`, `cov_pkbk` (and `cov_cf`); `nsims`, the number of mocks behind the covariance, for the Hartlap factor ($\le 0$: none). Older files keep the covariance in `bPk/cov` or `bCf/cov` |
| `bao_rec/` | optional post-reconstruction BAO: `alpha/` (`par`, `per`, or `iso`), its covariance and cross-covariances with the full shape (`cov/`), and the fiducial distances (`fid/`) |

The data vector of a sky is `[P_ℓ | B_ℓ | BAO α]`. `pybird.io_pb.ReadWrite` writes files in this format (`write_common`, `write_pk`, `write_cf`, `write_bk`, `write_bao_rec`); [`demo/fake.ipynb`](../demo/fake.ipynb) and [`demo/fake_bispectrum.ipynb`](../demo/fake_bispectrum.ipynb) build complete synthetic data sets with it.
