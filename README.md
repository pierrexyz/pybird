# PyBird
**The Python code for Biased tracers in redshift space**

[![](https://img.shields.io/badge/arXiv-2003.07956%20-red.svg)](https://arxiv.org/abs/2003.07956)
[![](https://img.shields.io/badge/arXiv-2507.20990%20-red.svg)](https://arxiv.org/abs/2507.20990)
[![](http://img.shields.io/badge/license-MIT-blue.svg?style=flat)](https://github.com/pierrexyz/pybird/blob/master/LICENSE)
[![](https://img.shields.io/badge/docs-GitHub%20Pages-blue.svg)](https://pierrexyz.github.io/pybird/)

PyBird computes the predictions of the Effective Field Theory of Large-Scale Structure (EFTofLSS) for the clustering of biased tracers in redshift space, and fits them to galaxy-clustering data.

#### EFT predictions
- One-loop power spectrum and correlation function of biased tracers (or dark matter), in real or redshift space, with IR resummation
- One-loop bispectrum (Legendre multipoles along each side, spherical harmonics, or the TripoSH basis), with two-loop-order counterterms
- Observational effects: Alcock–Paczynski distortion, survey windows, binning (smooth, or the discrete modes of a periodic box), redshift-error smearing, wedges / ~~P~~-statistics
- Exact time dependence ($w_0w_a$CDM, massive neutrinos, modified gravity), primordial non-Gaussianity
- NumPy or JAX backend (jit, vmap, automatic differentiation; float64 or float32), with fast Boltzmann emulators

#### Inference
- Likelihoods with analytic marginalisation over the EFT parameters that enter linearly
- Taylor and Chebyshev surrogates of the cosmology dependence, gradient-based minimisation and vectorised NUTS, importance reweighting to the exact posterior
- CMB likelihoods (Planck, ACT) in the same JAX program; Cobaya and MontePython interfaces

#### Likelihoods
| Data | Folder | Interfaces |
| --- | --- | --- |
| BOSS DR12 LRG: power spectrum or correlation function full shape + reconstructed BAO, four skies | [`data/eftboss`](data/eftboss) | PyBird, [MontePython](montepython/likelihoods/eftboss), [Cobaya](cobaya/input/pybird_boss_dr12_pk.yaml) |
| eBOSS DR16 QSO: power spectrum full shape | [`data/efteboss`](data/efteboss) | PyBird, [MontePython](montepython/likelihoods/efteboss) |
| DESI DR1: power spectrum full shape + reconstructed BAO, six tracers | [`data/desi_dr1`](data/desi_dr1) | PyBird, [Cobaya](cobaya/input/pybird_desi_dr1_kp_fs_bao_ALL.yaml) |
| Stage IV synthetic data: power spectrum + one-loop bispectrum, seven redshift bins | [`data/stage4`](data/stage4) | PyBird |

Coming soon: the BOSS DR12 LRG bispectrum. See [`data/`](data/README.md) for the file format and the configurations.

## Quick start

```python
import numpy as np
from pybird.correlator import Correlator
from pybird.symbolic import Symbolic   # fast analytic linear power spectrum (or CLASS, CAMB, emulators)

z, kk = 0.57, np.logspace(-5, 0, 500)
M = Symbolic()
M.set({'omega_b': 0.02235, 'omega_cdm': 0.120, 'h': 0.675, 'ln10^{10}A_s': 3.044, 'n_s': 0.965})
M.compute(kk, z)

N = Correlator()
N.set({'output': 'bPk', 'multipole': 2, 'kmax': 0.3, 'xdata': np.arange(0.005, 0.3, 0.01),
       'km': 0.7, 'kr': 0.35, 'nd': 3e-4})                    # galaxy P_0, P_2 at one loop
N.compute({'kk': kk, 'pk_lin': M.pk_lin, 'f': M.f})          # slow: cosmology only
print(N.eft_parameters_list)                                 # the EFT parameters to provide
P = N.get({'Bb1': 1.95, 'Bb2': 0.4, 'Bb3': -0.4, 'Bb5': 0.4, 'Bb8': 0., 'Bc1': 0.2, 'Bc2': -0.8,
           'Bc3': -0.8, 'Bc4': 0., 'Be1': 1.5, 'Be2': -1.6, 'ce2': 0.})   # fast: shape (2, 30)
```

`compute()` evaluates the cosmology-dependent pieces once; `get()` then contracts them with the EFT parameters at little cost, and `getmarg()` returns the templates of the parameters that enter linearly, for analytic marginalisation. The bispectrum uses the same interface (`'output': 'bBk'`, or `'bPk,bBk'` for both). Cosmological analyses go through `pybird.run.Run`; see [Getting started](#getting-started).

## Installation

PyBird needs Python ≥ 3.12. From PyPI:

```bash
pip install pybird-lss              # NumPy backend
pip install "pybird-lss[jax]"       # with JAX
```

or, for the latest version, the notebooks and the likelihood data, from the repository:

```bash
git clone https://github.com/pierrexyz/pybird.git
cd pybird
pip install -e ".[jax]"
```

The core installation includes NumPy, SciPy, h5py, PyYAML, fftlog-lss, emcee and iminuit, together with the tools to run the notebooks, tests and documentation. Optional extras, combined as in `pip install -e ".[jax,cmb]"`:

| Extra | Adds |
| --- | --- |
| `jax` | the JAX backend (also needed by the bundled emulator), gradient-based minimisers and samplers (optax, BlackJAX, NumPyro, nautilus, zeus) |
| `cobaya` | the Cobaya likelihood `pybird.cobaya.PyBirdLikelihood`; CLASS comes from `cobaya-install` or `pip install classy` |
| `camb` | CAMB as the Boltzmann code |
| `cmb` | `sacc`, to convert the ACT DR6 CMB-only data once; the CMB data themselves come from `cobaya-install` |

The backend is chosen before any PyBird object is created:

```python
from pybird.config import set_jax_enabled
set_jax_enabled(True)               # JAX in float64; (True, x64=False): float32; False: NumPy
```

### Bispectrum loop matrices

The one-loop bispectrum needs precomputed loop matrices (~170–210 MiB per file). They are downloaded into PyBird's cache the first time a one-loop bispectrum is set up, or beforehand with

```bash
pybird-download-matrices                         # all files
pybird-download-matrices --basis legendre_v4     # the default Legendre basis only
```

The power spectrum and the tree-level bispectrum need no external file. See the [installation guide](https://pierrexyz.github.io/pybird/installation.html#bispectrum-loop-matrices) for the files, the release they come from and the other options.

### Tests

From the repository root, `python -m pytest` runs the fast suite, `python -m pytest -m slow` the expensive numerical and integration tests, and `python -m pytest -m "slow or not slow"` everything. Tests that need an optional extra or CLASS are skipped when these are missing, and the one-loop bispectrum tests download the loop matrices on first use; see [`tests/`](tests/README.md).

The [installation guide](https://pierrexyz.github.io/pybird/installation.html) has more: GPUs, caches and environment variables, custom loop matrices, Boltzmann codes, MontePython and Cobaya.

## Getting started

| Where | What |
| --- | --- |
| [`demo/`](demo/README.md) | Tutorials: the `Correlator` (power spectrum, correlation function, bispectrum), the EFT bases, synthetic data, the likelihood, `Run` and `Inference`, timing |
| [`inference/`](inference/README.md) | Cosmological analyses end to end: a Stage IV forecast with the one-loop bispectrum, DESI DR1 with Planck and ACT, comparisons of surrogates and of samplers |
| [`cobaya/`](cobaya/README.md), [`montepython/`](montepython) | Input files of the Cobaya and MontePython interfaces |
| [Documentation](https://pierrexyz.github.io/pybird) | User guide (inference, EFT parameters, power spectrum and bispectrum operations, extended models, numerics and performance) and API reference |

Start with [`demo/correlator.ipynb`](demo/correlator.ipynb). The notebooks are stored with their outputs, so they can be read on GitHub without running them.

## Attribution
* Developers:
    * [Pierre Zhang](mailto:pierrexyz@protonmail.com) [main author]
    * [Guido D'Amico](mailto:damico.guido@gmail.com) [main author]
    * [Alexander Reeves](mailto:alexcharlesreeves@gmail.com) [JAX/emulators]
* Contributors: Matt Lewandowski, Zhiyu Lu
* Special thanks to: Marco Bonici, Thomas Colas, Yan Lai, Arnaud de Mattia, Théo Simon, Luis Ureña, Jiaxi Yu, Henry Zheng
* License: MIT

When using PyBird in a publication, please acknowledge the code by citing the following paper:
> G. D’Amico, L. Senatore, and P. Zhang, "Limits on wCDM from the EFTofLSS with the PyBird code", JCAP 01 (2021) 006, [2003.07956](https://arxiv.org/abs/2003.07956)

For PyBird-JAX:
> A. Reeves, P. Zhang, and H. Zheng, "PyBird-JAX: Accelerated inference in large-scale structure with model-independent emulation of one-loop galaxy power spectra", [2507.20990](https://arxiv.org/abs/2507.20990)

The BibTeX entries are:
```
@article{DAmico:2020kxu,
    author = "D'Amico, Guido and Senatore, Leonardo and Zhang, Pierre",
    title = "{Limits on $w$CDM from the EFTofLSS with the PyBird code}",
    eprint = "2003.07956",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    doi = "10.1088/1475-7516/2021/01/006",
    journal = "JCAP",
    volume = "01",
    pages = "006",
    year = "2021"
}

@article{Reeves:2025bxn,
    author = "Reeves, Alexander and Zhang, Pierre and Zheng, Henry",
    title = "{PyBird-JAX: Accelerated inference in large-scale structure with model-independent emulation of one-loop galaxy power spectra}",
    eprint = "2507.20990",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    month = "7",
    year = "2025"
}
```

We would be grateful if you also cite the theory papers when relevant:
> The Effective-Field Theory of Large-Scale Structure: [1004.2488](https://arxiv.org/abs/1004.2488), [1206.2926](https://arxiv.org/abs/1206.2926)

> One-loop power spectrum of biased tracers in redshift space: [1610.09321](https://arxiv.org/abs/1610.09321)

> Exact-time dependence: [2005.04805](https://arxiv.org/abs/2005.04805), [2111.05739](https://arxiv.org/abs/2111.05739)

> Wedges / ~~P~~-statistics: [2110.00016](https://arxiv.org/abs/2110.00016)

When using the likelihoods, here are some relevant references:
> BOSS DR12 data: [1607.03155](https://arxiv.org/abs/1607.03155), catalogs: [1509.06529](https://arxiv.org/abs/1509.06529), patchy mocks (for covariance estimation): [1509.06400](https://arxiv.org/abs/1509.06400)

> BOSS DR12 LRG power spectrum measurements: from [2206.08327](https://arxiv.org/abs/2206.08327), using **[Rustico](https://github.com/hectorgil/Rustico)**

> BOSS DR12 LRG correlation function measurements: from [2110.07539](https://arxiv.org/abs/2110.07539), using **[FCFC](https://github.com/cheng-zhao/FCFC)**

> BOSS DR12 LRG rec. BAO parameters: from [2003.07956](https://arxiv.org/abs/2003.07956), based on post-reconstructed measurements from [1509.06373](https://arxiv.org/abs/1509.06373)

> BOSS DR12 survey mask measurements: following [1810.05051](https://arxiv.org/abs/1810.05051) with integral constraints and consistent normalisation following [1904.08851](https://arxiv.org/abs/1904.08851), from **[fkpwin](https://github.com/pierrexyz/fkpwin)**, using **[nbodykit](https://nbodykit.readthedocs.io/)**

> BOSS EFT likelihood: besides the PyBird paper, see also: [1909.05271](https://arxiv.org/abs/1909.05271), [1909.07951](https://arxiv.org/abs/1909.07951), [2110.07539](https://arxiv.org/abs/2110.07539)

> eBOSS DR16 data: [2007.08991](https://arxiv.org/abs/2007.08991), catalogs: [2007.09000](https://arxiv.org/abs/2007.09000), EZmocks (for covariance estimation): [1409.1124](https://arxiv.org/abs/1409.1124)

> eBOSS DR16 QSO power spectrum + survey mask measurements: from [2106.06324](https://arxiv.org/abs/2106.06324)

> eBOSS EFT likelihood: [2210.14931](https://arxiv.org/abs/2210.14931)

*** Disclaimer: due to updates in the data and in the prior definitions, results obtained with the up-to-date likelihoods may differ slightly from those presented in the articles.
