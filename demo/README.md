# Tutorials

Short notebooks that introduce PyBird piece by piece, from one prediction to a cosmological fit. They are stored with their outputs, so they can be read on GitHub without running them. Longer, end-to-end analyses are in [`inference/`](../inference/README.md).

## Suggested order

| Notebook | What it shows |
| --- | --- |
| 1. [Correlator](correlator.ipynb) (start here) | The `Correlator`: a linear cosmology, dark matter in real space, biased tracers in redshift space, the EFT parameters, the UV matching scale, the correlation function, an overview of the options, the JAX backend (jit, vmap, gradients) and the Boltzmann codes. |
| 2. [Bispectrum](correlator_3pt.ipynb) | The one-loop bispectrum: triangle bins, matter in real and redshift space, biased tracers at tree level and one loop, and the absorption of the UV matching scale by the counterterms. |
| 3. [EFT bases](eft_basis_conversion.ipynb) | The power-spectrum EFT parameters in the `eth` (default), `eftoflss`, `westcoast` and `eastcoast` bases, and the conversion between them. |
| 4. [Likelihood](likelihood.ipynb) | The BOSS DR12 likelihood: configuration, maximisation, analytic marginalisation over the EFT parameters, sampling with emcee, power spectrum against correlation function, EFT priors, the four skies. |
| 5. [Run](run.ipynb) | `pybird.run.Run`, the high-level interface used for analyses, on the BOSS CMASS NGC power spectrum: best fit, Fisher matrix, vectorised emcee on the Taylor surrogate, posterior comparison, outputs saved to HDF5. |
| 6. [Inference](inference.ipynb) | `pybird.inference.Inference`, the layer under `Run`, step by step on a mock with known truth: parameter state, Fisher geometry, accuracy of the cubic Taylor surrogate, vectorised emcee, Jeffreys-volume debiasing. |

## Synthetic data and cost

| Notebook | What it shows |
| --- | --- |
| [Fake power spectrum](fake.ipynb) | Synthetic power-spectrum data with a Gaussian covariance, written in PyBird's data format, and the recovery of the input parameters. |
| [Fake power spectrum and bispectrum](fake_bispectrum.ipynb) | The same with the tree-level bispectrum ($P_0 + P_2 + B_0$), so it needs no loop matrices. |
| [Timing](timing.ipynb) | Wall-clock cost of the power spectrum and the one-loop bispectrum of one Stage IV redshift bin on an Apple M4: NumPy, JAX in float64 and float32, one thread and all cores, set-up, compilation and memory, and where the time goes in `compute()`. |

## Running them

From the root of a source checkout:

```bash
pip install -e ".[jax]"
jupyter notebook demo/
```

The notebooks read the data under [`data/`](../data) and write their outputs to temporary folders. The backend is chosen at the start of each notebook, before any PyBird object is created (`set_jax_enabled(False)` for NumPy, `set_jax_enabled(True)` for JAX).

Most notebooks use `Symbolic`, the analytic linear power spectrum embedded in PyBird, so they need no Boltzmann code. A few sections need more:

* [Correlator](correlator.ipynb): CLASS (`pip install classy`) for the comparison with CLASS, and [CosmoPower-JAX](https://github.com/dpiras/cosmopower-jax) for the last section on Boltzmann emulators;
* [Bispectrum](correlator_3pt.ipynb) (one loop) and [Timing](timing.ipynb): the bispectrum loop matrices, about 700 MiB, downloaded into PyBird's cache on first use (or beforehand with `pybird-download-matrices --basis legendre_v4`).

See [the documentation](https://pierrexyz.github.io/pybird/eft_parameters.html) for the EFT parameters each output requires.
