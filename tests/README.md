# PyBird tests

The test suite uses pytest (Python 3.12 or later). From the repository root:

```bash
python -m pytest                          # fast suite (the default excludes tests marked slow), about a minute
python -m pytest -m slow                  # expensive numerical, full-survey, JAX and integration tests, a few minutes
python -m pytest -m "slow or not slow"    # everything
python -m pytest --durations=20           # with the 20 slowest tests
```

Markers: `slow`; `jax` and `cobaya` for the tests that need the corresponding extra (`pip install -e ".[jax,cobaya]"`). Tests whose optional dependencies (JAX, Cobaya, CLASS, CAMB, nautilus, BlackJAX, the CMB likelihood data) are missing are skipped. The one-loop bispectrum tests download the loop matrices on first use (see `pybird-download-matrices`). On a machine without a display, set `MPLBACKEND=Agg`; to keep JAX on the CPU, `JAX_PLATFORMS=cpu`.

## Layout

| Files | What they test |
| --- | --- |
| `test_correlator.py`, `test_bird.py`, `test_eft_parameter_lists.py` | Configuration, EFT parameters per basis and output, power spectrum and correlation function predictions, `getmarg` |
| `test_binning.py`, `test_uvmatching.py`, `test_redshift_smearing.py` | Power spectrum binning, UV matching, redshift-error smearing |
| `test_bispectrum.py` | Bispectrum model: tree and PNG templates, stochastic terms, diagrams, side ordering |
| `test_bk_grid.py`, `test_bk_nonlinear.py`, `test_bk_merge.py`, `test_bk_stoch_loop.py` | Internal grids and splines, one-loop terms on the loop-matrix grid, merged templates, the mixed stochastic loop |
| `test_bk_ap.py`, `test_bk_resum.py`, `test_bk_harmonics.py`, `test_bk_triposh.py` | Bispectrum AP, IR resummation, spherical-harmonic and tripoSH bases |
| `test_bk_binning_geometry.py`, `test_bk_binning_legs.py`, `test_bk_window.py`, `test_bk_output_trim.py` | Triangle binning, labelled legs, survey windows, output cuts |
| `test_symbolic.py`, `test_camb.py`, `test_bonici.py`, `test_emulator.py`, `test_exact_time.py` | Cosmology engines, emulators, exact time dependence and modified gravity |
| `test_likelihood.py`, `test_inference.py`, `test_chebyshev.py`, `test_sampler_diagnostics.py`, `test_reweight.py`, `test_cmb.py` | Likelihood, inference and samplers, surrogates, importance reweighting, CMB likelihoods |
| `test_io.py`, `test_fake.py`, `test_configs.py`, `test_loop_matrices.py`, `test_utils.py`, `test_utils_cov.py` | Data IO, fake data, the shipped likelihood configurations, loop-matrix downloads, utilities, bispectrum covariances |
| `test_float32.py`, `test_jax_reference.py` | JAX float32 against NumPy float64, the JAX backend against the reference |
| `test_boss_cobaya.py`, `test_desi_cobaya.py`, `test_montepython.py`, `test_packaging.py` | Cobaya and MontePython interfaces, packaging |

`conftest.py` holds the shared fixtures: a linear cosmology (`linear_cosmology`), bias dictionaries per EFT basis (`make_bias`), a tree-level bispectrum configuration (`tree_config`), a one-sky likelihood dataset, the numerical reference, and `run_check`.

The scripts in `jax_checks/` need a fresh process, since the JAX backend and its precision are fixed at import. The slow tests run them through the `run_check` fixture, which makes the subprocess import the same pybird checkout as the test session. They can also be run by hand, e.g. `python tests/jax_checks/exact_time.py 32`.

The numerical reference data in `data/reference.h5` are generated from a reference checkout of PyBird with:

```bash
PYTHONPATH=/path/to/reference-checkout python tests/generate_reference.py
```

The DESI Cobaya checks also need a working `classy`:

```bash
python -m pytest -m "slow and cobaya" tests/test_desi_cobaya.py
```

When adding tests, mark as `slow` anything that takes more than a few seconds: several one-loop bispectrum models, a JAX subprocess, a sampler run. Keep small structural checks unmarked. A new JAX check that needs its own process goes in `jax_checks/` and is run with `run_check`.
