Notebooks
=========

Tutorials are in ``demo/``; cosmological analyses, which take longer, are in
``inference/`` (each folder has a README). They run from a source checkout
(``pip install -e ".[jax]"``; ``".[jax,cmb]"`` for the analyses with CMB) and
are stored with their outputs, so they can be read on GitHub without running
them. Most use ``Symbolic``, PyBird's analytic linear power spectrum, and need
no Boltzmann code; the one-loop bispectrum downloads its loop matrices on first
use (see :doc:`installation`).

The backend is chosen at the start of each notebook, before any PyBird object
is created:

.. code-block:: python

   from pybird.config import set_jax_enabled
   set_jax_enabled(False)              # NumPy
   set_jax_enabled(True)               # JAX (float64 if x64 is on)
   set_jax_enabled(True, x64=False)    # JAX in float32

Tutorials (``demo/``)
---------------------

`correlator.ipynb <https://github.com/pierrexyz/pybird/blob/master/demo/correlator.ipynb>`_ (start here)
   The ``Correlator``: linear cosmology, dark matter in real space and biased
   tracers in redshift space, EFT parameters, UV matching, the correlation
   function, an overview of the options, the JAX backend and the Boltzmann codes
   (the comparison with CLASS needs ``classy``, the last section
   CosmoPower-JAX).

`correlator_3pt.ipynb <https://github.com/pierrexyz/pybird/blob/master/demo/correlator_3pt.ipynb>`_
   The one-loop bispectrum: matter in real and redshift space, biased tracers at
   tree level and one loop, triangle binning, and the absorption of the UV
   matching scale by the counterterms.

`eft_basis_conversion.ipynb <https://github.com/pierrexyz/pybird/blob/master/demo/eft_basis_conversion.ipynb>`_
   Conversion of the power-spectrum EFT parameters between the ``eth``,
   ``eftoflss``, ``westcoast`` and ``eastcoast`` bases.

`likelihood.ipynb <https://github.com/pierrexyz/pybird/blob/master/demo/likelihood.ipynb>`_
   The EFT likelihood of BOSS DR12: configuration, maximisation, analytic
   marginalisation, sampling with emcee, power spectrum against correlation
   function, EFT priors, the four skies.

`run.ipynb <https://github.com/pierrexyz/pybird/blob/master/demo/run.ipynb>`_
   The high-level ``Run`` on the BOSS CMASS NGC power spectrum: exact best
   fit, Fisher matrix and vectorised emcee on the Taylor surrogate, posterior
   comparison, outputs saved to HDF5.

`inference.ipynb <https://github.com/pierrexyz/pybird/blob/master/demo/inference.ipynb>`_
   The lower-level ``Inference``, step by step: parameter state, Fisher
   geometry, validation of the cubic Taylor surrogate, vectorised emcee,
   Jeffreys-volume debiasing (measure).

`fake.ipynb <https://github.com/pierrexyz/pybird/blob/master/demo/fake.ipynb>`_ and `fake_bispectrum.ipynb <https://github.com/pierrexyz/pybird/blob/master/demo/fake_bispectrum.ipynb>`_
   Synthetic data (power spectrum, and power spectrum with the tree-level
   bispectrum) with Gaussian covariances, written in PyBird's data format.

`timing.ipynb <https://github.com/pierrexyz/pybird/blob/master/demo/timing.ipynb>`_
   Wall-clock cost of the power spectrum and bispectrum on an Apple M4 (NumPy,
   JAX float64 and float32; one thread and all cores; set-up, compilation,
   memory; stages of ``compute()``).

Analyses (``inference/``)
-------------------------

`stage4.ipynb <https://github.com/pierrexyz/pybird/blob/master/inference/stage4.ipynb>`_
   A Stage IV forecast with seven redshift bins of :math:`P_0, P_2, B_0, Q_3`
   at one loop, end to end: staged Chebyshev minimisation with ``minuit_jax``,
   vectorised NUTS, importance reweighting with the exact model. The same
   analysis runs from the command line with the all-in-one configuration
   ``data/stage4/run_stage4.yaml`` (``python data/stage4/run_stage4.py``).

`desi_dr1_pact_mnu.ipynb <https://github.com/pierrexyz/pybird/blob/master/inference/desi_dr1_pact_mnu.ipynb>`_
   DESI DR1 full shape + BAO with Planck and ACT (P-ACT) in ΛCDM with an
   effective neutrino mass allowed to be negative, with the Bonici emulators
   for both.

`fast_surrogates.ipynb <https://github.com/pierrexyz/pybird/blob/master/inference/fast_surrogates.ipynb>`_
   Taylor against Chebyshev surrogates of the cosmology dependence, in ΛCDM and
   with free :math:`m_\nu` (mixed surrogate), checked against the exact model.

`sampler_comparison.ipynb <https://github.com/pierrexyz/pybird/blob/master/inference/sampler_comparison.ipynb>`_
   The samplers on one BOSS likelihood: wall time, effective sample size per
   second, posteriors (needs CosmoPower-JAX, see ``inference/README.md``).

Getting Help
------------

* `GitHub Issues <https://github.com/pierrexyz/pybird/issues>`_
* Email the developers: `Pierre Zhang <pierrexyz@protonmail.com>`_, `Guido D'Amico <damico.guido@gmail.com>`_ or `Alexander Reeves <alexcharlesreeves@gmail.com>`_
* The installation guide: :doc:`installation`
