PyBird Documentation
====================

*PyBird: Python for Biased Tracers in Redshift Space*

PyBird computes the one-loop predictions of the Effective Field Theory of Large-Scale Structure (EFTofLSS) for biased tracers in redshift space, and runs cosmological analyses with them.

What is PyBird?
---------------

* **Power spectrum** multipoles and **correlation function** at one loop (with NNLO counterterms and stochastic terms), in real and redshift space, with IR resummation;
* **Bispectrum** at one loop: Legendre multipoles :math:`B_0, Q_i` per triangle, or tri-polar spherical harmonics :math:`B_{\ell_1\ell_2L}`, with the anisotropic IR resummation, from precomputed loop matrices;
* **Observational effects**: Alcock–Paczynski distortions, survey windows (power spectrum and bispectrum), binning (smooth, or the discrete modes of a periodic box), redshift-error smearing, wedges;
* **Beyond ΛCDM**: exact time dependence in :math:`w_0w_a`\ CDM, curvature and clustering quintessence, massive neutrinos, modified gravity (EFTofDE, nDGP), primordial non-Gaussianity;
* **Inference**: likelihoods with analytic marginalisation of the EFT parameters, Taylor and Chebyshev surrogates of the cosmology dependence, gradient-based minimisation and vectorised NUTS with JAX, importance reweighting to the exact posterior, CMB likelihoods (Planck, ACT) in the same JAX program, Cobaya and MontePython interfaces;
* **Backends**: NumPy, or JAX (jit, vmap, automatic differentiation; float64 or float32).

Quick start
-----------

.. code-block:: python

   import numpy as np
   from pybird.correlator import Correlator
   from pybird.symbolic import Symbolic   # analytic linear power spectrum (or CLASS, CAMB, emulators)

   z, kk = 0.57, np.logspace(-5, 0, 500)
   M = Symbolic()
   M.set({'omega_b': 0.02235, 'omega_cdm': 0.120, 'h': 0.675, 'ln10^{10}A_s': 3.044, 'n_s': 0.965})
   M.compute(kk, z)

   N = Correlator()
   N.set({'output': 'bPk', 'multipole': 2, 'kmax': 0.3, 'xdata': np.arange(0.005, 0.3, 0.01),
          'km': 0.7, 'kr': 0.35, 'nd': 3e-4})                   # galaxy P_0, P_2 at one loop
   N.compute({'kk': kk, 'pk_lin': M.pk_lin, 'f': M.f})         # slow: cosmology only
   print(N.eft_parameters_list)                                # the EFT parameters to provide
   P = N.get({'Bb1': 1.95, 'Bb2': 0.4, 'Bb3': -0.4, 'Bb5': 0.4, 'Bb8': 0., 'Bc1': 0.2, 'Bc2': -0.8,
              'Bc3': -0.8, 'Bc4': 0., 'Be1': 1.5, 'Be2': -1.6, 'ce2': 0.})  # fast: shape (2, 30)

``compute()`` evaluates the cosmology-dependent pieces once; ``get()`` then
contracts them with the EFT parameters (:doc:`eft_parameters`) at little cost,
and ``getmarg()`` returns the templates of the parameters that enter linearly,
for analytic marginalisation. The bispectrum uses the same interface
(``'output': 'bBk'``, or ``'bPk,bBk'``). Cosmological analyses go through
``pybird.run.Run`` (:doc:`inference`).

Where to start: the tutorials in ``demo/`` (:doc:`examples`), beginning with
``demo/correlator.ipynb`` and ``demo/correlator_3pt.ipynb``; then the analyses
in ``inference/``.

.. toctree::
   :maxdepth: 1
   :caption: Notebooks

   examples

.. toctree::
   :maxdepth: 1
   :caption: User Guide

   installation
   inference
   eft_parameters
   power_spectrum
   bispectrum
   extended_models
   numerics

API Reference
-------------

.. toctree::
   :maxdepth: 2
   :caption: API Documentation

   api/modules

Developers
----------

* Pierre Zhang [main author]
* Guido D'Amico [main author]
* Alexander Reeves

Additional Resources
--------------------

* `GitHub Repository <https://github.com/pierrexyz/pybird>`_
* `PyBird arXiv Paper <https://arxiv.org/abs/2003.07956>`_
* `PyBird-JAX arXiv Paper <https://arxiv.org/abs/2507.20990>`_

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

Special Thanks For Contributions
--------------------------------

* Marco Bonici
* Thomas Colas
* Arnaud de Mattia
* Yan Lai
* Zhiyu Lu
* Théo Simon
* Luis Ureña
* Henry Zheng
