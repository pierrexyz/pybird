Inference
=========

``pybird.run.Run`` runs a cosmological analysis from two configurations: the
*likelihood configuration* (data, model options, EFT priors; one entry per sky)
and the *run configuration* (free cosmological parameters, Boltzmann engine,
priors, surrogate, samplers). The worked examples are the notebooks
``inference/stage4.ipynb``, ``inference/desi_dr1_pact_mnu.ipynb`` and
``inference/fast_surrogates.ipynb``.

.. code-block:: python

   from pybird.config import set_jax_enabled
   set_jax_enabled(True)            # before creating any PyBird object
   from pybird.run import Run

   R = Run(run_config, likelihood_config, output_folder)
   out = R.run(minimizers="minuit_jax", samplers="nuts", return_extras=True)

Quick start
-----------

The Stage IV forecast of ``inference/stage4.ipynb`` also runs from the command
line, with the whole analysis in one commented file,
``data/stage4/run_stage4.yaml``. The data are synthetic: noiseless one-loop
predictions of :math:`P_0, P_2, B_0, Q_3` in seven redshift bins
(:math:`0.2 < z < 1.75`, 20 000 deg²) with a Gaussian covariance, so the
posterior should be centred on the truth. From the repository root:

.. code-block:: bash

   python data/stage4/run_stage4.py --quick     # one redshift bin, fewer nodes and chains: a few minutes
   python data/stage4/run_stage4.py             # seven bins: ~2.4 h on an Apple M4 Max, ~20 GB of memory
   python data/stage4/run_stage4.py --skies z1 z2 --out runs/stage4_z12   # a subset of the skies

The script writes ``<out>/stage4.h5`` and ``<out>/stage4_summary.json`` (default
``<out>`` = ``./stage4_run``) and prints the best fit, the NUTS diagnostics, the
accuracy of the surrogate and the posterior against the truth. The file has
three sections, plus a ``quick`` section of overrides applied with ``--quick``
(excerpts; the full file lists every option and EFT prior):

.. code-block:: yaml

   run_config:                    # cosmology, priors, surrogate
     free_cosmo_name: [omega_b, omega_cdm, h, "ln10^{10}A_s", n_s]
     fiducial_cosmo: {omega_b: 0.022383, omega_cdm: 0.12011, h: 0.6732, "ln10^{10}A_s": 3.0448, n_s: 0.96605,
                      m_ncdm: 0.06, N_ncdm: 1, N_ur: 2.0328}   # the truth; fixed parameters are kept at these values
     boltzmann: bonici            # JAX emulators: the posterior is differentiable (minuit_jax, nuts)
     x64: false                   # float32
     flat_prior: {h: [0.5001, 0.8999], ...}   # inside the emulators' training box (pybird.bonici.training_box)
     cosmo_prior: true            # Gaussian priors on omega_b (BBN) and n_s
     cosmo_prior_config: {name: [omega_b, n_s], mean: [0.022383, 0.96605], inv_mat: [[3305785.124, 0.], [0., 566.8934]]}
     taylor: true                 # sample on a surrogate of the cosmology dependence...
     chebyshev: all               # ... Chebyshev in every free cosmological parameter
     chebyshev_nodes: 4           # nodes per parameter, in a box of
     chebyshev_nsigma: 3.5        # +- 3.5 sigma of the Fisher matrix at the best fit
     chebyshev_minimizer_stages: [[fixed, 3], [1.5, 3], [0.5, 3]]   # best fit in shrinking boxes [box, nodes]
     bestfit_check: true          # exact chi2 at the best fit
     reweight: {boltzmann: same, thin: 10, batch: 8}   # importance weights of the chain against the exact model

   run:                           # arguments of Run.run
     minimizers: minuit_jax
     samplers: nuts               # 16 chains vmapped in one jitted program
     samplers_options: {num_chains: 16, num_samples: 200, num_warmup: 150, target_accept: 0.8, seed: 1}
     return_extras: true          # NUTS diagnostics (ESS, R-hat, divergences)

   likelihood_config:             # data, model, scale cuts, EFT priors
     data_path: .                 # relative to this file
     data_file: stage4.h5
     output: bPk,bBk              # power spectrum and bispectrum
     multipole: 2                 # P0, P2
     bk_multipole: [{l: 0, mu_i: 1}, {l: 2, mu_i: 3}]   # B0 and Q3, the quadrupole along the largest side
     with_resum: true             # IR resummation (with_bk_resum: true for the bispectrum)
     with_ap: true                # Alcock-Paczynski distortions (with_bk_ap)
     with_binning: true           # average over the k bins (with_bk_binning, bk_binning: {binsize: 0.01})
     eft_basis: eth
     km: 0.7                      # h/Mpc, scales of the derivative and velocity expansions
     kr: 0.25
     sky:                         # number density and scale cuts (h/Mpc) per multipole
       z1: {nd: 0.0018, min_pk: [0.01, 0.01], max_pk: [0.2, 0.2], min_bk: [0.01, 0.01], max_bk: [0.2, 0.2]}
       ...
     drop_logdet: true            # omit the log-determinant of the marginalised parameters
     eft_prior:                   # flat, gauss: sampled; marg_gauss: marginalised analytically
       Bb1: {type: flat, mean: 2.0252}
       Bb2: {type: gauss, mean: 0.74454, range: 5}
       Bc1: {type: marg_gauss, mean: 1.0293, range: 5}                  # a number: the same for every sky
       Bd1: {type: marg_gauss, mean: [4.155, 1.0388, ...], range: 1}    # a list: one entry per sky
       ...

   quick:                         # overrides applied with --quick
     skies: [z3]
     run_config: {chebyshev_nodes: 3}
     run: {samplers_options: {num_chains: 4, num_samples: 100, num_warmup: 100}}

``run_stage4.py`` loads the file into the two configurations of ``Run`` (data
path made absolute, number-valued prior means and ranges broadcast to the skies
kept) and calls ``Run.run`` with the ``run`` section. Copy the file to start
another analysis, and give it as the first argument of the script.

Likelihood
----------

The data vector of each sky is ``[P_ell | B_ell | BAO alphas]`` with its
covariance (HDF5, one group per sky; see ``pybird.io_pb``). EFT parameters of
type ``marg_gauss`` enter the model linearly and are marginalised analytically
(least squares by QR); ``gauss``, ``flat`` and ``lognormal`` parameters are
sampled. ``drop_logdet: True`` removes the log-determinant of the marginalised
parameters from the sampled posterior.

Boltzmann engines
-----------------

``boltzmann``: ``'class'``, ``'camb'``, ``'hi_class'`` (modified gravity),
``'Symbolic'`` (fast analytic fit, flat :math:`w_0w_a`\ CDM), and the JAX
emulators ``'bonici'`` (ACE background and growth, Mapse linear power spectrum
of cold dark matter and baryons, Capse CMB spectra;
:math:`m_\nu w_0w_a`\ CDM), ``'CPJ'`` and ``'CPJ_custom'`` (CosmoPower-JAX); see
:doc:`installation`. With a JAX engine the whole posterior is differentiable,
which the gradient-based minimiser ``minuit_jax`` and the sampler ``nuts``
need. Emulators extrapolate silently outside their training boxes: put the
boxes in ``flat_prior`` (``pybird.bonici.training_box``).

Priors
------

* ``flat_prior: {name: [low, high]}``: :math:`-\infty` outside, and the
  minimiser bounds. A key ``'p1+p2'`` bounds the sum, e.g.
  ``{'w0_fld+wa_fld': [-inf, 0.]}``.
* A free parameter named ``'p1+p2'`` samples the sum, with ``p1`` free (or
  fixed in ``fiducial_cosmo``) and ``p2 = (p1+p2) - p1`` passed to the engines;
  a flat prior on the derived ``p2`` still applies. With
  ``free_cosmo_name: [..., w0_fld, w0_fld+wa_fld]``, a Chebyshev grid in
  :math:`(w_0, w_0 + w_a)` stays clear of :math:`w_0 + w_a > 0`, where an
  axis-aligned grid in :math:`(w_0, w_a)` would fail (no matter era).
* ``cosmo_prior: True`` with ``cosmo_prior_config: {name, mean, inv_mat}``: a
  Gaussian prior (e.g. BBN on :math:`\omega_b`).

Surrogates of the cosmology dependence
---------------------------------------

With ``taylor: True`` the samplers evaluate a fast surrogate of the
cosmology-dependent, bias-independent model of all skies, built around the
best fit:

* **Taylor** (``taylor_order``, default 3): derivatives by ``jax.jacfwd``
  (JAX engines) or finite differences (CLASS).
* **Chebyshev** (``chebyshev: [names]`` or ``'all'``): tensor-product
  interpolation on Chebyshev–Lobatto nodes (``chebyshev_nodes``) in boxes of
  :math:`\pm` ``chebyshev_nsigma`` Fisher errors (default 3) around the best fit,
  clipped to the flat prior; Taylor in the other parameters at each node. The
  boxes act as hard priors while the surrogate is used.

Taylor suits well-constrained parameters; Chebyshev, wide posteriors or prior
edges (:math:`m_\nu`, :math:`w_0w_a` with weak data, redshift-error damping).
With a Chebyshev surrogate, the minimisation runs on a sequence of surrogates
in shrinking boxes (``chebyshev_minimizer_stages``, default
``[['fixed', 3], [1.5, 3], [0.5, 3]]``: a fixed box, then :math:`\pm1.5\sigma`
and :math:`\pm0.5\sigma` of the previous Fisher matrix, 3 nodes per parameter).

Two checks report the accuracy of the surrogate in the run output:

* ``bestfit_check: True``: the exact :math:`\chi^2` at each best fit;
* ``reweight: {boltzmann: 'same', thin: 10}``: importance weights of the chain
  against the exact posterior, with the effective sample size and the shift
  of the means in units of the posterior width (and its noise).

Minimisers and samplers
-----------------------

Minimisers: ``minuit`` (MIGRAD), ``minuit_jax`` (MIGRAD with JAX gradients,
one fused value-and-gradient program), ``adam`` (optax), ``scipy.optimize``.

Samplers: ``nuts`` (BlackJAX NUTS with window adaptation; ``num_chains``
chains vmapped into one jitted program, whitened by the Fisher matrix at the
starting point; options ``num_samples``, ``num_warmup``, ``target_accept``,
``seed``; split :math:`\hat R` and effective sample sizes in the extras),
``emcee``, ``zeus``, ``mclmc`` (BlackJAX), ``nautilus``, ``fisher`` (Gaussian draws from the Fisher matrix) and ``fisher_hessian``.

LSS likelihoods
---------------

PyBird includes two example configurations that fit the full shape of
:math:`P_0` and :math:`P_2` with Alcock–Paczynski distortions and the survey window.

* **BOSS DR12** (``data/eftboss/likelihood_config/boss_pk_eth_4sky.yaml``)
  fits LOWZ and CMASS in the North and South Galactic Caps over
  :math:`0.01 \le k \le 0.20\,h\,{\rm Mpc}^{-1}` (``eth`` basis).
  ``demo/run.ipynb`` selects CMASS North.
* **DESI DR1** (``data/desi_dr1/likelihood_config_v1/ALL.yaml``) fits BGS,
  LRG1–LRG3, ELG2 and QSO over :math:`0.02 \le k \le 0.20\,h\,{\rm Mpc}^{-1}`
  (``westcoast`` basis) jointly with post-reconstruction BAO
  (``with_bao_rec: True``). ``inference/desi_dr1_pact_mnu.ipynb`` adds Planck
  and ACT.

CMB likelihoods
---------------

``cmb: {preset, free, fiducial, gauss_prior, data_path}`` adds CMB likelihoods
evaluated with the same cosmology, in the same JAX program (``pybird.cmb``).
They are ported to JAX from their `Cobaya <https://cobaya.readthedocs.io>`_
implementations (Torrado & Lewis, arXiv:2005.05290), whose data files they read:

* Planck 2018 low-:math:`\ell` TT and plik_lite (Planck Collaboration,
  arXiv:1907.12875); low-:math:`\ell` EE from SRoll2 (Pagano et al.,
  arXiv:1908.09856) or SimAll (arXiv:1907.12875);
* Planck PR4 CamSpec (Rosenberg, Gratton & Efstathiou, arXiv:2205.10869);
* ACT DR6 CMB-only, ACT-lite (Louis et al., arXiv:2503.14452);
* ACT DR6 + Planck PR4 lensing (Madhavacheril et al., arXiv:2304.05203;
  Qu et al., arXiv:2304.05202; Carron, Mirmelstein & Lewis, arXiv:2206.07773).

Presets: ``'p_act'`` (default; the P-ACT combination of Louis et al.: Planck
low-:math:`\ell` TT and EE, plik_lite cut at :math:`\ell = 1000` in TT and 600 in
TE, EE, ACT DR6 CMB-only and the lensing), ``'pr4'`` (Planck low-:math:`\ell`,
CamSpec and the lensing) and ``'pr4_act'`` (CamSpec up to :math:`\ell = 2000`
in TT and 1000 in TE, EE, with ACT-lite above). The CMB nuisances
(``tau_reio``, ``A_act``, ``P_act``, ...) follow the EFT parameters in the
parameter vector and never enter the LSS surrogate. Data: the cobaya packages'
data folder (``data_path``, ``$PYBIRD_CMB_DATA`` or
``$COBAYA_PACKAGES_PATH/data``), installed with ``cobaya-install``; the ACT-lite
file is converted once with ``sacc`` (extra ``[cmb]``).

Precision
---------

``x64: False`` runs JAX in float32: 1.7–1.8 times faster than float64 on CPU
(`timing notebook <https://github.com/pierrexyz/pybird/blob/master/demo/timing.ipynb>`_);
accuracy in :ref:`single-precision`. Validate float32 against float64 in
units of the posterior width before relying on it.
