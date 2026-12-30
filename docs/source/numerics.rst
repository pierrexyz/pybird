Numerics and performance
========================

This page gives the numerical settings of the bispectrum operations described
in :doc:`bispectrum`, how accurate they are, what is cached, what each step
costs, and the accuracy of single precision.

Accuracy target
---------------

Each operation was tuned on a *design bank* of 10 000 tree-level redshift-space
bispectra :math:`(B_0, B_2^{\mu_1}, B_2^{\mu_2}, B_2^{\mu_3})` at :math:`z = 0.6`,
on the 805 triangle bins of width :math:`\Delta k = 0.01\,h\,{\rm Mpc}^{-1}`
between 0.01 and 0.20 (and on bins of 0.02), with :math:`b_1`, :math:`b_2`,
:math:`b_5` and :math:`f` drawn over wide ranges. The error of an operation is
:math:`\Delta\chi^2 = \Delta B^T C^{-1}\Delta B` against a converged reference,
with the Gaussian covariance :math:`C` of a Stage IV volume
(:math:`50\,{\rm Gpc}^3`, :math:`\bar n = 3\times10^{-4}\,h^3{\rm Mpc}^{-3}`); for
the operations on the loops, it is rescaled by the size of the loop relative to
the total. The target is :math:`\Delta\chi^2 < 0.25` for 90% of the bank, which
keeps parameter shifts below :math:`0.5\sigma` even if all the errors project
on one parameter; the median is about four times smaller.

The whole chain was then validated on 2000 one-loop bispectra drawn over
cosmologies and EFT parameters, for a Stage IV survey of seven redshift bins
between :math:`z = 0.1` and 2: :math:`\Delta\chi^2 < 0.14` for 90% of the bank in
every redshift bin (median at most 0.03). The paper gives the details.

Default settings
----------------

.. list-table::
   :header-rows: 1
   :widths: 22 46 32

   * - Operation
     - Default (option)
     - :math:`\Delta\chi^2`, 90th percentile
   * - Tree-level grid, Legendre
     - (20, 11, 18) nodes, 3943 triangles (``bk_accboost=2``: (23, 12, 19), 5226)
     - 0.135 (0.046) at :math:`\Delta k = 0.01`; 0.077 (0.028) at 0.02
   * - Tree-level grid, TripoSH
     - (27, 11, 23), 6589 triangles (``bk_accboost=2``: (29, 12, 26), 8748)
     - 0.11 (0.048), whole chain
   * - Loop grid, Legendre
     - (12, 7, 9), 748 triangles (``bk_accboost=2``: (12, 7, 10), 831)
     - ≈ 0.15 (≈ 0.09)
   * - Loop grid, TripoSH
     - (13, 6, 12), 870 triangles (``bk_accboost=2``: (14, 6, 12), 942)
     - ≈ 0.16 (≈ 0.13)
   * - TripoSH 2D spline
     - 45 nodes per axis of the :math:`(k_1, k_2)` square, nodes :math:`0.85u + 0.15u^2`
     - 0.007
   * - Binning
     - Gauss–Legendre :math:`(n_k, n_x) = (3, 3)` per panel; TripoSH pairs :math:`4\times4`
     - 0.008 at :math:`\Delta k = 0.02`
   * - Tree-level AP
     - Gauss–Legendre :math:`(n_\mu, n_\phi) = (4, 7)`
     - 0.006 at :math:`\beta = 0.05`
   * - Linear AP
     - first order in :math:`\beta`, input :math:`\ell \ge 4` neglected
     - set by the :math:`\ell \le 2` truncation for :math:`|\beta| \lesssim 0.02`; doubles at :math:`|\beta| = 0.05`
   * - Anisotropic IR damping
     - :math:`(n_\nu, n_\phi) = (3, 5)` angular nodes
     - 0.081, against 0.066 for the :math:`\ell \le 2` truncation alone
   * - Window
     - input triangles on a grid of step :math:`\Delta p = 0.005\,h\,{\rm Mpc}^{-1}`
     - within the target

The grid nodes are optimised per axis (``bk_common.TREE_GRID``,
``bk_common.LOOP_GRID``, laws of ``bk_common.grid_nodes``): nearly uniform
along the outer side (about one node per :math:`0.01\,h\,{\rm Mpc}^{-1}`, set by
the BAO wiggles at tree level), clustered towards the isosceles, flattened and
squeezed faces along :math:`y` and :math:`z`, and, for the loop grids, without
interior node below :math:`k \simeq 0.02`, where bins hold few modes. The
internal grids span :math:`10^{-3} \le k \le 0.21\,h\,{\rm Mpc}^{-1}`
(``bk_kmin``, ``bk_kmax``); ``set()`` raises ``bk_kmax`` to cover the data, the
bins or the window inputs, and the loops are clipped beyond the range of the
loop matrices.

Cached operators
----------------

``Correlator.set()`` builds linear operators once, with SciPy on both backends,
and ``compute()`` contracts each template with them:

* **grid to bins** (Legendre binning), one per internal grid
  (``Mbisp_grid_to_bin_<digest>.h5``, 60–85 MB for the tree-level grid);
* **TripoSH chain**: 3D spline, relabelling, :math:`x` projection, 2D spline and
  bins or window outputs, fused into one operator per grid
  (``Mbisp_grid_to_tSH_<digest>.h5``, up to 0.6 GB for six binned multipoles);
* **window**: the window matrix composed with the spline of the tree-level grid
  (``Mbisp_grid_to_window_<digest>.h5``).

They are cached on disk, keyed by content (every new bin set, cut or window adds
files); ``pybird-clear-cache --days 30`` removes those unused for 30 days. Their
cost is set-up time only, so the quadrature and spline settings above do not
slow down ``compute()``.

Under JAX, the loop matrices are passed to the compiled programs as arguments
rather than embedded in them (``JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS``, set by
``pybird.config``: import PyBird before JAX), which keeps the compilation memory
low. ``set_jax_enabled(True)`` also switches on JAX's persistent compilation
cache.

Timing
------

Apple M4 Max (16 cores, 64 GB), Python 3.13, NumPy 2.4, SciPy 1.17, JAX 0.10 (CPU,
float64), measured by the `timing notebook
<https://github.com/pierrexyz/pybird/blob/master/demo/timing.ipynb>`_, one process
per measurement. Settings: :math:`z = 0.6`, the 805 triangle bins (190 TripoSH
pairs) of :math:`\Delta k = 0.01` with centres from 0.015 to 0.195, binned, IR
resummation on:

* **A**: one loop, :math:`(B_0, B_2^{\mu_3})`, AP;
* **B**: as A, tree level;
* **C**: one loop, TripoSH :math:`B_{000}, B_{202}`, AP;
* **D**: as A, without AP.

The calls are ``compute()`` + ``get()`` (median and standard deviation over
cosmologies); the peak memory is that of the JAX process, compilation included.

.. list-table::
   :header-rows: 1

   * -
     - set-up, cold / warm cache (s)
     - NumPy call (ms)
     - JAX compilation (s)
     - jitted call (ms)
     - peak memory (GB)
   * - A
     - 6.9 / 4.8
     - 199 ± 17
     - 6.9
     - 69 ± 4
     - 4.7
   * - B
     - 2.5 / 0.5
     - 57 ± 1
     - 3.4
     - 25 ± 2
     - 2.5
   * - C
     - 16.0 / 6.0
     - 294 ± 8
     - 6.5
     - 131 ± 6
     - 5.3
   * - D
     - 6.8 / 4.8
     - 172 ± 1
     - 2.6
     - 57 ± 3
     - 3.9

``get()`` alone takes 0.05–0.15 ms. Of the NumPy ``compute()`` of
:math:`P_0 + P_2 + B_0 + B_2^{\mu_3}` (239 ms), the one-loop bispectrum takes
about two thirds (loop-matrix contraction 48 ms, product with the external
spectra and IR damping 43 ms, splines, subtractions and counterterms 36 ms),
its linear AP 32 ms and its window 15 ms; the power-spectrum loop 22 ms.

.. _single-precision:

Single precision (float32)
--------------------------

The JAX backend runs in float64 by default, or in float32:

.. code-block:: python

   from pybird.config import set_jax_enabled
   set_jax_enabled(True, x64=False)  # before creating any PyBird object

Later calls without ``x64`` (inside ``Run`` or the Cobaya likelihood) keep the
precision chosen; in a run configuration, ``x64: False`` selects float32.

**Accuracy.** Over every path tested, float32 changes the :math:`\chi^2` by a few
:math:`10^{-2}` at most, against :math:`\Delta\chi^2 = 1` for a one-sigma shift.
Differences to float64 at a reference point and one to two posterior widths away
along each cosmological parameter:

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Path
     - PT challenge P0+P2+B0, one loop
     - DESI LRG1, one-loop TripoSH with window
   * - Model and marginalised likelihood (no surrogate)
     - :math:`|\Delta\chi^2| \le 0.04`
     - :math:`\le 0.004`
   * - Chebyshev surrogate (``chebyshev: all``)
     - :math:`\le 0.02`
     - :math:`\le 0.005`
   * - Taylor surrogate by ``jacfwd`` (``Symbolic``)
     - :math:`\le 0.06`
     -
   * - Likelihood with the H measure
     - :math:`\le 0.03`
     - :math:`\le 0.008`
   * - Debiasing shift (F and H)
     - :math:`\le 0.006\,\sigma`
     -
   * - Fisher errors (relative)
     - :math:`2\times10^{-4}`
     - :math:`10^{-4}`

The differences vary smoothly over the posterior (by :math:`\lesssim 0.05` in
:math:`\chi^2` over :math:`\pm2\sigma`), so the parameter shifts stay below
:math:`0.02\,\sigma`. The exception is the Taylor surrogate with CLASS: its
finite-difference derivatives amplify the float32 rounding
(:math:`\Delta\chi^2` up to 0.3). In float32, use the Chebyshev surrogate, or a
JAX-differentiable Boltzmann code. Validate float32 against float64 in units of
the posterior width before relying on it.

What keeps float32 accurate: the marginalised :math:`\chi^2` and the Fisher
matrix are least-squares problems solved by QR on the whitened templates, never
by the normal equations (the precision matrix spans about 17 decades, from the
power-spectrum and bispectrum units); the fit of the linear power spectrum in
the loops is solved by QR too; and set-up-time closed forms that under- or
overflow in float32 (counterterm kernels :math:`\propto k^{-16}` at
:math:`k \sim 10^{-3}`) are built in float64 and then cast.

**Speed.** On CPU, float32 roughly halves the cost (PT challenge P0+P2+B0 at one
loop, Chebyshev surrogate, Apple-silicon laptop):

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * -
     - float64
     - float32
   * - One jitted log-likelihood
     - 0.70 ms
     - 0.35 ms
   * - Vectorised, 448 points
     - 0.118 ms / point
     - 0.055 ms / point
   * - Building the surrogate (CLASS + PyBird at the nodes)
     - 54 s
     - 51 s

**Apple GPU.** The Metal backend ``jax-mps`` runs PyBird in float32 only. It is
slower than the CPU here (2.2 ms for one log-likelihood, 0.15 ms per point
vectorised): every jitted call costs at least 0.15 ms, and its linear algebra is
slow (the batched QR of the marginalisation takes 0.13 ms per point, against
0.03 ms on CPU). Once installed, ``jax-mps`` becomes JAX's default device, so
float64 runs need ``JAX_PLATFORMS=cpu``.
