Installation
============

PyBird needs Python 3.12 or later.

From PyPI
---------

.. code-block:: bash

   pip install pybird-lss            # NumPy backend
   pip install "pybird-lss[jax]"     # with JAX

From the repository
-------------------

The repository holds the latest version, together with the notebooks
(``demo/``, ``inference/``) and the likelihood data (``data/``):

.. code-block:: bash

   git clone https://github.com/pierrexyz/pybird.git
   cd pybird
   pip install -e ".[jax]"

The core installation brings NumPy, SciPy, h5py, PyYAML, `fftlog-lss
<https://pypi.org/project/fftlog-lss/>`_ (≥ 0.1.4), platformdirs, emcee and
iminuit, together with the tools to run the notebooks, the tests and this
documentation (Jupyter, matplotlib, getdist, pytest, Sphinx).

Optional extras
~~~~~~~~~~~~~~~

Extras combine, as in ``pip install -e ".[jax,cmb]"``.

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Extra
     - Adds
   * - ``jax``
     - The JAX backend (jit, vmap, automatic differentiation), also needed by
       the bundled emulator of the one-loop power spectrum and by the Bonici
       emulators; interpax, equinox; the minimiser ``adam`` (optax) and the
       samplers ``nuts``, ``mclmc`` (BlackJAX), ``nautilus``, ``zeus``, NumPyro.
   * - ``cobaya``
     - The Cobaya likelihood ``pybird.cobaya.PyBirdLikelihood`` (see
       :ref:`cobaya-interface`).
   * - ``camb``
     - CAMB as the Boltzmann code (``boltzmann: 'camb'``).
   * - ``cmb``
     - ``sacc``, to convert the ACT DR6 CMB-only data once (the CMB
       likelihoods themselves are part of PyBird; their data come from
       ``cobaya-install``, see :doc:`inference`).

Choosing the backend
~~~~~~~~~~~~~~~~~~~~

The backend is chosen before any PyBird object is created; objects created
before a switch keep their backend.

.. code-block:: python

   from pybird.config import set_jax_enabled
   set_jax_enabled(False)              # NumPy (default)
   set_jax_enabled(True)               # JAX, float64
   set_jax_enabled(True, x64=False)    # JAX, float32 (see :ref:`single-precision`)

``set_jax_enabled(True)`` also switches on JAX's persistent compilation cache,
so that a large program (e.g. the one-loop bispectrum likelihood) compiles once
per machine.

JAX on GPUs
~~~~~~~~~~~

PyBird runs on any device JAX supports. For NVIDIA GPUs, install the CUDA build
of JAX after PyBird, following the `JAX installation guide
<https://docs.jax.dev/en/latest/installation.html>`_, e.g.

.. code-block:: bash

   pip install -U "jax[cuda12]"

A single PyBird evaluation is small, so GPUs pay off mainly for vectorised
evaluations (``vectorize``, NUTS chains). The Apple-silicon backend
(``jax-mps``) is float32 only and slower than the CPU here; see
:ref:`single-precision`.

Bispectrum loop matrices
------------------------

The one-loop bispectrum reads precomputed loop matrices, one file per Legendre
component (monopole and three quadrupoles), for each bispectrum basis
(release ``loop-matrices-v1``):

.. list-table::
   :header-rows: 1
   :widths: 25 55 20

   * - Basis
     - Files
     - Size
   * - Legendre and SH (default)
     - ``Mbisp_l0mu0_k3slope_12_7_9.h5``, ``Mbisp_l2mu{1,2,3}_k3slope_12_7_9.h5``
       (``bk_accboost=2``: ``k3slope_12_7_10``)
     - 4 × ~170 MiB
   * - TripoSH
     - ``Mbisp_l0mu0_k2axis_13_6_12.h5``, ``Mbisp_l2mu{1,2,3}_k2axis_13_6_12.h5``
       (``bk_accboost=2``: ``k2axis_14_6_12``)
     - 4 × ~195 MiB

A missing file is downloaded the first time a one-loop bispectrum is set up.
To install them beforehand:

.. code-block:: bash

   pybird-download-matrices                         # all files
   pybird-download-matrices --basis legendre_v4     # the default Legendre matrices only
   pybird-download-matrices --list                  # registered files
   pybird-download-matrices --source-dir <folder>   # files already downloaded by hand

The files come from the release `loop-matrices-v1
<https://github.com/pierrexyz/pybird/releases/tag/loop-matrices-v1>`_; another
host can be given with ``--base-url`` or ``PYBIRD_LOOP_MATRIX_BASE_URL``. The
installer (also ``python -m pybird.loop_matrices``) checks the size and SHA256
of each file against ``pybird/data/loop_matrices.json`` and replaces stale
copies. The power spectrum and the tree-level bispectrum need no external file.
Other loop matrices can be passed with ``bk_loop_matrix_path``.

Caches and environment variables
--------------------------------

PyBird keeps its caches in the user cache directory
(``~/Library/Caches/pybird/`` on macOS, ``~/.cache/pybird/`` on Linux):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Content
     - Location, control
   * - Loop matrices
     - ``loop_matrices/``; ``pybird-download-matrices --cache-dir`` for another place.
   * - Bispectrum operators (grid to bins, windows, TripoSH;
       ``Mbisp_grid_to_*.h5``, built with SciPy at set-up and shared by both
       backends)
     - The cache root. ``pybird-clear-cache [--days N] [--dry-run]`` removes
       them, or only those unused for ``N`` days; they are rebuilt when needed.
   * - JAX compilation cache
     - ``jax/``; ``PYBIRD_JAX_CACHE`` = another directory, or ``''`` to switch it off.
   * - Bonici emulators (downloaded from Zenodo, SHA256-checked)
     - ``emulators/``; ``PYBIRD_EMULATOR_DIR`` = another directory.
   * - CMB likelihood data
     - The cobaya packages' data folder: ``cmb: data_path``,
       ``PYBIRD_CMB_DATA``, or ``$COBAYA_PACKAGES_PATH/data``.

Boltzmann codes
---------------

PyBird takes a linear power spectrum from the user, or computes it with one of
these engines (``boltzmann`` in a run configuration, ``cosmo_module`` in
``Correlator.compute``):

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Engine
     - Installation
     - Notes
   * - ``'class'``
     - ``pip install classy``
     - `CLASS <http://class-code.net/>`_; with massive neutrinos, the
       power spectrum of cold dark matter and baryons.
   * - ``'camb'``
     - extra ``camb``
     - `CAMB <https://camb.info/>`_ behind the CLASS interface (CLASS
       parameter names).
   * - ``'hi_class'``
     - ``hiclassy``, the Python wrapper of `hi_class <https://github.com/miguelzuma/hi_class_public>`_, built from its repository
     - Modified gravity (EFTofDE) with its own linear power spectrum.
   * - ``'Symbolic'``
     - included
     - Analytic fit of `Symbolic-Pk <https://github.com/DeaglanBartlett/symbolic_pofk>`_,
       flat :math:`w_0w_a`\ CDM, massive neutrinos; JAX-differentiable.
   * - ``'bonici'``
     - extra ``jax``; the networks are downloaded on first use
     - The `emulators of M. Bonici et al. <https://github.com/CosmologicalEmulators>`_
       (ACE background and growth, Mapse linear power spectrum, Capse CMB spectra), :math:`m_\nu w_0w_a`\ CDM;
       JAX-differentiable.
   * - ``'CPJ'``, ``'CPJ_custom'``
     - `CosmoPower-JAX <https://github.com/dpiras/cosmopower-jax>`_
     - JAX-differentiable; ``'CPJ_custom'`` uses the massive-neutrino models
       (see ``inference/README.md``).
   * - ``'baccoemu'``
     - ``pip install baccoemu``
     - The `BACCO <https://bacco.dipc.org/emulator.html>`_ linear emulator.

With a JAX-differentiable engine the whole likelihood can be differentiated
and jitted, which the gradient-based minimiser ``minuit_jax`` and the sampler
``nuts`` need. Emulators extrapolate silently outside their training boxes.

Testing the installation
------------------------

From the repository root:

.. code-block:: bash

   python -m pytest                          # fast suite
   python -m pytest -m slow                  # expensive numerical and integration tests
   python -m pytest -m "slow or not slow"    # everything
   python -m pytest tests/test_correlator.py # one component

Tests that need an optional extra or CLASS are skipped when these are missing,
and the one-loop bispectrum tests download the loop matrices on first use. The
fast suite takes about a minute: when adding tests, mark as ``slow`` anything that
takes more than a few seconds and keep small structural checks unmarked
(``tests/README.md`` maps the test files).

.. _cobaya-interface:

Running with Cobaya
-------------------

``pybird.cobaya.PyBirdLikelihood`` is a `Cobaya <https://cobaya.readthedocs.io>`_
likelihood component (extra ``cobaya``; CLASS from ``cobaya-install`` or
``pip install classy``). Input files for DESI DR1 and BOSS DR12 are in
``cobaya/input/``, e.g. DESI DR1 full shape + BAO with its six tracers:

.. code-block:: bash

   cobaya-run cobaya/input/pybird_desi_dr1_kp_fs_bao_ALL.yaml

The options of the component are described in ``cobaya/README.md``.

Running with MontePython
------------------------

To run with `MontePython 3 <https://github.com/brinckmann/montepython_public>`_, once PyBird is installed as above:

* copy the likelihood folders `montepython/likelihoods/eftboss <https://github.com/pierrexyz/pybird/tree/master/montepython/likelihoods/eftboss>`_ (BOSS DR12) and/or `efteboss <https://github.com/pierrexyz/pybird/tree/master/montepython/likelihoods/efteboss>`_ (eBOSS DR16 QSO), and `bbn_prior`, into ``montepython_public/montepython/likelihoods/``;
* copy the data folders `data/eftboss <https://github.com/pierrexyz/pybird/tree/master/data/eftboss>`_ and/or `data/efteboss <https://github.com/pierrexyz/pybird/tree/master/data/efteboss>`_ into ``montepython_public/data/``;
* run from ``montepython_public/`` with one of the parameter files of `montepython/input <https://github.com/pierrexyz/pybird/tree/master/montepython/input>`_ (``eftboss.param``, ``efteboss.param``, ``eftboss+efteboss.param``).

The EFT parameters sampled by MontePython are named ``<name>_<sky>``, with the sky names of the likelihood configuration (``b1_cmass_ngc``, ``c2_lowz_sgc``, ``b1_ngc``, ...); the others are marginalised analytically. A name that matches no sky raises an error at start-up.
