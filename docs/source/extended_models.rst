Extended models
===============

Primordial non-Gaussianities
----------------------------

A primordial bispectrum contributes directly to the tree-level galaxy
bispectrum and changes how galaxies respond to long-wavelength fluctuations
(D'Amico et al., arXiv:2201.11518). The response adds the bias operators
:math:`f_{\rm NL} b_\psi \psi` and :math:`f_{\rm NL} b_{\psi\delta}\psi\delta`.
For a primordial potential :math:`\phi`, define :math:`\psi=(k/k_{\rm M})^\beta\phi` and
:math:`\delta_{\rm lin}=\mathcal M(k)\phi`. The leading power-spectrum correction is

.. math::

   \Delta P(k,\mu) \propto f_{\rm NL}\,b_\psi\,(b_1+f\mu^2)
   \left(\frac{k}{k_{\rm M}}\right)^\beta
   \frac{P_{\rm lin}(k)}{\mathcal M(k)}, \qquad \mathcal M(k)\propto k^2 T(k).

The local shape (``lo``) has :math:`\beta=0`, giving a :math:`k^{-2}` bias on
large scales. The equilateral (``eq``) and orthogonal (``or``) shapes have
:math:`\beta=2`. The contributions are linear in each amplitude, so shapes
can be combined.

Primordial bispectrum
~~~~~~~~~~~~~~~~~~~~~

At tree level, the three linear galaxy fields inherit the bispectrum
:math:`B_\phi` of the primordial potential. Before IR resummation and
projection, their direct contribution in redshift space is

.. math::

   B_{111}^{\rm prim} = B_\phi(k_1,k_2,k_3)
   \prod_{i=1}^3 \left[(b_1+f\mu_i^2)\,\mathcal M(k_i)\right],
   \qquad \mu_i=\hat k_i\cdot\hat n.

This term survives when :math:`b_\psi=b_{\psi\delta}=0`. The two response
operators give additional contributions to :math:`B_{211}`.

For the scale-invariant templates :math:`P_\phi(k)=A_\phi/k^3`, write
:math:`K=k_1k_2k_3` and :math:`k_t=k_1+k_2+k_3`. PyBird uses

.. math::

   B_\phi = \frac{A_\phi^2}{K^2}\sum_s f_{\rm NL}^s S_s, \qquad
   \begin{aligned}
   S_{\rm lo} &= 2\,(k_1^3+k_2^3+k_3^3)/K,\\
   S_{\rm eq} &= 6\,\Delta/K,\\
   S_{\rm or} &= 6\left[(1+p)\,\Delta/K-p\,\Gamma^3/K^2\right],
   \end{aligned}

where :math:`\Delta=\prod_i(k_t-2k_i)`,
:math:`\Gamma=(k_t^2-2\sum_i k_i^2)/3` and :math:`p=8.52`. For example,
the local term is :math:`2f_{\rm NL}^{\rm lo}[P_\phi(k_1)P_\phi(k_2)+{\rm cyc.}]`.

Since :math:`P_{\rm lin}=\mathcal M^2 P_\phi`, PyBird evaluates the matter
bispectrum for each shape at unit amplitude as

.. math::

   \frac{1}{3}\left[W_{123}P_{\rm lin}(k_1)P_{\rm lin}(k_2)+{\rm cyc.}\right],
   \qquad W_{123}=\frac{S_s}{k_3^2}
   \frac{\mathcal M(k_3)}{\mathcal M(k_1)\mathcal M(k_2)}.

``Fnl.W123`` computes the kernel for the first pair. With IR resummation,
PyBird damps the wiggles on both power-spectrum legs before projecting
onto the multipoles described in :doc:`bispectrum`.

Configuration
~~~~~~~~~~~~~

Set ``with_fnl=True`` and, for example, ``fnl_shape=['lo', 'eq']``. Pass
``fnl_lo`` and ``fnl_eq`` to ``get()`` with the :doc:`eft_parameters`.
CLASS and ``Symbolic`` supply :math:`\mathcal M`. For direct inputs, pass
``alphain={'k (h/Mpc)': kk, 'alpha': M}`` to ``compute()``.

By default PyBird derives both biases from ``Bb1`` and ``Bb5`` assuming
spherical collapse (:math:`\delta_c=1.686`) and a universal mass function.
With ``with_bfnl_from_collapse=False``, supply two multipliers per shape,
e.g. ``db1fnl_lo`` and ``db2fnl_lo``. Unity recovers the default.

Modified gravity
----------------

On flat :math:`w_0w_a`\ CDM backgrounds, PyBird supports scale-independent
modifications of gravity in the quasi-static limit. The linear, quadratic
and cubic couplings :math:`(\mu,\mu_2,\mu_{22})` of the generalised Poisson
equation enter the growth equations. General relativity (GR) corresponds
to :math:`(1,0,0)`.

Select the model with ``mg`` in ``Correlator.set()`` and pass its amplitudes
to ``compute()``. Unspecified amplitudes default to zero.

* ``mg='eftofde'`` selects the effective field theory of dark energy (EFTofDE)
  with :math:`\alpha_M=0` and
  :math:`\alpha_i(a)=\alpha_{i0}\,\Omega_{\rm DE}(a)/\Omega_{\rm DE,0}`.
  The present-day amplitudes are ``alpha_B0``, ``alpha_T0``, ``alpha_V10``
  and ``alpha_V20`` (arXiv:1712.02782, 2503.04602).
* ``mg='ndgp'`` selects the normal branch of DGP gravity with
  ``sqrt_Omega_rc`` = :math:`\sqrt{\Omega_{rc}}` (arXiv:2211.12523).

Both models enable exact time dependence for the one-loop power spectrum
and tree-level bispectrum. The bispectrum loops retain Einstein–de Sitter
kernels. With a GR Boltzmann engine, PyBird applies the growth corrections

.. math::

   P_{\rm lin} \to P_{\rm lin}\left(\frac{D_{\rm MG}}{D_{\rm GR}}\right)^2,
   \qquad f \to f + f_{\rm MG} - f_{\rm GR}.

For EFTofDE, PyBird checks scalar stability at each exact evaluation. When
using a surrogate, restrict the priors to the stable region. The optional
``hi_class`` engine supplies the modified linear spectrum directly.
Joint fits with the CMB require this engine and ``taylor: False``
(:doc:`inference`).
