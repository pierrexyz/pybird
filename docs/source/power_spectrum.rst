Power spectrum: multipoles and operations
=========================================

PyBird computes the one-loop galaxy power spectrum in redshift space (``bPk``),

.. math::

   P(k,\mu) = (b_1 + f\mu^2)^2 P_{\rm lin}(k)
             + P_{22} + P_{13} + P_{\rm ct} + P_\epsilon,

with :math:`\mu = \hat k\cdot\hat n` and :math:`P_{13}` including both
permutations. As for the :doc:`bispectrum`, ``Correlator.compute()`` applies
the operations below to each template and ``get()`` contracts them with the
:doc:`eft_parameters`.

Multipoles
----------

.. math::

   P_\ell(k) = \frac{2\ell+1}{2}\int_{-1}^1 {\rm d}\mu\,
   \mathcal P_\ell(\mu)\,P(k,\mu), \qquad \ell = 0, 2, 4.

``multipole`` counts the rows returned by ``get()``. The default, ``2``, gives
:math:`(P_0,P_2)`. Use ``3`` to include :math:`P_4`, ``1`` for the monopole
alone, or ``real_space=True`` for the monopole at :math:`f=0`. PyBird keeps
:math:`P_4` internally whenever an operation mixes it into lower multipoles.

Loops
-----

FFTLog expands :math:`P_{\rm lin}(q)` in complex power laws
:math:`c_n q^{\nu_n}` (``NFFT = 256 * fftaccboost``, 256 by default).
With :math:`u_n(k) = c_n k^{\nu_n}`, each loop template reduces to a
contraction with a precomputed matrix,

.. math::

   P_{22}(k) = k^3 \sum_{m,n} u_m(k) M_{22}^{mn} u_n(k), \qquad
   P_{13}(k) = k^3 P_{\rm lin}(k) \sum_n M_{13}^n u_n(k).

PyBird subtracts the constant part of :math:`P_{22}`. A positive
``renorm_cutoff`` also subtracts the :math:`k^2` UV contributions above
that scale (default ``-1``, infinite cutoff).

IR resummation
--------------

With ``with_resum=True`` (default), PyBird multiplies the correlation-function
templates by powers of the displacement correlators :math:`X(s), Y(s)`,
uses spherical Bessel transforms to return to Fourier space and mixes
the multipoles with coefficients that depend on :math:`f`. By default this
uses the full correlation function for ``bPk`` and only the BAO peak for
``bCf`` (``optiresum=True``).

Alcock–Paczynski distortion
---------------------------

With ``with_ap``, PyBird uses the same mapping
:math:`(k,\mu)\to(p,\nu)` as the :doc:`bispectrum` and projects

.. math::

   P_\ell^{\rm AP}(k) = \frac{2\ell+1}{\alpha_\parallel\alpha_\perp^2}
   \int_0^1 {\rm d}\mu\,\mathcal P_\ell(\mu)
   \sum_{\ell'=0,2,4} P_{\ell'}(p)\,\mathcal P_{\ell'}(\nu)

by Gauss–Legendre quadrature. ``with_redshift_smearing`` multiplies the
integrand by :math:`D^2(k\mu)` in observed coordinates.

Survey window and binning
-------------------------

* ``with_survey_mask`` applies :math:`P_a(k) = \sum_{\ell,p} M_{a\ell kp} P_\ell(p)`.
  Supply :math:`p` and :math:`M` as ``survey_mask_arr_p`` and
  ``survey_mask_mat_kp``. The window includes binning.
* Otherwise, ``with_binning`` averages each multipole over shells with weight
  :math:`k^2\,{\rm d}k`. For a periodic box, ``binning={'boxsize': L}``
  averages over the discrete modes and their directions.
* Without either, PyBird interpolates to ``xdata`` if supplied.

Finally, ``with_wedge`` rotates the output multipoles with ``wedge_mat_wl``.
