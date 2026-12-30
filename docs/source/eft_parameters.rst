EFT parameters
==============

PyBird's default basis of EFT parameters, ``eth``, follows D'Amico et al.
(arXiv:2211.17130). The bispectrum requires it; the power spectrum alone can
also use the legacy bases ``eftoflss``, ``westcoast``, ``eastcoast`` and ``pbj``.

Required parameters
-------------------

The parameters to supply to ``Correlator.get(bias)`` depend on the requested
output. With :math:`b_i = \mathtt{Bb}i`, :math:`c_i = \mathtt{Bc}i`,
:math:`d_i = \mathtt{Bd}i`, :math:`e_i = \mathtt{Be}i` and
:math:`e_2^P = \mathtt{ce2}`, define the sets

.. math::

   \begin{aligned}
   &\mathcal B_P = \{b_1, b_2, b_3, b_5, b_8\}, \qquad \mathcal B_B = \{b_1, \dots, b_{11}\},\\
   &\mathcal C_P = \{c_1, \dots, c_4\}, \qquad \mathcal C_R = \{c_1, c_5, c_6, c_7, c_8\}, \qquad \mathcal C_S = \{c_1, \dots, c_{14}\},\\
   &\mathcal S_P = \{e_1, e_2\}, \qquad \mathcal S_R = \{d_1, d_2, e_1, e_2, e_5, e_6, e_7, e_8\}, \qquad \mathcal S_S = \{d_1, d_2, d_3, e_1, \dots, e_{12}\}:
   \end{aligned}

the biases of the power spectrum and of the bispectrum, the counterterms of
the power spectrum and of the bispectrum in real and in redshift space, and the
stochastic coefficients likewise.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Output
     - Real space
     - Redshift space
   * - ``mPk``
     - :math:`\{c_1\}` (1)
     - :math:`\mathcal C_P` (4)
   * - ``bPk``
     - :math:`\mathcal B_P + \{c_1\} + \mathcal S_P` (8)
     - :math:`\mathcal B_P + \mathcal C_P + \mathcal S_P + \{e_2^P\}` (12)
   * - ``mBk``
     - :math:`\mathcal C_R` (5)
     - :math:`\mathcal C_S` (14)
   * - ``bBk``
     - :math:`\mathcal B_B + \mathcal C_R + \mathcal S_R` (24)
     - :math:`\mathcal B_B + \mathcal C_S + \mathcal S_S` (40)
   * - ``mPk,mBk``
     - :math:`\mathcal C_R` (5)
     - :math:`\mathcal C_S` (14)
   * - ``bPk,bBk``
     - :math:`\mathcal B_B + \mathcal C_R + \mathcal S_R` (24)
     - :math:`\mathcal B_B + \mathcal C_S + \mathcal S_S + \{e_2^P\}` (41)

The numbers of parameters are in parentheses; ``+`` is the union. For matter,
the biases are fixed internally and the stochastic terms vanish. In redshift
space, :math:`d_3` enters only the bispectrum quadrupoles: with the bispectrum
monopole alone (the default ``bk_multipole``), it is not required (39 and 40
parameters). ``real_space=True`` sets :math:`f = 0` and keeps only the
monopoles.

All the parameters except :math:`b_1`, :math:`b_2` and :math:`b_5` enter the
model linearly and can be marginalised analytically (``marg_gauss`` priors in
a likelihood). The exact lists for a configured correlator are

.. code-block:: python

   print(correlator.eft_parameters_list)        # required keys
   print(correlator.gauss_eft_parameters_list)  # those that can be marginalised analytically

Inactive parameters omitted from the dictionary default to zero, and extra keys
are accepted. Some parameters enter only in combination: the power spectrum
depends on :math:`b_3 + 15b_8`, and its stochastic monopole on
:math:`e_2 + \tfrac12(k_m/k_r)^2 e_2^P`, which the quadrupole breaks.

Normalisation
~~~~~~~~~~~~~

All the parameters are dimensionless. Powers of :math:`k` are divided by the
same powers of :math:`k_m` (``km``) for the real-space counterterms and
stochastic terms (:math:`\mathcal C_R`, :math:`\mathcal S_R`), and of
:math:`k_r` (``kr``) for those renormalising products with the velocity:
:math:`e_2^P`, :math:`c_2`–:math:`c_4`, :math:`c_9`–:math:`c_{14}`, :math:`d_3`,
:math:`e_3`, :math:`e_4`, :math:`e_9`–:math:`e_{12}`. Stochastic terms are
divided by powers of the number density :math:`\bar n` (``nd``).

Options
~~~~~~~

* ``with_bk_tree_level=True``: the matter bispectrum needs no parameter; the
  galaxy bispectrum needs :math:`b_1, b_2, b_5, d_1, e_1, e_5`.
* ``with_bk_nnlo=True`` adds ``Bnnlo1``, ``Bnnlo2`` (redshift space only).
* ``with_nnlo_counterterm=True`` adds the power-spectrum NNLO counterterms
  (``cr4``, ``cr6``; ``ct`` in ``eastcoast`` and ``pbj``).
* See :doc:`extended_models` for primordial non-Gaussianity. Check
  ``eft_parameters_list`` for the parameters of all enabled terms, including
  the mixed one-loop stochastic bispectrum.

Legacy power-spectrum bases
---------------------------

.. list-table::
   :header-rows: 1

   * - Basis / output
     - Real space
     - Redshift space
   * - ``eftoflss`` / ``mPk``
     - ``cct``
     - ``cct, cr1, cr2``
   * - ``eftoflss`` / ``bPk``
     - ``b1, b2, b3, b4, cct, ce0, ce1``
     - ``b1, b2, b3, b4, cct, cr1, cr2, ce0, ce1, ce2``
   * - ``westcoast`` / ``mPk``
     - ``cct``
     - ``cct, cr1, cr2``
   * - ``westcoast`` / ``bPk``
     - ``b1, c2, b3, c4, cct, ce0, ce1``
     - ``b1, c2, b3, c4, cct, cr1, cr2, ce0, ce1, ce2``
   * - ``eastcoast`` / ``mPk``
     - ``c0``
     - ``c0, c2, c4``
   * - ``eastcoast`` / ``bPk``
     - ``b1, bt2, bG2, bGamma3, c0, ce0, ce1, ce2``
     - ``b1, bt2, bG2, bGamma3, c0, c2, c4, ce0, ce1, ce2``
   * - ``pbj`` / ``mPk``
     - ``c0``
     - ``c0, c2, c4``
   * - ``pbj`` / ``bPk``
     - ``b1, bt2, bG2, bGamma3, c0, ce0, ce1, ce2``
     - ``b1, bt2, bG2, bGamma3, c0, c2, c4, ce0, ce1, ce2``

In ``westcoast``, :math:`c_2` and :math:`c_4` are biases, not counterterms.

Conversion from ``eth``
~~~~~~~~~~~~~~~~~~~~~~~

Write :math:`B_i = \mathtt{Bb}i`, :math:`C_i = \mathtt{Bc}i`, :math:`E_i = \mathtt{Be}i`
and :math:`s = \mathtt{ce2}`, and define

.. math::

   b = B_1, \quad d = B_2, \quad g = B_3 + 15B_8, \quad q = B_5, \qquad
   a = -\frac{C_1}{k_m^2}, \quad u = \frac{fC_2 - \frac12 f^2C_4}{k_r^2}, \quad v = -\frac{f^2C_3}{2k_r^2},

so that the counterterm is
:math:`P_{\rm ct}(k,\mu) = 2k^2P_{\rm lin}(k)(b + f\mu^2)(a + u\mu^2 + v\mu^4)`.
Then:

* ``eftoflss``:

  .. math::

     (b_1, b_2, b_3, b_4) = (b, d, g, q), \qquad
     (c_{\rm ct}, c_{r1}, c_{r2}) = \left(-C_1,\ fC_2 - \tfrac12 f^2C_4,\ -\tfrac12 f^2C_3\right), \qquad
     (c_{\epsilon0}, c_{\epsilon1}, c_{\epsilon2}) = \left(E_1,\ E_2,\ \frac{3s}{2f}\right);

* ``westcoast``: the counterterms of ``eftoflss``, and

  .. math::

     (b_1, c_2, b_3, c_4) = \left(b,\ \frac{d+q}{\sqrt2},\ g,\ \frac{d-q}{\sqrt2}\right), \qquad
     (c_{\epsilon0}, c_{\epsilon1}, c_{\epsilon2}) = \left(E_1,\ E_2 + \frac{k_m^2}{2k_r^2}s,\ s\right);

* ``eastcoast``:

  .. math::

     b_1 = b, \quad b_{\mathcal G_2} = \frac27(d - b), \quad
     b_{\Gamma_3} = \frac{g - b - 15b_{\mathcal G_2}}{6}, \quad
     b_{t2} = 2q + 7b_{\mathcal G_2}, \qquad
     (c_{\epsilon0}, c_{\epsilon1}, c_{\epsilon2}) = \left(E_1,\ E_2,\ \frac{3s}{2}\right),

  .. math::

     \begin{aligned}
     c_0 &= -\left[ba + \frac{bu + fa}{3} + \frac{bv + fu}{5} + \frac{fv}{7}\right],\\
     c_2 &= -\frac{3}{2f}\left[\frac23(bu + fa) + \frac47(bv + fu) + \frac{10}{21}fv\right],\\
     c_4 &= -\frac{35}{8f^2}\left[\frac{8}{35}(bv + fu) + \frac{24}{77}fv\right],
     \end{aligned}

  from the multipoles of the counterterm, which are
  :math:`-2k^2P_{\rm lin}\,(c_0, \tfrac23 fc_2, \tfrac{8}{35}f^2c_4)` in this basis
  (whose counterterms include the scales).

* ``pbj`` (arXiv:2207.14784, eq. 2.9): the biases and stochastic
  coefficients of ``eastcoast``, with the counterterm
  :math:`-2k^2P_{\rm lin}(k)\,(c_0 + c_2f\mu^2 + c_4f^2\mu^4)` not projected on
  the multipoles, so that its coefficients follow from those of ``eastcoast``:

  .. math::

     c_0^{\rm pbj} = c_0 - \frac f3 c_2 + \frac{3}{35}f^2c_4, \qquad
     c_2^{\rm pbj} = c_2 - \frac67 fc_4, \qquad
     c_4^{\rm pbj} = c_4.

All four reproduce the stochastic multipoles
:math:`P_{{\rm st},0} = [E_1 + E_2k^2/k_m^2 + sk^2/(2k_r^2)]/\bar n` and
:math:`P_{{\rm st},2} = sk^2/(k_r^2\bar n)`. The ``eastcoast`` and ``pbj`` counterterms match
:math:`\ell = 0, 2, 4` only (the ``eth`` counterterm also has an :math:`\ell = 6`
part). The conversions depend on :math:`f` (and, for ``eastcoast`` and ``pbj``, on the
bias and the scales), so they do not map priors one to one; they assume the
same cosmology and scales, :math:`f \ne 0`, and no NNLO, PNG or tidal-alignment
terms. ``demo/eft_basis_conversion.ipynb`` checks them numerically.
