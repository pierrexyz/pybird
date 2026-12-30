Bispectrum: bases and operations
================================

PyBird computes the one-loop galaxy bispectrum in redshift space,

.. math::

   B = B_{211} + \left(B_{222} + B_{321}^{(I)} + B_{321}^{(II)} + B_{411}
       + B_{\rm ct} + B_\epsilon\right),

as a sum of bias-independent templates multiplied by EFT parameters
(:doc:`eft_parameters`). Every operation on this page is linear and acts on
each template separately in ``Correlator.compute()``; ``get()`` then only
contracts the templates with the EFT parameters. The derivations, the
accuracy tests behind each default and the references are in the PyBird
bispectrum paper; the numerical settings, cached operators and timings are in
:doc:`numerics`.

The operations run in this order:

1. tree level and loops, from the precomputed loop matrices;
2. IR resummation;
3. UV and IR subtractions;
4. Alcock–Paczynski distortion;
5. rotation to the requested basis (SH or TripoSH);
6. survey window, or binning, or interpolation to the output triangles.

Angular bases
-------------

With :math:`\mu_i = \hat k_i\cdot\hat n` the cosine between side :math:`i` and the
line of sight, the native PyBird output are the Legendre multipoles

.. math::

   B_\ell^{\mu_i}(k_1,k_2,k_3) = \frac{2\ell+1}{4\pi}\int{\rm d}^2\hat n\,
   \mathcal P_\ell(\mu_i)\,B(k_1,k_2,k_3,\mu_1,\mu_2), \qquad i = 1, 2, 3,

with :math:`B_0 \equiv B_0^{\mu_i}` and the three quadrupoles
:math:`B_2^{\mu_i}`, also written :math:`Q_i`. The quadrupoles transform
covariantly under permutations of the sides,
:math:`B_\ell^{\mu_i}(k_{\sigma(1)},k_{\sigma(2)},k_{\sigma(3)}) = B_\ell^{\mu_{\sigma(i)}}(k_1,k_2,k_3)`,
so they coincide on bins with equal sides (:math:`B_2^{\mu_1} = B_2^{\mu_2}` if
:math:`k_1 = k_2`): when several quadrupoles are analysed jointly, drop these
duplicates to keep the covariance invertible. The spherical-harmonic (SH) and
TripoSH bases are linear rotations of the Legendre multipoles:

.. list-table::
   :header-rows: 1
   :widths: 18 32 30 20

   * - ``bk_basis``
     - Multipoles
     - Option
     - Coordinates
   * - ``'legendre'`` (default)
     - :math:`B_0`, :math:`B_2^{\mu_i}`
     - ``bk_multipole``: ``{'l': 0, 'mu_i': 1}``, ``{'l': 2, 'mu_i': i}``
     - ``k123`` (3, N), optionally ``k123_eff``
   * - ``'sh'``
     - :math:`\widetilde B_{(\ell,m)}`, :math:`(\ell,m) = (0,0), (2,0), (2,1), (2,2)`
     - ``bk_sh_multipole``: ``{'l': ..., 'm': ...}``
     - ``k123``, optionally ``k123_eff``
   * - ``'tripoSH'``
     - :math:`B_{\ell_1\ell_2L}`, :math:`L = 0, 2`, :math:`\ell_1+\ell_2+L` even
     - ``bk_tripoSH_multipole``: ``{'l1': ..., 'l2': ..., 'L': ...}``
     - ``k12`` (2, N), optionally ``k12_eff``

Triangles are sorted, :math:`k_1 \le k_2 \le k_3`, so a quadrupole along the
largest side is ``{'l': 2, 'mu_i': 3}``. With ``real_space=True`` only the
monopole is computed, in any basis. The perturbative model is truncated at
:math:`\ell \le 2`: the loops, counterterms and stochastic terms are computed as
:math:`(B_0, B_2^{\mu_1}, B_2^{\mu_2}, B_2^{\mu_3})`; only the tree level is
evaluated with its full angular dependence when an operation needs it (AP,
anisotropic IR resummation).

Spherical harmonics
~~~~~~~~~~~~~~~~~~~

With :math:`\hat k_1` along the polar axis and :math:`\hat k_2` in the positive
:math:`xz` half-plane,

.. math::

   B(k_1,k_2,k_3,\hat n) = \sum_\ell \sqrt{\frac{4\pi}{2\ell+1}}
   \sum_{m=-\ell}^{\ell} \widetilde B_{(\ell,m)}(k_1,k_2,k_3)\,Y_\ell^m(\hat n),
   \qquad \widetilde B_{(\ell,-m)} = (-1)^m \widetilde B_{(\ell,m)},

and the :math:`\widetilde B_{(\ell,m)}` are real; PyBird returns
:math:`m \ge 0`. With :math:`x_{12} = \hat k_1\cdot\hat k_2 = (k_3^2-k_1^2-k_2^2)/(2k_1k_2)`,
:math:`s = \sqrt{1-x_{12}^2}`, :math:`a = (k_1 + k_2x_{12})/k_3` and
:math:`b = k_2 s/k_3`, the monopoles coincide,
:math:`\widetilde B_{(0,0)} = B_0`, and the quadrupoles are related by

.. math::

   \begin{pmatrix} B_2^{\mu_1}\\ B_2^{\mu_2}\\ B_2^{\mu_3}\end{pmatrix}
   =
   \begin{pmatrix}
   1 & 0 & 0\\
   \mathcal P_2(x_{12}) & -\sqrt6\,x_{12}s & \sqrt{3/2}\,s^2\\
   \mathcal P_2(a) & -\sqrt6\,ab & \sqrt{3/2}\,b^2
   \end{pmatrix}
   \begin{pmatrix} \widetilde B_{(2,0)}\\ \widetilde B_{(2,1)}\\ \widetilde B_{(2,2)}\end{pmatrix}.

The matrix is inverted triangle by triangle
(``pybird.bk_harmonics.legendre_to_sh_matrix``; ``sh_to_legendre_matrix`` for
the map above). On flattened triangles (:math:`s = 0`) the :math:`m > 0`
components vanish, and they are set to zero there. Unlike the Legendre
multipoles, the SH components mix under permutations of the sides, so they are
rotated on the internal sorted grid and relabelled at the output triangles.

TripoSH
~~~~~~~

The tripolar spherical harmonics of Sugiyama et al. (arXiv:1803.02132) expand
the bispectrum on rotation-invariant functions of
:math:`(\hat k_1, \hat k_2, \hat n)`,

.. math::

   B(\mathbf k_1,\mathbf k_2,\hat n) = \sum_{\ell_1\ell_2L} B_{\ell_1\ell_2L}(k_1,k_2)\,
   \mathcal S_{\ell_1\ell_2L}(\hat k_1,\hat k_2,\hat n),
   \qquad B_{\ell_1\ell_2L}(k_1,k_2) = B_{\ell_2\ell_1L}(k_2,k_1),

so the dependence on :math:`k_3`, i.e. on :math:`x_{12}`, becomes the indices
:math:`(\ell_1,\ell_2)`. For the monopole,
:math:`B_{\ell\ell0}(k_1,k_2) = \frac{2\ell+1}{2}\int_{-1}^1{\rm d}x\,\mathcal P_\ell(x)\,B_0(k_1,k_2,k_3(x))`
with :math:`k_3(x)^2 = k_1^2+k_2^2+2k_1k_2x`; for :math:`L = 2` the same integral
runs over the SH quadrupoles weighted by spherical harmonics in :math:`x`
(paper, appendix A). PyBird evaluates it with 128 Gauss–Legendre nodes in
:math:`x` on the pairs :math:`k_1 \le k_2` of a grid of the
:math:`(k_1,k_2)` square, fills :math:`k_1 > k_2` by the exchange symmetry
(projecting the partner of an asymmetric multipole, e.g. :math:`B_{202}` for
:math:`B_{022}`, even when it is not requested), and splines the result in 2D
to the requested pairs.

Example
~~~~~~~

.. code-block:: python

   import numpy as np
   from pybird.correlator import Correlator

   k123 = np.array([[0.04, 0.06], [0.06, 0.08], [0.08, 0.10]])   # (3, Ntriangles), k1 <= k2 <= k3
   N = Correlator({'output': 'bBk', 'bk_basis': 'sh',
                   'bk_sh_multipole': [{'l': 0, 'm': 0}, {'l': 2, 'm': 0}, {'l': 2, 'm': 1}, {'l': 2, 'm': 2}],
                   'k123': k123, 'with_bk_tree_level': True})
   N.compute({'kk': kk, 'pk_lin': pk_lin, 'f': f})
   B = N.get(eft_params)                                          # (4, 2), in the requested order

Loops
-----

The linear power spectrum inside the loop integrals is decomposed on
:math:`N = 16` massive propagators with complex masses (Anastasiou et al.,
arXiv:2212.07421), :math:`P_{\rm lin}(q) \simeq \sum_\alpha c_\alpha f_\alpha(q)`,
so that each loop is a contraction of precomputed loop matrices with the
coefficients, e.g.

.. math::

   B_{222}(k_1,k_2,k_3) \simeq \sum_{\alpha,\beta,\gamma} c_\alpha c_\beta c_\gamma\,
   M_{222}^{\alpha\beta\gamma}(k_1,k_2,k_3),

where the symmetry of :math:`c_\alpha c_\beta c_\gamma` restricts the sum to
ordered triples (816 instead of 4096).

The matrices tabulate the loops at the triangles of a fixed loop grid (see
`Triangle grids and interpolation`_) and are downloaded once
(:doc:`installation`). The fit does not resolve the BAO wiggles, which the
loop kernels smear out anyway; the external power spectra multiplying the loop
integrals (as in :math:`B_{321}` and :math:`B_{411}`) are exact. The power
spectrum uses complex power laws instead (FFTLog, :math:`N = 256`).

Renormalisation: the :math:`k^0` (zero-lag) pieces of the loops are removed,
so that :math:`\langle\delta_g\rangle = 0` (``with_bk_uvsub_tadpole``, default
on), and the :math:`k^2` pieces are kept with the UV cutoff sent to infinity
(``renorm_cutoff = -1``, default; a positive value subtracts the
:math:`k^2` UV limits above that scale, in both spectra; full subtraction,
``0``, removes physical IR pieces and should be avoided).

IR resummation
--------------

The linear power spectrum is split into a smooth and an oscillating part,
:math:`P_{\rm lin} = P_{\rm nw} + P_{\rm w}` (Gaussian filter in
:math:`\log k`, ``bk_resum_smoothing='gaussian'``, or ``'dst'``), and the BAO
wiggles are damped with

.. math::

   \Sigma^2_{\rm tot}(\mu) = \left[1 + f\mu^2(2+f)\right]\Sigma^2
     + f^2\mu^2(\mu^2-1)\,\delta\Sigma^2,

.. math::

   \Sigma^2 = \frac{1}{6\pi^2}\int_0^\infty{\rm d}p\,P_{\rm lin}(p)\,e^{-p^2/\Lambda^2}
   \left[1 - j_0(p\ell_{\rm BAO}) + 2j_2(p\ell_{\rm BAO})\right],
   \qquad
   \delta\Sigma^2 = \frac{1}{2\pi^2}\int_0^\infty{\rm d}p\,P_{\rm lin}(p)\,e^{-p^2/\Lambda^2}
   j_2(p\ell_{\rm BAO}),

with :math:`\ell_{\rm BAO} \simeq 108\,h^{-1}{\rm Mpc}` and
:math:`\Lambda = 1\,h\,{\rm Mpc}^{-1}`. At tree level, each leg is replaced by

.. math::

   P_{\rm lin}(k_i) \to P_{\rm nw}(k_i)
   + \left[1 + k_i^2\Sigma^2_{\rm tot}(\mu_i)\right]e^{-k_i^2\Sigma^2_{\rm tot}(\mu_i)}P_{\rm w}(k_i),

where the factor :math:`1 + k_i^2\Sigma^2_{\rm tot}` compensates the damping
already contained in the loops (it is absent with ``with_bk_tree_level``). In
the loops, counterterms and stochastic terms, each external power spectrum
(at most two distinct ones per term) is damped by
:math:`e^{-k_i^2\Sigma^2_{\rm tot}(\mu_i)}`, while the internal lines stay
undamped. ``bk_resum_method='aniso'`` (default) uses the damping of each leg:
the terms with zero, one or two oscillating external spectra are separated, and
each is damped by a :math:`4\times4` operator on
:math:`(B_0, B_2^{\mu_1}, B_2^{\mu_2}, B_2^{\mu_3})` built by angular quadrature.
``'iso'`` uses the angle average
:math:`\bar\Sigma^2 = [1 + f(2+f)/3]\,\Sigma^2 - \tfrac{2}{15}f^2\delta\Sigma^2`
on every leg, and is about a quarter faster. The power spectrum is resummed
exactly in configuration space.

Triangle grids and interpolation
--------------------------------

The templates are computed on internal grids of sorted triangles and splined to
the triangles that the next operation needs. Sorted triangles are mapped onto
the unit cube :math:`(x, y, z)`, with the angle coordinate

.. math::

   y = \frac{k_3-k_2}{k_1} \xrightarrow{k_1 \ll k_2} \hat k_1\cdot\hat k_2,

which resolves squeezed triangles at every scale. The Legendre grids
(:math:`k_3 \le k_{\max}`) use

.. math::

   k_3 = 2k_{\min} + x\,(k_{\max} - 2k_{\min}), \qquad
   k_1 = k_{\min} + z\left(\frac{k_3}{1+y} - k_{\min}\right), \qquad k_2 = k_3 - y\,k_1,

and the TripoSH grids (:math:`k_1, k_2 \le k_{\max}`, so
:math:`k_3 \le 2k_{\max}`)

.. math::

   k_2 = k_{\min} + x\,(k_{\max} - k_{\min}), \qquad
   k_1 = k_{\min} + z\,(k_2 - k_{\min}), \qquad k_3 = k_2 + y\,k_1.

Every boundary of the triangle domain is a face of the cube (:math:`y = 0`:
:math:`k_2 = k_3`; :math:`y = 1`: flattened; :math:`z = 1`: :math:`k_1 = k_2`),
so the templates have no kink inside the cube and cubic splines converge
(not-a-knot, identical on both backends). There are two grids:

* the **tree-level grid** (3943 triangles for the Legendre default, about one node
  per :math:`0.01\,h\,{\rm Mpc}^{-1}` along each side to resolve the BAO),
  on which every template ends up;
* the **loop grid** (748 triangles), fixed by the loop matrices: only the loop
  integrals with the external power spectra stripped off are splined, since
  they are smooth, and they are multiplied by the exact external spectra on the
  tree-level grid. The contractions with an external :math:`P(k_1)` carry a
  dipole :math:`\propto (\hat k_1\cdot\hat k_2)\,k_2/k_1` that cancels only in
  the sum, so :math:`(k_1/k_2)` times them is splined instead.

Queries at unsorted triangles (bins, windows) are sorted, interpolated, and
their quadrupoles relabelled by the permutation rule above. ``bk_accboost=2``
refines both grids (:doc:`numerics`).

Alcock–Paczynski distortion
---------------------------

With ``with_bk_ap``, the wavenumbers and cosines :math:`(k, \mu)` measured in
the fiducial cosmology are related to those of the model, :math:`(p, \nu)`, by

.. math::

   p = \frac{k}{\alpha_\perp}\left[1 + \mu^2(F^{-2}-1)\right]^{1/2}, \qquad
   \nu = \frac{\mu}{F}\left[1 + \mu^2(F^{-2}-1)\right]^{-1/2}, \qquad
   F = \frac{\alpha_\parallel}{\alpha_\perp},

with :math:`\alpha_\parallel = H^{\rm fid}/H` and
:math:`\alpha_\perp = D_A/D_A^{\rm fid}` (in :math:`h^{-1}{\rm Mpc}`; ``qpar``,
``qperp`` in the code). The tree level is projected exactly,

.. math::

   B_\ell^{\mu_i}\Big|_{\rm AP} = \frac{2\ell+1}{4\pi(\alpha_\parallel\alpha_\perp^2)^2}
   \int_{-1}^1{\rm d}\mu\int_0^{2\pi}{\rm d}\phi\,\mathcal P_\ell(\mu_i)\,
   B(p_1,p_2,p_3;\nu_1,\nu_2,\nu_3),

by Gauss–Legendre quadrature on :math:`\mu \in [0, 1]`,
:math:`\phi \in [-\pi/2, \pi/2]`. The other templates, known only through their
four multipoles, take the isotropic dilation
:math:`\alpha = (\alpha_\parallel\alpha_\perp^2)^{1/3}` exactly and the
anisotropy :math:`\beta = \ln(\alpha_\parallel/\alpha_\perp)` to first order,

.. math::

   B_a\Big|_{\rm AP} = \alpha^{-6}\left[B_a + \beta R_a\right]_{k_i \to k_i/\alpha},
   \qquad
   R_0 = -\frac{2}{15}\sum_i(\partial_i + 2)\,B_2^{\mu_i},
   \qquad
   R_{B_2^{\mu_i}} = 2B_0 + \frac27 B_2^{\mu_i} - \frac23\sum_j(\partial_j + 2)\,T_{ij},

where :math:`\partial_i = \partial/\partial\ln k_i` and
:math:`T_{ij} = 5\langle\mathcal P_2(\mu_i)\mathcal P_2(\mu_j)B\rangle` are the
cross-quadrupoles truncated at :math:`\ell \le 2`: with
:math:`c_{ij} = \hat k_i\cdot\hat k_j` and :math:`h` the third side,
:math:`T_{ii} = B_0 + \frac27 B_2^{\mu_i}` and

.. math::

   T_{ij} = \mathcal P_2(c_{ij})B_0 - \frac27\left(B_2^{\mu_i} + B_2^{\mu_j}\right)
   + \frac{3c_{ij}}{7}\left[\frac{k_h^2}{k_ik_j}B_2^{\mu_h} - \frac{k_i}{k_j}B_2^{\mu_i}
   - \frac{k_j}{k_i}B_2^{\mu_j}\right], \qquad i \ne j.

The derivatives come from the splines on the grid; since an isotropic dilation
leaves :math:`y` invariant and moves :math:`x` alone, they factorise into
one-dimensional operators, applied to all templates at once.

Survey window
-------------

A window is a mixing matrix from the Legendre multipoles :math:`B_i` at input
triangles :math:`\mathbf p` (labelled sides, not sorted) to the measured
multipoles :math:`B_a` in the bins :math:`\mathbf k`, all weights included:

.. math::

   B_a(\mathbf k) = \sum_{i,\mathbf p} M_{ai}(\mathbf k,\mathbf p)\,B_i(\mathbf p).

At set-up, PyBird composes it with the spline from the tree-level grid, so the
convolution is one precomputed contraction per template. Input triangles with
sides above ``bk_survey_mask_pmax`` (default: the largest output side
+ 0.1 :math:`h\,{\rm Mpc}^{-1}`) are dropped. Pass the window as
``bk_survey_mask`` (``arr_k``, ``arr_p``, ``mat_kp``, ``input_multipoles``,
``output_multipoles``), or store it in the data file under
``<sky>/bBk/survey_mask`` (``ReadWrite.write_bk``); ``mat_kp`` may be the path
of an HDF5 file, read lazily, for matrices larger than memory. A window
replaces the binning. TripoSH windows have their own format; SH windows are not
supported.

Binning
-------

With ``with_bk_binning``, the theory is averaged over the triangle bins
(:math:`\Delta k` from ``bk_binsize``, inferred from ``k123`` if absent, or shell
``edges`` in ``bk_binning``):

.. math::

   B_\ell^{\mu_i}\Big|_{\rm bin} = \frac{1}{V_{\rm bin}}
   \int_{k_{1,-}}^{k_{1,+}}{\rm d}k_1\,k_1^2\int_{k_{2,-}}^{k_{2,+}}{\rm d}k_2\,k_2^2
   \int_{x_-}^{x_+}{\rm d}x\,B_\ell^{\mu_i}(k_1,k_2,k_3(x)),
   \qquad x_\pm = \frac{k_{3,{\rm hi/lo}}^2 - k_1^2 - k_2^2}{2k_1k_2},

with :math:`k_{3,{\rm lo}} = \max(|k_1-k_2|, k_{3,-})`,
:math:`k_{3,{\rm hi}} = \min(k_1+k_2, k_{3,+})`, and :math:`V_{\rm bin}` the same
integral without :math:`B`. It is evaluated by Gauss–Legendre quadrature, with
the integration domain split along the closure lines
:math:`k_1 + k_2 = k_{3,\pm}`, :math:`|k_1 - k_2| = k_{3,\pm}` and at the
isosceles planes, where the integrand has kinks. For a periodic box
(``bk_binning: {'boxsize': L}``), the ``'radial'`` scheme puts the two first
legs on the discrete wavenumbers of the box modes; the exact average over the
closed triangles of modes can be supplied as a window matrix. TripoSH outputs
are binned over :math:`(k_1, k_2)` pairs.

Without binning or window, the templates are interpolated to ``k123_eff``
(or ``k123``). In a likelihood, only the bins kept by the scale cuts are
computed (``with_bk_output_trim``, default on).
