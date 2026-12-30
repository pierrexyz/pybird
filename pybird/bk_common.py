from pybird.module import *
from pybird.common import Common

AP_MULTIPOLES = [{'l': 0, 'mu_i': 1}] + [{'l': 2, 'mu_i': i} for i in (1, 2, 3)]

def internal_multipoles(multipoles, with_ap=False, with_binning=False):
    """Internal Legendre components: the requested ones first, then those needed internally (with_binning: binning_multipoles; with_ap (AP, smearing or
    aniso IR resummation, which mix the L <= 2 components): all four of AP_MULTIPOLES, B0 and Q1, Q2, Q3)"""
    result = binning_multipoles(multipoles) if with_binning else [dict(m) for m in multipoles]
    if with_ap:
        if any(m['l'] not in (0, 2) for m in result):
            raise ValueError('Linear bispectrum AP supports l=0 and l=2 components.')
        for component in AP_MULTIPOLES:
            if component not in result:
                result.append(dict(component))
    return result

def binning_multipoles(multipoles):
    """The requested components, plus the quadrupoles along all three legs if one is requested: needed to restore the leg labels after sorting the bin nodes."""
    result = [dict(m) for m in multipoles]
    if any(m['l'] == 2 for m in result):
        for leg in (1, 2, 3):
            if not any(m['l'] == 2 and m['mu_i'] == leg for m in result):
                result.append({'l': 2, 'mu_i': leg})
    return result

def legendre_permutation_indices(k123, input_multipoles, output_multipoles=None):
    """Indices (Nout, Nt) of the input components, evaluated on the sorted triangles, giving each output component at the labelled triangles k123 (3, Nt): the
    quadrupole along a labelled leg is the sorted-leg quadrupole of its rank (l = 0 and l = 2 only)."""
    if output_multipoles is None: output_multipoles = input_multipoles
    k123 = asarray(k123).reshape(3, -1)
    ranks = argsort(argsort(k123, axis=0), axis=0)
    internal = {(m['l'], m['mu_i']): i for i, m in enumerate(input_multipoles)}
    indices = []
    for multipole in output_multipoles:
        ell, leg = multipole['l'], multipole['mu_i']
        if ell == 0:
            if (ell, leg) not in internal:
                raise ValueError(f"Missing internal Legendre component {multipole}")
            indices.append(zeros_like(ranks[0]) + internal[(ell, leg)])
        elif ell == 2:
            if leg not in (1, 2, 3):
                raise ValueError(f"Invalid quadrupole leg {leg}; expected 1, 2, or 3")
            missing = [i for i in (1, 2, 3) if (2, i) not in internal]
            if missing:
                raise ValueError(f"Missing internal l=2 leg components {missing}")
            by_rank = array([internal[(2, i)] for i in (1, 2, 3)])
            indices.append(by_rank[ranks[leg - 1]])
        else:
            raise ValueError("Legendre interpolation supports l=0 and l=2 multipoles only")
    return stack(indices)

def grid_spline(nodes, values, method='cubic'):
    """SciPy interpolator on a regular grid, values ``(*grid, *out)``, called as ``f(points, nu=None)``; cubic: the not-a-knot B-spline of RegularGridInterpolator, solved exactly axis by axis (its iterative solve is slow and only ~1e-5 accurate)"""
    from scipy.interpolate import RegularGridInterpolator, make_interp_spline, NdBSpline
    nodes = tuple(np.asarray(a) for a in nodes)
    if method != 'cubic': return RegularGridInterpolator(nodes, values, method=method, bounds_error=False, fill_value=None)
    splines, c = [make_interp_spline(a, np.eye(len(a)), k=3) for a in nodes], np.asarray(values)
    for i, s in enumerate(splines): c = np.moveaxis(np.tensordot(s.c, c, axes=(1, i)), 0, i) # 1D coefficient operators, one axis at a time
    return NdBSpline(tuple(s.t for s in splines), c, 3)

def _bspline_basis(t, x):
    """Span start (Nq,) and the 4 non-zero cubic B-splines of the knots t with their derivative, (2, Nq, 4), at x (Nq,) (de Boor; the end pieces extrapolate)"""
    import jax
    i = clip(searchsorted(t, x, side='right') - 1, 3, t.shape[0] - 5)
    def N(x):
        left, right, N = [None] + [x - t[i + 1 - j] for j in (1, 2, 3)], [None] + [t[i + j] - x for j in (1, 2, 3)], [ones_like(x)]
        for j in (1, 2, 3):
            saved, Nj = zeros_like(x), []
            for r in range(j): temp = N[r] / (t[i + r + 1] - t[i + 1 - j + r]); Nj.append(saved + right[r + 1] * temp); saved = left[j - r] * temp # denominator right + left = a knot difference: free of x (written with x, its higher-order jacfwd gave NaN in float32)
            N = Nj + [saved]
        return stack(N, axis=-1)
    return i - 3, stack(jax.jvp(N, (x,), (ones_like(x),)))

_SPLINE_EVAL = []
def _spline_eval(c, ts, q, nus):
    """Values ``(len(nus), Nq, *out)`` of the d-dimensional cubic spline with coefficients c ``(*grid, *out)`` and knots ts at q (d, Nq), per derivative order nu in nus (d-tuples).
    Jitted once at module level (compiled per shape, not per spline: eager calls do not retrace); a loop over the ``4**d`` stencil offsets keeps one ``(Nq, *out)`` gather in memory"""
    if not _SPLINE_EVAL:
        import jax
        def ev(c, ts, q, nus):
            d, bases = len(ts), [_bspline_basis(t, x) for t, x in zip(ts, q)]
            def body(j, outs):
                offsets = [(j // 4**(d - 1 - a)) % 4 for a in range(d)]
                g = c[tuple(i + o for (i, _), o in zip(bases, offsets))] # (Nq, *out)
                return tuple(o + prod(stack([w[n, :, a] for (_, w), n, a in zip(bases, nu, offsets)]), axis=0).reshape(-1, *[1] * (g.ndim - 1)) * g for o, nu in zip(outs, nus))
            return stack(jax.lax.fori_loop(0, 4**d, body, tuple(zeros((q.shape[1], *c.shape[d:]), dtype=c.dtype) for _ in nus)))
        _SPLINE_EVAL.append(jax.jit(ev, static_argnames='nus'))
    return _SPLINE_EVAL[0](c, ts, q, nus)

def grid_spline_jax(nodes, values):
    """JAX twin of grid_spline (cubic) on a d-dimensional grid: ``f(*q, nus)`` returns, per derivative order nu (d-tuple) in nus, values of shape ``(*q[0].shape, *out)``"""
    import jax
    from scipy.interpolate import make_interp_spline
    splines, c = [make_interp_spline(np.asarray(a), np.eye(len(a)), k=3) for a in nodes], values
    for i, s in enumerate(splines): c = moveaxis(jax.numpy.tensordot(array(s.c), c, axes=(1, i)), 0, i)
    ts, d = tuple(array(s.t) for s in splines), len(nodes)
    def f(*q, nus=None):
        outs = _spline_eval(c, ts, stack([x.reshape(-1) for x in q]), tuple(nus or ((0,) * d,)))
        return [o.reshape(*q[0].shape, *c.shape[d:]) for o in outs]
    return f

def snap_tied_legs(k123_eff, k123_cen, rtol=1e-12):
    """Effective sides of bins with tied centres (k1 = k2, k2 = k3) made exactly equal (their mean): equal by symmetry, apart from the closure quadrature of k3."""
    c, e = np.asarray(k123_cen, dtype=float).reshape(3, -1), np.array(k123_eff, dtype=float).reshape(3, -1)
    t12, t23 = np.abs(c[1] - c[0]) <= rtol * c[1], np.abs(c[2] - c[1]) <= rtol * c[2]
    for (i, j), t in (((0, 1), t12 & ~t23), ((1, 2), t23 & ~t12)): e[i, t] = e[j, t] = (e[i, t] + e[j, t]) / 2.
    e[:, t12 & t23] = e[:, t12 & t23].mean(axis=0)
    return array(e)

def symmetrise_tied_legs(values, k123, multipoles, rtol=1e-9):
    """Average the quadrupoles (l, mu_i) = (2, i) over sorted legs of equal length (k1 = k2, k2 = k3, to rtol): exact symmetry of B, which the angular quadrature
    and the one-sided spline derivatives on the k1 = k2 face break, and which makes the labels of tied legs (ranked by round-off) irrelevant.
    values (Ncomp, ..., Nt) on the sorted triangles k123 (3, Nt); unchanged unless the three quadrupoles are among the components."""
    q = [next((i for i, m in enumerate(multipoles) if m['l'] == 2 and m['mu_i'] == leg), None) for leg in (1, 2, 3)]
    if None in q: return values
    k = np.asarray(k123).reshape(3, -1)
    t12, t23 = np.abs(k[1] - k[0]) <= rtol * k[1], np.abs(k[2] - k[1]) <= rtol * k[2]
    if not (t12.any() or t23.any()): return values
    Q1, Q2, Q3 = values[q[0]], values[q[1]], values[q[2]]
    eq, a12, a23 = t12 & t23, (Q1 + Q2) / 2., (Q2 + Q3) / 2.
    Q = [where(eq, (Q1 + Q2 + Q3) / 3., where(t12, a12, Q1)), where(eq, (Q1 + Q2 + Q3) / 3., where(t12, a12, where(t23, a23, Q2))), where(eq, (Q1 + Q2 + Q3) / 3., where(t23, a23, Q3))]
    return stack([Q[q.index(i)] if i in q else values[i] for i in range(values.shape[0])])

def restore_legendre_symmetries(fn_ordered, input_multipoles, output_multipoles=None, symmetrise=False):
    """Wrap an ordered-triangle callable so its inputs retain their leg labels; symmetrise: quadrupoles averaged over tied legs (symmetrise_tied_legs, final outputs)."""
    if output_multipoles is None: output_multipoles = input_multipoles

    def fn_labelled(k123):
        k123 = asarray(k123).reshape(3, -1)
        indices = legendre_permutation_indices(k123, input_multipoles, output_multipoles)
        values = fn_ordered(sort(k123, axis=0))
        if symmetrise: values = symmetrise_tied_legs(values, np.sort(np.asarray(k123), axis=0), input_multipoles)
        shape = values.shape
        values = values.reshape(shape[0], -1, shape[-1])
        return values[
            indices[:, None, :],
            arange(values.shape[1])[None, :, None],
            arange(shape[-1])[None, None, :],
        ].reshape(len(output_multipoles), *shape[1:])

    return fn_labelled

class bk_Common(Common):
    """Bispectrum set-up shared by the engines (on top of Common): internal Legendre/SH/tripoSH components, active diagrams, internal triangle grids (tree-level _k123,
    loop grid _k123_low of the loop matrices) with their cube maps and splines, and the central/effective output triangles or (k1, k2) pairs."""
    def __init__(self, with_bk=False, k123_cen=None, k123_eff=None, bk_kmin=1.e-3, bk_kmax=0.21, bk_dk=0.01, bk_multipole=[{'l': 0, 'mu_i': 1}], 
                 with_bk_binning=False, 
                 with_bk_tripoSH=False, k12_cen=None, k12_eff=None, tripoSH_multipole=[{'l1': 0, 'l2': 0, 'L': 0}], 
                 with_bk_survey_mask=False, with_exact_tree_tripoSH=False, bk_loop_spline_method='cubic', bk_survey_mask_mono_only=False, bk_loop_grid=None, dk_k12=0.00475, bk_accboost=1,
                 with_bk_ap=False, with_bk_ap_method='tree:integral loop:linear', with_redshift_smearing=False, with_bk_resum_aniso=False, with_bk_tree_level=False, with_fnl=False, with_bk_nnlo=False, bk_merge_templates=False, bk_stoch_loop=None,
                 bk_basis=None, sh_multipole=None,
                 **kwargs):
        """k123_cen, k123_eff (3, Nt): central and effective sides of the Nt output triangles (default: the internal tree-level grid _k123 from bk_kmin, bk_kmax, bk_dk);
        k12_cen, k12_eff (2, Nt): the same for tripoSH (default: the internal pairs _k12); bk_loop_grid: 'pb_loop_grid' spec of the loop matrices (default LOOP_GRID)"""

        super().__init__(**kwargs) # pk stuff
        
        self.with_bk = with_bk
        
    
        if self.with_bk: 
            self.bk_basis = bk_basis or ('tripoSH' if with_bk_tripoSH else 'legendre')
            if self.bk_basis not in ('legendre', 'sh', 'tripoSH'):
                raise ValueError("bk_basis must be 'legendre', 'sh', or 'tripoSH'.")
            self.with_bk_sh = self.bk_basis == 'sh'
            if bk_basis is not None: with_bk_tripoSH = bk_basis == 'tripoSH'
            from pybird.bk_harmonics import SH_MULTIPOLES
            self.sh_multipole = [dict(m) for m in (sh_multipole if sh_multipole is not None else SH_MULTIPOLES[:1])]
            input_sh = self.sh_multipole
            if self.with_bk_sh:
                if (not self.sh_multipole or any(m not in SH_MULTIPOLES for m in self.sh_multipole)
                        or len({(m['l'], m['m']) for m in self.sh_multipole}) != len(self.sh_multipole)):
                    raise ValueError('SH multipoles must be unique; supported: (0,0), (2,0), (2,1), (2,2).')
                bk_multipole = AP_MULTIPOLES if any(m['l'] == 2 for m in input_sh) else AP_MULTIPOLES[:1]
            self.sh_internal_multipole = SH_MULTIPOLES if any(m['l'] == 2 for m in input_sh) else SH_MULTIPOLES[:1]

            self.N211 = 14
            self.N222 = 50
            self.N321_I = 86
            self.N321_II = 68
            self.N411 = 64
            self.Nctr1 = 40
            self.Nctr2 = 54
            self.Nstoch1 = 3
            self.Nstoch2 = 32
            self.Nnnlo1 = 10
            self.Nnnlo2 = 6

            # ---- Legendre / harmonic multipoles ----
            self.with_bk_binning = with_bk_binning
            self.with_bk_survey_mask = with_bk_survey_mask
            self.bk_survey_mask_mono_only = bk_survey_mask_mono_only
            self.bk_loop_spline_method = bk_loop_spline_method
            self.with_bk_ap, self.with_redshift_smearing = with_bk_ap, with_redshift_smearing
            self.with_bk_mixing = with_bk_ap or with_redshift_smearing or with_bk_resum_aniso # the L <= 2 components mix: all four internally, the requested ones at the output
            self.linear_ap_tree = with_bk_ap and with_bk_ap_method == 'linear'
            self.set_bk_diagrams(with_bk_tree_level, with_fnl, with_bk_nnlo, merge=bk_merge_templates, stoch_loop=bk_stoch_loop)
            self.bk_multipole_output = [dict(m) for m in bk_multipole]
            self.bk_multipole = internal_multipoles(
                bk_multipole, with_ap=with_bk_ap or with_redshift_smearing or with_bk_resum_aniso, # all mix the L <= 2 components
                with_binning=with_bk_binning and not with_bk_tripoSH and not with_bk_survey_mask,
            )
            self.Nl_bk = len(self.bk_multipole)

            # internal k123/xyz triples: low sampling (for loops), with the nodes of the loop matrices, from their 'pb_loop_grid' attribute (cube map, kmin, kmax, nodes, laws), by default LOOP_GRID
            s = self.bk_loop_grid = dict(bk_loop_grid or LOOP_GRID[bool(with_bk_tripoSH)][bk_accboost])
            if s.get('map') not in ('k3_slope', 'k2_axis'): raise ValueError(f"Unsupported loop grid {s}: the loop matrices must carry a 'pb_loop_grid' with a 'k3_slope' or 'k2_axis' map")
            self.bk_kmin_low, self.bk_kmax_low = s['kmin'], s['kmax']; self.k3_max_low = 2. * self.bk_kmax_low if s['map'] == 'k2_axis' else self.bk_kmax_low
            self.xyz_low, self._k123_low, self.p123_low, k64_low = get_xyz_k123(self.bk_kmin_low, self.bk_kmax_low, self.k3_max_low, tuple(grid_nodes(m, *law) for m, law in zip(s['nodes'], s['laws'])), s['map'], nudge=True, return_float64=True)
            self.grid_params_low = (self.bk_kmin_low, self.bk_kmax_low, self.k3_max_low, s['map'])

            # internal k123/xyz triples: high sampling ~ 5000 (for tree level), round(ratio * n) nodes per axis (bk_common.TREE_GRID); Legendre: the k3 slope map (k3 <= k12_max), TripoSH: the k2 axis map
            # (kmin <= k1 <= k2 <= k12_max)
            self.bk_kmin, self.bk_kmax, self.bk_dk = bk_kmin, bk_kmax, bk_dk
            self.k3_max = 2. * self.bk_kmax if with_bk_tripoSH else self.bk_kmax
            self.n, g = int(round((self.bk_kmax-self.bk_kmin) / self.bk_dk)), TREE_GRID[bool(with_bk_tripoSH)]
            self.grid_params = (self.bk_kmin, self.bk_kmax, self.k3_max, g['map'])
            ratio = g['ratio'].get(bk_accboost, g['ratio'][1])
            for dn in (0, 1): # security: downstream code tells _k123 and _k123_low apart by length, so a tree grid with as many unique nodes as the loop grid takes one more z node
                nxyz = [max(4, int(round(r * self.n))) + dn * (i == 2) for i, r in enumerate(ratio)] # >= 4 nodes per axis: the cubic spline
                self.xyz, self._k123, self.p123, k64 = get_xyz_k123(self.bk_kmin, self.bk_kmax, self.k3_max, tuple(grid_nodes(m, *law) for m, law in zip(nxyz, g['laws'])), g['map'], return_float64=True)
                if self._k123.shape[-1] != self._k123_low.shape[-1]: break
            self.k123_f64 = {k64.shape[-1]: k64, k64_low.shape[-1]: k64_low} # float64 copies of the internal grids, for the set-up geometry (float32: float64_grid)
            self.n3 = len(self.xyz[0])
            self.k123_loop = self._k123 # grid of the loop templates: the factored loops (bk_NonLinear.U) live on the tree-level grid, as the counterterms and NNLO

            # central, effective triples
            self.k123_cen, self.k123_eff = None, None         # central, effective
            if k123_cen is not None: self.k123_cen = k123_cen # provided central
            else: self.k123_cen = self._k123                  # internal default
            if k123_eff is not None: self.k123_eff = k123_eff # provided effective
            self.Nt = self.k123_cen.shape[-1]

            # # --- TripoSH multipoles ------
            self.with_bk_tripoSH = with_bk_tripoSH
            self.with_exact_tree_tripoSH = with_exact_tree_tripoSH
            if self.with_bk_tripoSH:
                self.tripoSH_multipole = tripoSH_multipole # external multipole to compute (compared with measured data)
                self.Nl_tSH = len(self.tripoSH_multipole)
                if self.with_bk_survey_mask and not self.bk_survey_mask_mono_only: # internal multipole to compute (convolved with the window)
                    self._tripoSH_multipole = [
                        {'l1': 0, 'l2': 0, 'L': 0}, {'l1': 0, 'l2': 2, 'L': 2}, {'l1': 1, 'l2': 1, 'L': 0}, 
                        {'l1': 1, 'l2': 1, 'L': 2}, {'l1': 2, 'l2': 2, 'L': 0}, {'l1': 2, 'l2': 2, 'L': 2}]  
                else: self._tripoSH_multipole = tripoSH_multipole 
                self._Nl_tSH = len(self._tripoSH_multipole)

                # internal k12 pairs
                # internal (k1, k2) grid: nodes 0.85 u + 0.15 u^2 (u uniform: mildly clustered towards low k) on the full square, axes along the two legs (along which the multipoles oscillate with P(k1), P(k2)); labelled multipoles are smooth
                # across the diagonal, and B_l1l2L(k2, k1) = B_l2l1L(k1, k2), so they are projected on the pairs k1 <= k2 only (_k12) and mirrored in get_spline_2d
                self.n_k12 = int(round((self.bk_kmax - self.bk_kmin) / dk_k12)) + 1 # mean spacing: 45 nodes for kmax = 0.21, where the 2D error of the chain 3D -> mu12 -> 2D is negligible; the cached chain hides it from compute()
                u = np.linspace(0., 1., self.n_k12); nodes, self.k12_triu = self.bk_kmin + (0.85*u + 0.15*u**2)*(self.bk_kmax - self.bk_kmin), np.triu_indices(self.n_k12) # NumPy: bitwise the same on both backends (cache digests)
                self.k12_nodes, self._k12 = array(nodes), array(np.stack([nodes[self.k12_triu[0]], nodes[self.k12_triu[1]]]))

                # central, effective pairs
                self.k12_cen, self.k12_eff = None, None         # central, effective
                if k12_cen is not None: self.k12_cen = k12_cen  # provided central
                else: self.k12_cen = self._k12                  # internal default
                if k12_eff is not None: self.k12_eff = k12_eff  # provided effective
                self.Nt = self.k12_cen.shape[-1]
    
    def set_bk_diagrams(self, with_bk_tree_level=False, with_fnl=False, with_bk_nnlo=False, merge=False, stoch_loop=None):
        """Active bispectrum diagrams, fixed by the options: all of them, and those kept as L <= 2 components only (linear AP, smearing operator), i.e. without the tree level computed on its angular grid;
        merge: the one-loop templates (loops, counterterms, NNLO) summed per bias monomial into Bloop (bk_bird.bk_merge_spec);
        stoch_loop: None, or the cubic mode ('linear', 'exact') of the mixed one-loop stochastic term Bstloop (bk_bird.bk_stloop_terms)"""
        from pybird.bk_bird import bk_merge_spec, bk_marg_structure
        tree = ['B211'] + (['B211fnl'] if with_fnl else [])
        self.bk_merge = bk_merge_spec(with_bk_nnlo) if merge and not with_bk_tree_level else None
        loops = ['Bloop'] if self.bk_merge is not None else ([] if with_bk_tree_level else ['B222', 'B321_I', 'B321_II', 'B411', 'Bctr1', 'Bctr2']) + (['Bnnlo1', 'Bnnlo2'] if with_bk_nnlo else [])
        self.bk_stoch_loop = None if with_bk_tree_level else stoch_loop
        self.bk_diagrams = tree + ['Bstoch1', 'Bstoch2'] + (['Bstloop'] if self.bk_stoch_loop else []) + loops
        self.bk_diagrams_linear = [t for t in self.bk_diagrams if t not in tree or self.linear_ap_tree]
        self.bk_marg_structure = bk_marg_structure(self.bk_merge, self.bk_stoch_loop)

    def float64_grid(self, k123):
        """float64 copy of an internal triangle grid (k123_f64, told apart by length; under float32 the backend grid is its rounding), else the float64 cast of k123:
        set-up geometry that is singular on flattened or isosceles triangles (orientation Gram matrices, closed-form kernels) is built from it"""
        return getattr(self, 'k123_f64', {}).get(np.shape(k123)[-1], np.asarray(k123, dtype=np.float64))

    def get_spline_3d(self, fn_g, method=None):
        """Spline (cubic by default: bk_loop_spline_method) of fn_g (..., Ngrid), given on an internal grid (_k123 or _k123_low, told apart by length), on the unit cube of its map
        (grid_params): a callable k123 (3, Nq) -> (..., Nq) on the ordered triangle domain (legs sorted, no leg labels), with the attributes cube_gradient (3, ..., Nq), value_and_cube_gradient and grid_params"""
        # This primitive interpolates the ordered triangle domain. Use
        # get_spline_3d_legendre or get_spline_3d_sh for labelled multipoles.

        xyz, p123, params = (self.xyz, self.p123, self.grid_params) if fn_g.shape[-1] == self._k123.shape[-1] else (self.xyz_low, self.p123_low, self.grid_params_low)
        to_xyz = lambda k123: k123_to_xyz(*k123, *params)

        outdims_nd = fn_g.ndim - 1  # number of output dims (everything except last axis)
        _fn_g = moveaxis(fn_g[...,p123].reshape(*fn_g.shape[:-1], *map(len, xyz)), (-3, -2, -1), (0, 1, 2)) # (nx, ny, nz, *out_dims)

        def _pack(out): # out has shape: query_shape + out_dims
            q_nd = out.ndim - outdims_nd
            out = moveaxis(out, tuple(range(q_nd)), tuple(range(-q_nd, 0)))  # -> out_dims + query_shape
            return out.reshape(*fn_g.shape[:-1], -1)  # -> (*out_dims, Ntot)
        
        if method is None: method = self.bk_loop_spline_method
        if is_jax and method == 'cubic':
            _ifn = grid_spline_jax(xyz, _fn_g)
            def ifn(k123): return _pack(_ifn(*to_xyz(k123))[0])
            def cube_gradient(k123): return stack([_pack(o) for o in _ifn(*to_xyz(k123), nus=((1, 0, 0), (0, 1, 0), (0, 0, 1)))])
            def value_and_cube_gradient(k123): # one pass over the stencil
                outs = _ifn(*to_xyz(k123), nus=((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)))
                return _pack(outs[0]), stack([_pack(o) for o in outs[1:]])
        elif is_jax:
            from interpax import Interpolator3D
            interpax_method = 'cubic2' if method == 'cubic' else method
            _ifn = Interpolator3D(*xyz, _fn_g, method=interpax_method)
            def ifn(k123): 
                x, y, z = to_xyz(k123)
                return _pack(_ifn(x, y, z))
            def cube_gradient(k123):
                x, y, z = to_xyz(k123)
                return stack([_pack(_ifn(x, y, z, **{axis: 1})) for axis in ('dx', 'dy', 'dz')])
        else:
            _ifn = grid_spline(xyz, _fn_g, method=method)
            def ifn(k123): 
                x, y, z = to_xyz(k123)
                return _pack(_ifn(column_stack([x, y, z])))
            def cube_gradient(k123):
                xyz_query = column_stack(to_xyz(k123))
                return stack([_pack(_ifn(xyz_query, nu=tuple(int(i == j) for j in range(3)))) for i in range(3)])
        if not (is_jax and method == 'cubic'): value_and_cube_gradient = lambda k123: (ifn(k123), cube_gradient(k123))
        ifn.cube_gradient, ifn.value_and_cube_gradient = cube_gradient, value_and_cube_gradient
        ifn.grid_params = params
        return ifn

    def get_spline_basis(self, k123_query, grid='low', start=0, stop=None):
        """Values (stop - start, Nquery), NumPy, at the triples k123_query of the spline (get_spline_3d) of the unit vectors start:stop of an internal grid ('low', 'high'): rows of the cached linear operators, built with SciPy for both backends, which share them"""
        k123, xyz, p123, params = (self._k123_low, self.xyz_low, self.p123_low, self.grid_params_low) if grid == 'low' else (self._k123, self.xyz, self.p123, self.grid_params)
        ng = k123.shape[-1]; stop = ng if stop is None else min(stop, ng)
        basis = np.zeros((stop - start, ng)); basis[np.arange(stop - start), np.arange(start, stop)] = 1.
        g = np.moveaxis(basis[:, np.asarray(p123)].reshape(-1, *map(len, xyz)), 0, -1) # (nx, ny, nz, rows)
        xq = np.column_stack([np.asarray(x) for x in k123_to_xyz(*np.sort(np.asarray(k123_query), axis=0), *params)])
        return grid_spline([np.asarray(a) for a in xyz], g, method=self.bk_loop_spline_method)(xq).T

    def get_interpolation_matrix(self, k123_query, grid='low', chunk=256):
        """Dense linear map (Ngrid, Nquery) of get_spline_3d from an internal grid to query triples"""
        ng = (self._k123_low if grid == 'low' else self._k123).shape[-1]
        return array(np.concatenate([self.get_spline_basis(k123_query, grid, i, i + chunk) for i in range(0, ng, chunk)]))

    def get_spline_adjoint(self, k123_query, grid='high'):
        """Adjoint of the cubic get_spline_3d at fixed query triples, NumPy: a function mapping weights (N, Nquery) to (N, Ngrid), i.e. weights @ get_interpolation_matrix(k123_query, grid).T,
        through the sparse B-spline design matrix, the transposed 1D coefficient operators and the cube-to-triangle gather (no dense (Ngrid, Nquery) matrix)"""
        from scipy.interpolate import make_interp_spline, NdBSpline
        from scipy.sparse import csr_matrix
        if self.bk_loop_spline_method != 'cubic': raise ValueError('The spline adjoint (window operator) needs bk_loop_spline_method = cubic.')
        k123, xyz, p123, params = (self._k123_low, self.xyz_low, self.p123_low, self.grid_params_low) if grid == 'low' else (self._k123, self.xyz, self.p123, self.grid_params)
        splines, p123 = [make_interp_spline(np.asarray(a), np.eye(len(a)), k=3) for a in xyz], np.asarray(p123).ravel()
        xq = np.column_stack([np.asarray(x) for x in k123_to_xyz(*np.sort(np.asarray(k123_query), axis=0), *params)])
        D = NdBSpline.design_matrix(xq, tuple(s.t for s in splines), 3)
        D = csr_matrix((D.data, D.indices, D.indptr), shape=(xq.shape[0], int(np.prod([s.c.shape[0] for s in splines])))).T.tocsr() # (Ncoef, Nquery); SciPy infers the width from the last non-zero column
        gather = csr_matrix((np.ones(p123.size), (p123, np.arange(p123.size))), shape=(k123.shape[-1], p123.size)) # triangle <- cube node
        def adjoint(weights):
            r = np.asarray(D @ np.asarray(weights).T).T.reshape(-1, *[s.c.shape[0] for s in splines])
            for i, s in enumerate(splines): r = np.moveaxis(np.tensordot(r, s.c, axes=(i + 1, 0)), -1, i + 1)
            return np.asarray(gather @ r.reshape(r.shape[0], -1).T).T
        return adjoint

    def get_spline_3d_legendre(self, fn_g, method=None, output_multipoles=None, symmetrise=False):
        """Spline of the internal Legendre components fn_g (Nl_bk, ..., Ngrid) as a callable on labelled triangles k123 (3, Nq) -> (len(output_multipoles), ..., Nq),
        splining only the components the outputs need (a labelled quadrupole needs all three sorted-leg quadrupoles); output_multipoles: those of the next step
        (rotation, window or final output; default bk_multipole_output); symmetrise: quadrupoles averaged over tied legs (symmetrise_tied_legs)."""
        if fn_g.shape[0] != len(self.bk_multipole):
            raise ValueError(
                f"Expected {len(self.bk_multipole)} internal Legendre components, "
                f"got {fn_g.shape[0]}"
            )
        if output_multipoles is None: output_multipoles = self.bk_multipole_output
        required = binning_multipoles(output_multipoles)
        source = [i for i, m in enumerate(self.bk_multipole) if m in required]
        modes = [self.bk_multipole[i] for i in source]
        return restore_legendre_symmetries(
            self.get_spline_3d(fn_g[array(source)], method=method),
            modes,
            output_multipoles,
            symmetrise=symmetrise,
        )
    
    def get_spline_3d_sh(self, fn_g, method=None, output_multipoles=None):
        """Spline of the internal SH components fn_g (len(sh_internal_multipole), ..., Ngrid), returned in the labelled triangle frame: a callable ``(k123, geometry=None)``,
        geometry the precomputed ``(sorted k123, sh_permutation_matrix)`` of fixed queries (a None matrix is the identity); complete l sectors are splined."""
        from pybird.bk_harmonics import sh_permutation_matrix
        if fn_g.shape[0] != len(self.sh_internal_multipole):
            raise ValueError(
                f"Expected {len(self.sh_internal_multipole)} internal SH components, "
                f"got {fn_g.shape[0]}"
            )
        if output_multipoles is None: output_multipoles = self.sh_multipole
        # Frame rotations mix m within each l, never l=0 with l=2. Retain
        # complete required sectors, including window inputs absent in data.
        sectors = {m['l'] for m in output_multipoles}
        source = [i for i, m in enumerate(self.sh_internal_multipole) if m['l'] in sectors]
        modes = [self.sh_internal_multipole[i] for i in source]
        indices = array([modes.index(m) for m in output_multipoles])
        fn_ordered = self.get_spline_3d(fn_g[array(source)], method=method)

        def fn_labelled(k123, geometry=None):
            if geometry is None:
                k123 = asarray(k123).reshape(3, -1)
                ordered = sort(k123, axis=0)
                transform = sh_permutation_matrix(k123) if 2 in sectors else None
            else:
                ordered, transform = geometry
            values = fn_ordered(ordered)
            if transform is not None:
                transform = transform[array(source)[:, None], array(source)[None, :]]
                values = einsum('abk,b...k->a...k', transform, values)
            return values[indices]

        return fn_labelled

    def get_spline_2d(self, fn_g, partner=None):
        """Spline on the (k1, k2) square of fn_g (Nl, ..., N_k12), given at the _k12 pairs k1 <= k2: a callable on labelled pairs k12 (2, Nq) -> (Nl, ..., Nq).
        The half k1 > k2 is filled with B_l1l2L(k2, k1) = B_l2l1L(k1, k2): partner[i] is the index of the multipole l2l1L of multipole i on the first axis (None: symmetric)."""
        assert fn_g.shape[-1] == self._k12.shape[-1]
        n, (I, J) = self.n_k12, self.k12_triu
        mirror = fn_g if partner is None else fn_g[array(partner)]
        if is_jax: full = zeros((*fn_g.shape[:-1], n, n)).at[..., J, I].set(mirror).at[..., I, J].set(fn_g) # mirror first: the diagonal keeps fn_g on both backends
        else: full = np.zeros((*fn_g.shape[:-1], n, n), dtype=fn_g.dtype); full[..., J, I] = mirror; full[..., I, J] = fn_g

        outdims_nd = fn_g.ndim - 1  # number of output dims (everything except last axis)
        _fn_g = moveaxis(full, (-2, -1), (0, 1)) # (n, n, *out_dims)

        def _pack(out): # out has shape: query_shape + out_dims
            q_nd = out.ndim - outdims_nd
            out = moveaxis(out, tuple(range(q_nd)), tuple(range(-q_nd, 0)))  # -> out_dims + query_shape
            return out.reshape(*fn_g.shape[:-1], -1)  # -> (*out_dims, Ntot)
        
        if is_jax and self.bk_loop_spline_method == 'cubic': # the not-a-knot spline of grid_spline: both backends (and the cached TripoSH operators) agree
            _ifn = grid_spline_jax((self.k12_nodes, self.k12_nodes), _fn_g)
            def ifn(k12): return _pack(_ifn(k12[0], k12[1])[0])
        elif is_jax:
            from interpax import Interpolator2D
            _ifn = Interpolator2D(self.k12_nodes, self.k12_nodes, _fn_g, method=self.bk_loop_spline_method)
            def ifn(k12): return _pack(_ifn(k12[0], k12[1]))
        else:
            _ifn = grid_spline((self.k12_nodes, self.k12_nodes), _fn_g, method=self.bk_loop_spline_method)
            def ifn(k12): return _pack(_ifn(column_stack([k12[0], k12[1]])))
        
        return ifn
    

# tree-level grid, keyed by TripoSH (optimised on a Stage IV ensemble): cube map, nodes per axis round(ratio * n) per bk_accboost (n = 21 by default), node laws of grid_nodes per axis.
# Legendre: the k3 slope map, (20, 11, 18) ((23, 12, 19) with bk_accboost = 2), 'sin' laws optimised per layout on the Stage IV ensemble (both binnings; the same
# law for every layout): x nearly uniform (the BAO of every leg), y towards k2 = k3 and both faces, z towards both faces (k1 = kmin, k1 = k2), where isosceles bins put their nodes;
# TripoSH: the k2 axis map, (27, 11, 23) ((29, 12, 26) with bk_accboost = 2), 'sin' laws optimised on the chain 3D -> mu12 -> 2D (45 2D nodes): x uniform, y towards k3 = k2 and both faces,
# z towards the squeezed face (k1 = kmin)
TREE_GRID = {False: dict(map='k3_slope', ratio={1: (20/21, 11/21, 18/21), 2: (23/21, 12/21, 19/21)}, laws=(('sin', -0.04, 0.08), ('sin', 0.22, 0.34), ('sin', 0.045, 0.155))),
             True: dict(map='k2_axis', ratio={1: (27/21, 11/21, 23/21), 2: (29/21, 12/21, 26/21)}, laws=((), ('sin', 0.14, 0.16), ('sin', 0.13, 0.05)))}
# loop grid of the default matrices ('pb_loop_grid' specs), keyed by TripoSH and bk_accboost (optimised on a Stage IV ensemble, dk = 0.01 and 0.02 bins, two cosmologies).
# x: a first cell without interior node below k ~ 0.02 (k3 = 0.025 for Legendre, k2 = 0.019 for TripoSH: few modes, no bins), the spacing growing gently to kmax; Legendre y clustered at both faces
# (k2 = k3, flattened), z uniform; TripoSH y towards the flattened face and both ends, z towards the squeezed face (k1 = kmin)
LOOP_GRID = {False: {b: dict(map='k3_slope', kmin=0.001, kmax=0.21, nodes=n, laws=[['cut', 0.11, 0.30], ['sin', 0., 0.51], []]) for b, n in ((1, [12, 7, 9]), (2, [12, 7, 10]))},
             True: {b: dict(map='k2_axis', kmin=0.001, kmax=0.21, nodes=n, laws=[['cut', 0.085, 0.31], ['sin', -0.14, 0.275], ['sin', 0.22]]) for b, n in ((1, [13, 6, 12]), (2, [14, 6, 12]))}}
def loop_matrix_name(label, tripoSH=False, accboost=1):
    """file name of the default loop matrix of the internal multipole label ('l0mu0', 'l2mu1', ...) on the loop grid LOOP_GRID[tripoSH][accboost]"""
    s = LOOP_GRID[bool(tripoSH)][accboost]; return 'Mbisp_%s_%s_%s.h5' % (label, s['map'].replace('_', ''), '_'.join(map(str, s['nodes'])))

def grid_nodes(n, *law):
    """n nodes on [0, 1] from a law, u uniform: (warp, lin, wave): ``lin u + (1 - lin) u**warp - wave sin(2 pi u)/(2 pi)`` (clustered at 0 for warp > 1, finite spacing at 1 for lin > 0,
    at both ends for 0 < wave < 1); ('sin', c1, c2, ...): u - sum_m c_m sin(m pi u)/(m pi) (towards 0 for c1 > 0, both ends for c2 > 0; monotonic for sum_m abs(c_m) < 1); ('cut', a, c1, ...):
    a node at 0 and the n - 1 others on [a, 1] by the 'sin' law (a first cell without interior node); ('nodes', u_0, ..., u_n-1): explicit increasing nodes from 0 to 1 (e.g. a grid extending
    another one). NumPy, so that both backends build the same nodes (cache digests)"""
    if law and law[0] == 'nodes':
        u = np.array(law[1:], dtype=float)
        if u.size != n or u[0] != 0. or u[-1] != 1. or np.any(np.diff(u) <= 0.): raise ValueError(f"grid_nodes: 'nodes' needs {n} increasing values from 0 to 1, got {list(u)}")
        return u
    u = np.linspace(0.0, 1.0, n)
    if law and law[0] == 'sin': c, m = np.array(law[1:], dtype=float)[:, None], np.arange(1, len(law))[:, None]; return u - (c * np.sin(m * np.pi * u) / (m * np.pi)).sum(0)
    if law and law[0] == 'cut': return np.concatenate([[0.], law[1] + (1. - law[1]) * grid_nodes(n - 1, 'sin', *law[2:])])
    warp, lin, wave = tuple(law) + (1., 0., 0.)[len(law):]
    return lin * u + (1 - lin) * u ** warp - wave * np.sin(2 * np.pi * u) / (2 * np.pi)

def extend_loop_grid(s, k3):
    """the k3_slope loop grid s extended by the k3 nodes k3 (> s['kmax'], the last one the new kmax): its x nodes kept as explicit 'nodes', y and z laws unchanged, so that it holds the triangles of s unchanged"""
    if s['map'] != 'k3_slope': raise ValueError(f"extend_loop_grid: k3_slope grids only, not {s['map']}")
    x, kmax = 2 * s['kmin'] + (s['kmax'] - 2 * s['kmin']) * grid_nodes(s['nodes'][0], *s['laws'][0]), k3[-1]
    u = [float(v) for v in (np.concatenate([x, k3]) - 2 * s['kmin']) / (kmax - 2 * s['kmin'])]; u[0], u[-1] = 0., 1.
    return dict(s, kmax=kmax, nodes=[len(u), *s['nodes'][1:]], laws=[['nodes', *u], *s['laws'][1:]])
# supplementary loop matrices beyond the default kmax (Bk windows reaching pmax + 0.01 > 0.21), on the triangles of the extended grid outside the default one: Correlator stitches them to the default
# matrices when bk_kmax > 0.21 (bk_nonlinear._LoopMatMultiplier). Not optimised: the default spacing ~0.024 continued, y and z laws unchanged
LOOP_GRID_EXT = {False: {1: extend_loop_grid(LOOP_GRID[False][1], [0.235, 0.26, 0.285, 0.31])}}
def loop_matrix_ext_name(label, tripoSH=False, accboost=1):
    """file name of the supplementary loop matrix of the internal multipole label on the triangles of LOOP_GRID_EXT[tripoSH][accboost] outside LOOP_GRID[tripoSH][accboost]"""
    s = LOOP_GRID_EXT[bool(tripoSH)][accboost]; return 'Mbisp_%s_%s_kmax%s_%s_ext.h5' % (label, s['map'].replace('_', ''), ('%g' % s['kmax']).replace('.', 'p'), '_'.join(map(str, s['nodes'])))

# -------- (k1,k2,k3) triples from 3D unit cube coordinates -------------
def get_xyz_k123(kmin, k12_max, k3_max, xyz, grid_map, get_unique=True, nudge=False, return_float64=False):
    """Spline nodes xyz (x, y, z) on the unit cube and their unique triples (xyz_to_k123 of grid_map), built in float64 (NumPy, float64_setup under JAX) and cast to the backend:
    under float32 the nodes are the rounding of the float64 ones (same unique set, flattened and isosceles triangles exact in the float64 copy, return_float64)"""
    with float64_setup():
        X, Y, Z = np.meshgrid(*(np.asarray(a, dtype=np.float64) for a in xyz), indexing="ij")
        K123 = np.array([np.asarray(K, dtype=np.float64).ravel() for K in xyz_to_k123(X, Y, Z, kmin, k12_max, k3_max, grid_map)])
        if nudge: K123 = np.asarray(nudge_zero_area(*K123), dtype=np.float64)
    if get_unique: K123, p123 = np.unique(K123, axis=1, return_inverse=True); p123 = array(np.asarray(p123).ravel()) # p123 is a pointer (mask of indices) that re-assign unique triangles to the full array (with redundant triangles)
    else: p123 = None
    return (xyz, as_float(K123), p123) + ((K123,) if return_float64 else ())

def xyz_to_k123(x, y, z, kmin, k12_max, k3_max, grid_map):
    """Sorted triangles k1 <= k2 <= k3 <= k1 + k2 of the cube (k3_max unused, kept in grid_params). 'k2_axis' (TripoSH, all k2 <= k12_max): x -> k2, z -> k1 = kmin + z (k2 - kmin), y -> k3 = k2 + y k1; 'k3_slope' (Legendre, k3 <= k12_max): x -> k3 in
    [2 kmin, k12_max], y = (k3 - k2)/k1, z -> k1 = kmin + z (k3/(1 + y) - kmin). Both are kink-free (every face a symmetry or closure plane, or k1 = kmin), and y ~ mu12 spans the squeezed angle"""
    if grid_map == 'k2_axis':
        k2 = kmin + x * (k12_max - kmin); k1 = kmin + z * (k2 - kmin)
        return k1, k2, k2 + y * k1
    if grid_map == 'k3_slope':
        k3 = 2 * kmin + x * (k12_max - 2 * kmin); k1 = kmin + z * (k3 / (1 + y) - kmin)
        return k1, k3 - y * k1, k3
    raise ValueError(f"Unknown cube map {grid_map!r} ('k2_axis' or 'k3_slope')")

def k123_to_xyz(k1, k2, k3, kmin, k12_max, k3_max, grid_map, eps=1e-15, assume_sorted=False):
    """Unit-cube coordinates (x, y, z) of the triangles (inverse of xyz_to_k123 for grid_map), clipped to [0, 1]; the legs are sorted first unless assume_sorted"""
    if not assume_sorted: # fixed flag for jax tracing
        K = sort(stack([k1, k2, k3], axis=-1), axis=-1)
        k1, k2, k3 = K[..., 0], K[..., 1], K[..., 2]
    ratio = lambda a, b: where(b > 1e-10, a / where(b > 1e-10, b, 1.), 0.) # z at the collapsed corner: 0 (dividing by b + eps there overflows the float32 higher-order derivatives, inf - inf = NaN)
    if grid_map == 'k2_axis': return clip((k2 - kmin) / (k12_max - kmin + eps), 0.0, 1.0), clip((k3 - k2) / k1, 0.0, 1.0), clip(ratio(k1 - kmin, k2 - kmin), 0.0, 1.0)
    if grid_map == 'k3_slope': # the z range collapses at the corner k3 = 2 kmin, y = 1 (k1 = kmin there)
        y = clip((k3 - k2) / k1, 0.0, 1.0)
        return clip((k3 - 2 * kmin) / (k12_max - 2 * kmin + eps), 0.0, 1.0), y, clip(ratio(k1 - kmin, k3 / (1 + y) - kmin), 0.0, 1.0)
    raise ValueError(f"Unknown cube map {grid_map!r} ('k2_axis' or 'k3_slope')")

def nudge_zero_area(k1, k2, k3, tau=1e-6):
    """Sorted triangles (3, N) with k1 raised so that k1 + k2 - k3 >= tau (flattened triangles of the loop grid made non-degenerate)"""
    slack = k1 + k2 - k3
    epsilon = maximum(tau - slack, 0.)  # minimal fix: increase k1 just enough
    k1 = k1 + epsilon                   
    return column_stack([k1, k2, k3]).T
