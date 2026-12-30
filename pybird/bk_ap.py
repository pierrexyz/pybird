"""Bispectrum AP on fixed triangle grids, retaining the input angular sectors L = 0, 2.

The dilation q = (qperp^2 qpar)^(1/3) is exact; the volume-preserving warping eta = log(qpar/qperp) is first order. In particular, quadrupole
outputs omit the eta B4 contribution. Bias-template axes are never contracted.
"""
from pybird.module import *
from pybird.bk_common import AP_MULTIPOLES, restore_legendre_symmetries, xyz_to_k123, k123_to_xyz, _bspline_basis


def response_matrices(k):
    """First-order AP response matrices C (4, 4, N), D (4, 3, 4, N) on (B0, Q1, Q2, Q3) at the labelled triangles k (3, N): R_a = C_ab B_b + D_aib dB_b/dln(k_i).

    Q_i = 5 <B L2(mu_i)>, d_i = d/dln k_i. The triangle measure gives R_0 = -2/15 sum_i (d_i + 2) Q_i and R_2i = -2/3 sum_j (d_j + 2) T_ij + 2 B_0 + 2 Q_i/7,
    where T_ij = 5 <B L2(mu_i) L2(mu_j)>, evaluated with input L >= 4 zero. Triangle closure expresses the cross-quadrupole tensor without an inverse angular Gram
    matrix, so these coefficients remain finite on flattened triangles.
    """
    k = np.asarray(k)
    C = np.zeros((4, 4, k.shape[-1]))
    D = np.zeros((4, 3, 4, k.shape[-1]))
    for i in range(3):
        C[0, i+1] = -4./15.
        D[0, i, i+1] = -2./15.
        C[i+1, 0] = 2.
        C[i+1, i+1] = 2./7.
        for j in range(3):
            T = np.zeros((4, k.shape[-1]))
            dT = np.zeros_like(T)
            if i == j:
                T[0], T[i+1] = 1., 2./7.
            else:
                h = 3-i-j
                cosine = (k[h]**2-k[i]**2-k[j]**2)/(2*k[i]*k[j])
                dc = -k[j]/k[i]-cosine  # d/dln(k_j)
                cross = np.zeros_like(T)
                cross[i+1] = -k[i]/(2*k[j])
                cross[j+1] = -k[j]/(2*k[i])
                cross[h+1] = k[h]**2/(2*k[i]*k[j])
                dcross = -cross.copy()
                dcross[j+1] = cross[j+1]
                T = 6./7.*cosine*cross
                T[0] = (3*cosine**2-1)/2
                T[i+1] -= 2./7.
                T[j+1] -= 2./7.
                dT = 6./7.*(dc*cross+cosine*dcross)
                dT[0] = 3*cosine*dc
            C[i+1] -= 2./3.*(dT+2*T)
            D[i+1, j] = -2./3.*T
    return array(C), array(D)


def _coordinate_jacobian(k, kmin, kmax, k3max, grid_map, inside=None):
    """Jacobian (cube coordinate, leg, N) of the clipped cube coordinates (bk_common.k123_to_xyz of grid_map) on the ordered triangle domain, and the points where it degenerates;
    inside (3, N): which coordinates are unclipped (default: from the coordinates themselves, which float32 rounding misjudges on the flattened face, see _Dilation.inside)"""
    a, b, c = k
    zero, one = zeros_like(a), ones_like(a)
    if grid_map == 'k2_axis': # x -> k2, z = (k1 - kmin)/(k2 - kmin), y = (k3 - k2)/k1
        w = b-kmin; bad = w < 1.e-10; ws = where(bad, 1., w+1.e-15)
        raw = stack([w/(kmax-kmin+1.e-15), (c-b)/a, (a-kmin)/ws])
        jac = stack([stack([zero, one/(kmax-kmin+1.e-15), zero]), stack([-(c-b)/a**2, -1/a, 1/a]), stack([1/ws, -(a-kmin)/ws**2, zero])])
    elif grid_map == 'k3_slope': # x -> k3 in [2 kmin, kmax], y = (k3 - k2)/k1, z = (k1 - kmin)/D, D = k3/(1 + y) - kmin (0 at the corner k3 = 2 kmin, y = 1 only)
        y = (c-b)/a; D = c/(1+y)-kmin; bad = D < 1.e-10; Ds = where(bad, 1., D); z = (a-kmin)/Ds
        dy = stack([-y/a, -1/a, 1/a]); dD = -c/(1+y)**2*dy + stack([zero, zero, 1/(1+y)])
        raw = stack([(c-2*kmin)/(kmax-2*kmin+1.e-15), y, z])
        jac = stack([stack([zero, zero, one/(kmax-2*kmin+1.e-15)]), dy, (stack([one, zero, zero]) - z*dD)/Ds])
    else: raise ValueError(f"Unknown cube map {grid_map!r}")
    if inside is None: inside = (raw >= -1.e-12) & (raw <= 1.+1.e-12) # tolerance: flattened triangles land at +-1e-15 by rounding, which would randomly drop their derivative
    return jac * inside[:, None, :], bad


def _finite_gradient(fn, k, h=1.e-4):
    """Labelled log derivatives, using one-sided stencils at the triangle boundary."""
    v0 = fn(k)
    derivatives = []
    for i in range(3):
        factor = ones((3, 1)) + (arange(3)[:, None] == i)*(exp(h)-1)
        kp, km = k*factor, k/factor
        vp, vm = fn(kp), fn(km)
        central = (vp-vm)/(2*h)
        # Open triangles are evaluated with the existing clipped continuation;
        # their stencil values are discarded in favour of the physical side.
        forward = 2*npmax(km, axis=0) > sum(km, axis=0)+1.e-14
        backward = 2*npmax(kp, axis=0) > sum(kp, axis=0)+1.e-14
        one_sided = where(forward, (-3*v0+4*vp-fn(kp*factor))/(2*h),
                          (3*v0-4*vm+fn(km/factor))/(2*h))
        derivatives.append(where(forward | backward, one_sided, central))
    return stack(derivatives)


def _boundary_gradient(fn, k, bad, grad, chunk_size=64):
    """JAX fallback with bounded stencil intermediates and static shapes.

    A masked ``where`` over the full grid still evaluates every stencil.
    Map sequentially over small blocks instead, skipping blocks without bad
    points. Padding supports any grid size without limiting the bad count.
    """
    import jax
    import jax.numpy as jnp

    n = k.shape[-1]
    if not n:
        return grad
    extra = (-n) % chunk_size
    kb = jnp.moveaxis(jnp.pad(k, ((0, 0), (0, extra)), mode='edge')
                     .reshape(3, -1, chunk_size), 1, 0)
    bb = jnp.pad(bad, (0, extra), constant_values=False).reshape(-1, chunk_size)
    gp = jnp.pad(grad, [(0, 0)]*(grad.ndim-1) + [(0, extra)])
    gb = jnp.moveaxis(gp.reshape(*grad.shape[:-1], -1, chunk_size), -2, 0)

    def apply_block(parts):
        ki, bi, gi = parts
        return jax.lax.cond(jnp.any(bi),
                            lambda _: jnp.where(bi, _finite_gradient(fn, ki), gi),
                            lambda _: gi, operand=None)

    values = jax.lax.map(apply_block, (kb, bb, gb))
    return jnp.moveaxis(values, 0, -2).reshape(*grad.shape[:-1], -1)[..., :n]


def degenerate_points(k, grid_params, qs=(1., 0.9871, 1.0137)):
    """Static indices of the triangles whose cube-coordinate Jacobian degenerates at k/q for some q in qs (the collapsed corner of the map: k2 = kmin for 'k2_axis',
    k1 = k2 = kmin, k3 = 2 kmin for 'k3_slope'): the candidates of the finite differences under jit"""
    k = np.asarray(k)
    return np.flatnonzero(np.any([np.asarray(_coordinate_jacobian(np.sort(k/q, axis=0), *grid_params)[1]) for q in qs], axis=0))


def interpolate_with_gradient(co, values, k, degenerate=None):
    """Labelled values (4, ..., N) and log derivatives d/dln k_i (3, 4, ..., N) at k (3, N) of the 3D spline of values (B0, Q1, Q2, Q3; ..., Ngrid) on an internal grid;
    finite differences where the cube Jacobian degenerates (degenerate: static candidates under jit)"""
    raw = co.get_spline_3d(values)
    labelled = restore_legendre_symmetries(raw, AP_MULTIPOLES)
    if co.bk_loop_spline_method == 'linear':
        return labelled(k), _finite_gradient(labelled, k)

    def ordered_value_and_gradient(ordered): # one spline pass, one leg labelling for the value and its gradient
        value, cube = raw.value_and_cube_gradient(ordered)
        jac, _ = _coordinate_jacobian(ordered, *raw.grid_params)
        gradient = einsum('a...k,aik->i...k', cube, jac) * ordered.reshape(3, *([1]*(cube.ndim-2)), -1)
        return concatenate([value[:, None], moveaxis(gradient, 0, 1)], axis=1)  # multipole, (value, sorted derivative legs), templates, triangle

    out = restore_legendre_symmetries(ordered_value_and_gradient, AP_MULTIPOLES)(k)
    value, grad_sorted = out[:, 0], out[:, 1:]
    ranks = argsort(argsort(k, axis=0), axis=0)
    grad = stack([sum(stack([where(ranks[i] == j, grad_sorted[:, j], 0.) for j in range(3)]), axis=0) for i in range(3)])
    _, bad = _coordinate_jacobian(sort(k, axis=0), *raw.grid_params)
    if is_jax and isinstance(bad, __import__('jax').core.Tracer) and degenerate is not None: # finite differences at the static candidates only
        if len(degenerate): grad = grad.at[..., degenerate].set(where(bad[degenerate], _finite_gradient(labelled, k[:, degenerate]), grad[..., degenerate]))
    elif is_jax and isinstance(bad, __import__('jax').core.Tracer):
        grad = _boundary_gradient(labelled, k, bad, grad)
    elif np.any(bad): # eager (NumPy, or JAX outside jit): the degenerate points are known, no lax.map to recompile at each call
        i = np.flatnonzero(np.asarray(bad))
        fd = _finite_gradient(labelled, k[:, i])
        if is_jax: grad = grad.at[..., i].set(fd)
        else: grad[..., i] = fd
    return value, grad


def _basis(t, x):
    """Dense cubic B-spline basis (2, Nq, Ncoef) of the knots t at x (Nq,), value and first derivative"""
    if is_jax:
        i, w = _bspline_basis(array(t), x)
        return einsum('qnj,dqj->dqn', stack([arange(len(t) - 4)[None] == (i + j)[:, None] for j in range(4)], axis=-1) * 1., w)
    from scipy.interpolate import BSpline
    b = BSpline(t, np.eye(len(t) - 4), 3)
    return np.stack([b(x), b(x, nu=1)])


class _Dilation:
    """Exact cubic spline of a tensor-product cube grid at the dilated triangles k/q, with its cube gradient, axis by axis: a common dilation moves x (k3 or k2) along x only,
    keeps y = (k3 - k2)/k1, and moves z along each (x, y) fibre, so the 3D spline reduces to an (nx, nx) operator on x, the identity (value) or a fixed (ny, ny) derivative on y,
    and one (nz, nz) operator per (x, y) fibre on z (the same not-a-knot spline as bk_common.get_spline_3d, without its 64-point stencil per triangle and template)"""
    def __init__(self, xyz, p123, params):
        from scipy.interpolate import make_interp_spline
        xyz = [np.asarray(a) for a in xyz]
        self.params, self.shape = params, tuple(map(len, xyz))
        self.p123 = np.asarray(p123).ravel()
        self.rep = np.zeros(self.p123.max() + 1, dtype=int); self.rep[self.p123[::-1]] = np.arange(self.p123.size)[::-1] # one cube node per unique triangle
        self.splines = [make_interp_spline(np.asarray(a), np.eye(len(a)), k=3) for a in xyz] # s.c: node values -> coefficients
        X, Y, Z = np.meshgrid(*xyz, indexing='ij')
        self.K = np.stack(xyz_to_k123(X, Y, Z, *params)).reshape(3, -1) # cube nodes, sorted triangles (not nudged)
        self.Dy = array(self.splines[1].derivative()(np.asarray(xyz[1]))) # (ny, ny): y derivative at the y nodes (y is unchanged by a dilation)

    def operators(self, q):
        """x, z operators and the cube Jacobian at k/q (traceable in q)"""
        nx, ny, nz = self.shape
        Kq = array(self.K) / q
        x, _, z = k123_to_xyz(*Kq, *self.params, assume_sorted=True)
        sx, sz = self.splines[0], self.splines[2]
        Ex = einsum('dqn,ni->dqi', _basis(sx.t, x.reshape(self.shape)[:, 0, 0]), array(sx.c)) # (2, nx, nx)
        Ez = einsum('dqn,ni->dqi', _basis(sz.t, z), array(sz.c)).reshape(2, nx, ny, nz, nz)
        kq = Kq[:, self.rep]
        jac, bad = _coordinate_jacobian(kq, *self.params, inside=self.inside(q))
        return Ex, Ez, kq, jac, bad

    def inside(self, q):
        """(3, N) unclipped cube coordinates at the dilated nodes K/q, from the static float64 nodes: y is dilation-invariant (in [0, 1]), z < 0 iff k1 < q kmin (z > 1 would need
        k1 > k2), x in [0, 1] iff the dilated x side is in [2 kmin, kmax] (k3_slope: k3) or [kmin, kmax] (k2_axis: k2). Computing them from K/q instead decides the flattened face
        (y = (k3 - k2)/k1 = 1 up to the rounding of k3 - k2, ~1e-5 in float32) and k1 ~ q kmin by rounding, which drops or keeps derivatives at random"""
        kmin, kmax, _, grid_map = self.params; K = self.K[:, self.rep]; t = 1.e-12 if np.finfo(np.dtype(getattr(q, 'dtype', float))).eps < 1.e-10 else 1.e-6
        lo, side = (2 * kmin, K[2]) if grid_map == 'k3_slope' else (kmin, K[1])
        return stack([(array(side) >= lo * q * (1 - t)) & (array(side) <= kmax * q * (1 + t)), ones(K.shape[-1], dtype=bool), array(K[0]) >= kmin * q * (1 - t)])

    def __call__(self, values, ops):
        """Value and cube gradient at k/q of values (Nm, M, Ngrid) on the unique triangles, as (Ngrid, 4 (value, d/dx, d/dy, d/dz) x Nm, M)"""
        Ex, Ez = ops[:2]
        (nm, m, ng), (nx, ny, nz) = values.shape, self.shape
        G = moveaxis(values.reshape(-1, ng)[:, self.p123], 0, -1).reshape(nx, ny, nz, -1) # (nx, ny, nz, Nm M)
        hv, hd = tensordot(Ex[0], G, axes=(1, 0)), tensordot(Ex[1], G, axes=(1, 0))
        hy = moveaxis(tensordot(self.Dy, hv, axes=(1, 1)), 0, 1)
        cube = stack([matmul(Ez[0], hv), matmul(Ez[0], hd), matmul(Ez[0], hy), matmul(Ez[1], hv)]).reshape(4, nx * ny * nz, nm, m)[:, self.rep]
        return moveaxis(cube, 1, 0).reshape(ng, 4 * nm, m)


class bk_AP:
    """Linear AP of the L <= 2 templates (B0, Q1, Q2, Q3) on their internal grids: exact dilation q = (qperp^2 qpar)^(1/3), first order in eta = log(qpar/qperp)."""
    def __init__(self, co, H_fid, D_fid):
        self.co, self.H_fid, self.D_fid = co, H_fid, D_fid
        self.canonical = [co.bk_multipole.index(m) for m in AP_MULTIPOLES]
        self.internal = [AP_MULTIPOLES.index(m) for m in co.bk_multipole]
        self.grids = {k.shape[-1]: (k, *response_matrices(k)) for k in (co._k123, co._k123_low)}
        grid_params = {co._k123.shape[-1]: co.grid_params, co._k123_low.shape[-1]: co.grid_params_low}
        self.degenerate = {n: degenerate_points(k, grid_params[n]) for n, (k, _, _) in self.grids.items()} # static: AP divides every leg by the same q
        self.dilation = {} if co.bk_loop_spline_method != 'cubic' else {co._k123.shape[-1]: _Dilation(co.xyz, co.p123, co.grid_params), co._k123_low.shape[-1]: _Dilation(co.xyz_low, co.p123_low, co.grid_params_low)}

    def matrix(self, n, q, eta, ops):
        """(Ngrid, 4, 16) per-triangle map from (value, cube gradient) x (B0, Q1, Q2, Q3) to q^-6 (B + eta R), R = C B + D dB/dln k (cube Jacobian folded in)"""
        _, C, D = self.grids[n]
        kq, jac = ops[2:4]
        Dc = einsum('aibk,cik->acbk', D, jac * kq[None]) # (4, 3, 4, N)
        F = concatenate([(eye(4)[..., None] + eta * C)[:, None], eta * Dc], axis=1).reshape(4, 16, -1)
        return q**-6 * moveaxis(F, -1, 0)

    def transform(self, values, qperp, qparallel, ops=None, F=None):
        """AP of a template (Nl_bk, ..., Ngrid) on an internal grid: q^-6 (B + eta R) at k/q, in the internal components; ops, F: cached _Dilation operators and matrix"""
        n = values.shape[-1]
        k, C, D = self.grids[n]
        q = (qperp**2*qparallel)**(1./3.)
        eta = log(qparallel/qperp)
        values = values[array(self.canonical)]
        if ops is None and n in self.dilation: ops = self.dilation[n].operators(q)
        if F is None and ops is not None: F = self.matrix(n, q, eta, ops)
        apply_ap = lambda value, grad, i=slice(None): q**-6*(value + eta*(einsum('abk,b...k->a...k', C[..., i], value) + einsum('aibk,ib...k->a...k', D[..., i], grad)))
        if ops is None: # 3D spline at k/q (linear spline method)
            return apply_ap(*interpolate_with_gradient(self.co, values, k/q, degenerate=self.degenerate[n]))[array(self.internal)]
        shape = values.shape
        X = self.dilation[n](values.reshape(4, -1, n), ops) # (Ngrid, 16, M)
        out = moveaxis(matmul(F, X), 0, -1).reshape(shape)
        # finite differences of the 3D spline where the cube Jacobian degenerates (static candidates under jit)
        bad, labelled = ops[-1], lambda: restore_legendre_symmetries(self.co.get_spline_3d(values), AP_MULTIPOLES)
        traced = is_jax and isinstance(bad, __import__('jax').core.Tracer)
        i = self.degenerate[n] if traced else np.flatnonzero(np.asarray(bad))
        if len(i):
            idx = array(i)
            fd = apply_ap(moveaxis(X[idx, :4], 0, -1).reshape(*shape[:-1], -1), _finite_gradient(labelled(), k[:, idx]/q), idx)
            if traced: out = out.at[..., idx].set(where(bad[idx], fd, out[..., idx]))
            elif is_jax: out = out.at[..., idx].set(fd)
            else: out[..., idx] = fd
        return out[array(self.internal)]

    def apply(self, bird):
        """AP of the templates co.bk_diagrams_linear on their internal grids, with (qperp, qpar) = (DA/D_fid, H_fid/H); projection handles the output."""
        qperp, qparallel = bird.DA/self.D_fid, self.H_fid/bird.H
        q, ops = (qperp**2*qparallel)**(1./3.), {}
        for name in self.co.bk_diagrams_linear:
            values = getattr(bird, name); n = values.shape[-1]
            if n in self.dilation and n not in ops: ops[n] = self.dilation[n].operators(q); ops[n] = (ops[n], self.matrix(n, q, log(qparallel/qperp), ops[n]))
            setattr(bird, name, self.transform(values, qperp, qparallel, *ops.get(n, (None, None))))
