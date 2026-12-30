from pybird.module import *
from pybird.bird import Bird
from functools import reduce

total = lambda xs: reduce(lambda x, y: x + y, xs) # the star-imported sum is the array one

# Bk EFT coefficients of the bias rows: local name -> (bias key, rescaled by km^2/kr^2)
BK_VARIABLES = {**{'b%d' % i: ('Bb%d' % i, False) for i in range(1, 12)}, **{'c%d' % i: ('Bc%d' % i, i in (2, 3, 4, 9, 10, 11, 12, 13, 14)) for i in range(1, 15)},
                **{'d%d' % i: ('Bd%d' % i, False) for i in range(1, 4)}, **{'e%d' % i: ('Be%d' % i, False) for i in range(1, 13)}, 'Bcnnlo_1': ('Bnnlo1', False), 'Bcnnlo_2': ('Bnnlo2', False),
                **{n: ('B' + n, False) for n in ('s2', 's3', 's3a', 's5')}} # s: amplitudes of the mixed one-loop stochastic term (Bstloop)

def bk_stloop_terms(v, cubic='linear'):
    """Terms (row, coefficient x monomial) of the weights of Bstloop, the mixed one-loop stochastic term sum_i P_1L^{g x eps}(k_i, mu_i) / nbar, on the
    Nloop = 12 Pk loop rows (1, b1, b2, b3, b4, b1^2, b1 b2, b1 b3, b1 b4, b2^2, b2 b4, b4^2) of the internal biases g = (Bb1, Bb2, Bb3 + 15 Bb8, Bb5), polarised as 1 -> e,
    g_i -> (e g_i + s_i)/2, g_i g_j -> (g_i s_j + g_j s_i)/2, with e = Be1, s1 = Be5 - Be1 and the new s2, s5 (Bs2, Bs5); the cubic channel is parametrised by Bs3 = s3 + e g3 (row b3: Bs3/2)
    and row b1 b3: (b1 Bs3 + Bs3a)/2, where Bs3a stands for g3 (s1 - b1 e) ('linear': an independent amplitude, so that the rows are linear in the marginalised parameters;
    'exact': that product, bilinear when both factors are marginalised). Poisson: e = 1, s_i = g_i, i.e. Be5 = 1 + Bb1, Bs3 = 2 g3, gives the Pk loop rows"""
    a, b, b3, b8, d, e, e5, s2, s3, s5 = (v[n] for n in ('b1', 'b2', 'b3', 'b8', 'b5', 'e1', 'e5', 's2', 's3', 's5'))
    cub = [v['s3a'] * 0.5] if cubic == 'linear' else [x * c3 * y for x, c3 in ((0.5, b3), (7.5, b8)) for y in (e5, -1. * e, -1. * a * e)] # g3 (e5 - e - b1 e) / 2
    rows = [[e], [a * e * 0.5, e5 * 0.5, e * -0.5], [b * e * 0.5, s2 * 0.5], [s3 * 0.5], [d * e * 0.5, s5 * 0.5],
            [a * e5, a * e * -1.], [a * s2 * 0.5, b * e5 * 0.5, b * e * -0.5], [a * s3 * 0.5] + cub, [a * s5 * 0.5, d * e5 * 0.5, d * e * -0.5],
            [b * s2], [b * s5 * 0.5, d * s2 * 0.5], [d * s5]]
    return [(r, t) for r, ts in enumerate(rows) for t in ts]

def bk_stloop_weights(v, cubic='linear'):
    """the 12 weights of Bstloop (bk_stloop_terms summed per row)"""
    w = [0.] * 12
    for r, t in bk_stloop_terms(v, cubic): w[r] = w[r] + t
    return w

def bk_bias_rows(v, f, nnlo=False):
    """Bias rows of the Bk templates, name -> list, from the local coefficients v (keys of BK_VARIABLES, km^2/kr^2 included) and f: the single source of setBias and of the merge maps"""
    b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11 = (v['b%d' % i] for i in range(1, 12))
    c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14 = (v['c%d' % i] for i in range(1, 15))
    d1, d2, d3 = (v['d%d' % i] for i in range(1, 4))
    e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12 = (v['e%d' % i] for i in range(1, 13))
    r = dict(b211=[b1**3, b1**2 * b2, b1**2 * b5, b1**3 * f, b1**2 * f, b1 * b2 * f, b1 * b5 * f, b1**2 * f**2, b1 * f**2, b2 * f**2, b5 * f**2, b1 * f**3, f**3, f**4],
        bctr1=[b1**2 * c1, b1 * b2 * c1, b1 * b5 * c1, b1**2 * c1 * f, b1 * c1 * f, b2 * c1 * f,
            b5 * c1 * f, b1 * c1 * f**2, c1 * f**2, c1 * f**3,
            b1**2 * c2 * f, b1 * b2 * c2 * f, b1 * b5 * c2 * f, b1**2 * c2 * f**2, b1 * c2 * f**2,
            b2 * c2 * f**2, b5 * c2 * f**2, b1 * c2 * f**3, c2 * f**3, c2 * f**4, b1**2 * c3 * f**2,
            b1 * b2 * c3 * f**2, b1 * b5 * c3 * f**2, b1**2 * c3 * f**3, b1 * c3 * f**3, b2 * c3 * f**3,
            b5 * c3 * f**3, b1 * c3 * f**4, c3 * f**4, c3 * f**5, b1**2 * c4 * f**2, b1 * b2 * c4 * f**2,
            b1 * b5 * c4 * f**2, b1**2 * c4 * f**3, b1 * c4 * f**3, b2 * c4 * f**3, b5 * c4 * f**3,
            b1 * c4 * f**4, c4 * f**4, c4 * f**5],
        bctr2=[b1**2 * c1, b1**2 * c1 * f, b1 * c1 * f, b1 * c1 * f**2, c1 * f**2, c1 * f**3,
            b1**2 * c2 * f, b1**2 * c2 * f**2, b1 * c2 * f**2, b1 * c2 * f**3, c2 * f**3, c2 * f**4,
            b1**2 * c3 * f**2, b1**2 * c3 * f**3, b1 * c3 * f**3, b1 * c3 * f**4, c3 * f**4, c3 * f**5,
            b1**2 * c4 * f**2, b1**2 * c4 * f**3, b1 * c4 * f**3, b1 * c4 * f**4, c4 * f**4, c4 * f**5,
            b1**2 * c5, b1 * c5 * f, c5 * f**2,
            b1**2 * c6, b1 * c6 * f, c6 * f**2, 
            b1**2 * c7, b1 * c7 * f, c7 * f**2, 
            b1**2 * c8, b1 * c8 * f, c8 * f**2, 
            b1**2 * c9 * f, b1 * c9 * f**2, c9 * f**3,
            b1**2 * c10 * f**2, b1 * c10 * f**3, c10 * f**4, 
            b1**2 * c11 * f**2, b1 * c11 * f**3, c11 * f**4,
            b1**2 * c12 * f**2, b1 * c12 * f**3, c12 * f**4,
            b1**2 * c13 * f**2, b1 * c13 * f**3, c13 * f**4,
            b1**2 * c14 * f**2, b1 * c14 * f**3, c14 * f**4],
        bst1=[d1, d2, d3],
        bst2=[b1 * e1, e1 * f, b1 * e1 * f, e1 * f**2, 
            b1 * e2, e2 * f, b1 * e2 * f, e2 * f**2,
            b1 * e3 * f**2, e3 * f**3, b1 * e3 * f**3, e3 * f**4,
            b1 * e4 * f**2, e4 * f**3, b1 * e4 * f**3, e4 * f**4,
            b1 * e5, e5 * f,
            b1 * e6, e6 * f,
            b1 * e7, e7 * f,
            b1 * e8, e8 * f,
            b1 * e9 * f, e9 * f**2,
            b1 * e10 * f, e10 * f**2,
            b1 * e11 * f, e11 * f**2,
            b1 * e12 * f, e12 * f**2],
        b222=[b1**2 * f, b1 * f**2, b1 * b2 * f, b2 * f**2, b1 * b5 * f, b5 * f**2,
            b1**2 * f**2, b1 * f**3, f**3, f**4, b1**3, b1**2 * b2, b1**2 * b5,
            b1**3 * f, b1 * b2**2, b1 * b2 * b5, b1**2 * b2 * f, b1 * b2 * f**2, b1 * b5**2,
            b1**2 * b5 * f, b1 * b5 * f**2, b1**3 * f**2, b1**2 * f**3, b1 * f**4,
            b2**3, b2**2 * b5, b1 * b2**2 * f, b2**2 * f, b2**2 * f**2, b2 * b5**2,
            b1 * b2 * b5 * f, b2 * b5 * f, b2 * b5 * f**2, b1**2 * b2 * f**2, b1 * b2 * f**3,
            b2 * f**3, b2 * f**4, b5**3, b1 * b5**2 * f, b5**2 * f, b5**2 * f**2,
            b1**2 * b5 * f**2, b1 * b5 * f**3, b5 * f**3, b5 * f**4, b1**3 * f**3,
            b1**2 * f**4, b1 * f**5, f**5, f**6],
        b321_I=[b1**2 * b2, b1**2 * b5, b1**3, b1**2 * b3, b1**2 * b6, b1**2 * b8,
            b1**2 * b10, b1 * b2**2, b1 * b2 * b3, b1 * b2 * b5, b1 * b2 * b6, b1 * b2 * b8,
            b1 * b10 * b2, b1 * b3 * b5, b1 * b5**2, b1 * b5 * b6, b1 * b5 * b8, b1 * b10 * b5,
            b1**2 * b2 * f, b1**2 * b5 * f, b1**2 * f, b1**3 * f, b1**2 * b3 * f,
            b1**2 * b6 * f, b1**2 * b8 * f, b1**2 * b10 * f, b1 * b2 * f, b1 * b2**2 * f,
            b1 * b2 * b5 * f, b1 * b5 * f, b1 * b5**2 * f, b1 * b3 * f, b1 * b6 * f, b1 * b8 * f,
            b1 * b10 * f, b2**2 * f, b2 * b3 * f, b2 * b5 * f, b2 * b6 * f, b2 * b8 * f,
            b10 * b2 * f, b3 * b5 * f, b5**2 * f, b5 * b6 * f, b5 * b8 * f, b10 * b5 * f,
            b1**2 * b2 * f**2, b1**2 * b5 * f**2, b1**2 * f**2, b1**3 * f**2,
            b1 * b2 * f**2, b1 * b5 * f**2, b1 * f**2, b1 * b3 * f**2, b1 * b6 * f**2,
            b1 * b8 * f**2, b1 * b10 * f**2, b2 * f**2, b2**2 * f**2, b2 * b5 * f**2,
            b5 * f**2, b5**2 * f**2, b3 * f**2, b6 * f**2, b8 * f**2, b10 * f**2,
            b1**2 * f**3, b1**3 * f**3, b1 * b2 * f**3, b1 * b5 * f**3, b1 * f**3,
            b2 * f**3, b5 * f**3, f**3, b3 * f**3, b6 * f**3, b8 * f**3, b10 * f**3,
            b1**2 * f**4, b1 * f**4, b2 * f**4, b5 * f**4, f**4, b1 * f**5, f**5,
            f**6],
        b321_II=[b1**2 * b2, b1**2 * b5, b1**3, b1**2 * b3, b1**2 * b6, b1**2 * b8,
            b1 * b2**2, b1 * b2 * b3, b1 * b2 * b5, b1 * b2 * b6, b1 * b2 * b8,
            b1 * b3 * b5, b1 * b5 * b6, b1 * b5 * b8, b1**2 * b2 * f, b1**2 * b5 * f,
            b1**2 * f, b1**3 * f, b1**2 * b3 * f, b1**2 * b6 * f, b1**2 * b8 * f,
            b1 * b2 * f, b1 * b5 * f, b1 * b3 * f, b1 * b6 * f, b1 * b8 * f, b2**2 * f,
            b2 * b3 * f, b2 * b5 * f, b2 * b6 * f, b2 * b8 * f, b3 * b5 * f, b5 * b6 * f,
            b5 * b8 * f, b1**2 * b2 * f**2, b1**2 * b5 * f**2, b1**2 * f**2, b1**3 * f**2,
            b1 * b2 * f**2, b1 * b5 * f**2, b1 * f**2, b1 * b3 * f**2, b1 * b6 * f**2,
            b1 * b8 * f**2, b2 * f**2, b5 * f**2, b3 * f**2, b6 * f**2, b8 * f**2,
            b1**2 * f**3, b1**3 * f**3, b1 * b2 * f**3, b1 * b5 * f**3, b1 * f**3,
            b2 * f**3, b5 * f**3, f**3, b3 * f**3, b6 * f**3, b8 * f**3, b1**2 * f**4,
            b1 * f**4, b2 * f**4, b5 * f**4, f**4, b1 * f**5, f**5, f**6],
        b411=[b1**3, b1**2 * b2, b1**2 * b3, b1**2 * b4, b1**2 * b5, b1**2 * b6, b1**2 * b7, b1**2 * b8,
            b1**2 * b9, b1**2 * b11, b1**3 * f, b1**2 * f, b1**2 * b2 * f, b1**2 * b3 * f, b1**2 * b5 * f,
            b1**2 * b6 * f, b1**2 * b8 * f, b1 * b2 * f, b1 * b3 * f, b1 * b4 * f, b1 * b5 * f,
            b1 * b6 * f, b1 * b7 * f, b1 * b8 * f, b1 * b9 * f, b1 * b11 * f, b1**3 * f**2, b1**2 * f**2,
            b1**2 * b2 * f**2, b1**2 * b5 * f**2, b1 * f**2, b1 * b2 * f**2, b1 * b3 * f**2, b1 * b5 * f**2,
            b1 * b6 * f**2, b1 * b8 * f**2, b2 * f**2, b3 * f**2, b4 * f**2, b5 * f**2, b6 * f**2,
            b7 * f**2, b8 * f**2, b9 * f**2, b11 * f**2, b1**3 * f**3, b1**2 * f**3, b1 * f**3,
            b1 * b2 * f**3, b1 * b5 * f**3, f**3, b2 * f**3, b3 * f**3, b5 * f**3, b6 * f**3,
            b8 * f**3, b1**2 * f**4, b1 * f**4, f**4, b2 * f**4, b5 * f**4, b1 * f**5, f**5, f**6])
    if nnlo: # 2 possible nnlo terms
        Bcnnlo_1, Bcnnlo_2 = v['Bcnnlo_1'], v['Bcnnlo_2']
        r['bnnlo1'] = [Bcnnlo_1 * b1 * x for x in [b1**2 * f, b1 * b2 * f, b1 * b5 * f, b1**2 * f**2, b1 * f**2, b2 * f**2, b5 * f**2, b1 * f**3, f**3, f**4]]
        r['bnnlo2'] = [Bcnnlo_2 * b1 * x for x in [b1**2 * f, b1**2 * f**2, b1 * f**2, b1 * f**3, f**3, f**4]]
    return r

class _Monomial(object):
    """c prod_v v^e_v: reads the structure of bk_bias_rows"""
    def __init__(self, e={}, c=1.): self.e, self.c = {k: p for k, p in e.items() if p}, c
    def __mul__(self, o): return _Monomial({k: self.e.get(k, 0) + o.e.get(k, 0) for k in {**self.e, **o.e}}, self.c * o.c) if isinstance(o, _Monomial) else _Monomial(self.e, self.c * o)
    __rmul__ = __mul__
    def __pow__(self, n): return _Monomial({k: p * n for k, p in self.e.items()}, self.c**n)

BK_LOOP_TEMPLATES = {'B222': 'b222', 'B321_I': 'b321_I', 'B321_II': 'b321_II', 'B411': 'b411', 'Bctr1': 'bctr1', 'Bctr2': 'bctr2', 'Bnnlo1': 'bnnlo1', 'Bnnlo2': 'bnnlo2'} # merged into Bloop: template -> bias row
LEG_CLASSES = {'B222': (0, 2), 'B321_I': (1, 2), 'B321_II': (2,), 'B411': (2,), 'Bctr1': (2,), 'Bctr2': (2,), 'Bnnlo1': (2,), 'Bnnlo2': (2,)} # leg classes fed: 0 no leg, 1 P_a, 2 P_a P_b (IR limits of all loops)

def bk_merge_spec(nnlo=False):
    """Merge maps of the one-loop templates into Bloop: rows multiplying the same f-free monomial are summed, with their powers of f folded in.
    E (Nu, Nvar): exponents of the merged monomials over BK_VARIABLES; legs[c]: merged rows fed by the leg class c; groups[(template, c)]: [(f power, rows, positions in legs[c], coefficients)],
    the positions being distinct within a group (fancy-index addition)"""
    var = list(BK_VARIABLES); rows = bk_bias_rows({n: _Monomial({n: 1}) for n in var}, _Monomial({'f': 1}), nnlo=True)
    names = [t for t in BK_LOOP_TEMPLATES if nnlo or 'nnlo' not in t]
    keys, row_u = [], {}
    for t in names:
        row_u[t] = []
        for m in rows[BK_LOOP_TEMPLATES[t]]:
            k = tuple(m.e.get(n, 0) for n in var)
            if k not in keys: keys.append(k)
            row_u[t].append((keys.index(k), m.e.get('f', 0), m.c))
    E = np.array(keys, dtype=int)
    legs = {c: np.array(sorted({u for t in names if c in LEG_CLASSES[t] for u, _, _ in row_u[t]})) for c in (0, 1, 2)}
    groups = {}
    for t in names:
        for c in LEG_CLASSES[t]:
            loc = {u: i for i, u in enumerate(legs[c])}; g = []
            for p in sorted({p for _, p, _ in row_u[t]}):
                r = [i for i, (_, q, _) in enumerate(row_u[t]) if q == p]
                pos = np.array([loc[row_u[t][i][0]] for i in r]); assert len(set(pos)) == len(pos), (t, p) # one row per monomial and f power in each template
                g.append((p, np.array(r), pos, np.array([row_u[t][i][2] for i in r], dtype=float)))
            groups[(t, c)] = g
    return dict(names=names, variables=var, E=E, legs=legs, groups=groups)

def bk_marg_structure(spec=None, stloop=None):
    """{family: (exponents (Nrow, Nvar + 1) over BK_VARIABLES and f, coefficients[, template rows])} of the bias rows of B211, Bstoch1, Bstoch2, with the merge spec Bloop (f folded in),
    and with stloop (its cubic mode) Bstloop, whose weights are sums of monomials: one entry per term, with the template row it multiplies"""
    var = list(BK_VARIABLES) + ['f']; rows = bk_bias_rows({n: _Monomial({n: 1}) for n in BK_VARIABLES}, _Monomial({'f': 1}))
    st = {t: (np.array([[m.e.get(n, 0) for n in var] for m in rows[b]], dtype=int), np.array([m.c for m in rows[b]], dtype=float)) for t, b in (('B211', 'b211'), ('Bstoch1', 'bst1'), ('Bstoch2', 'bst2'))}
    if spec is not None: st['Bloop'] = (np.concatenate([spec['E'], np.zeros((len(spec['E']), 1), dtype=int)], axis=1), np.ones(len(spec['E'])))
    if stloop is not None:
        terms = bk_stloop_terms({n: _Monomial({n: 1}) for n in BK_VARIABLES}, stloop)
        st['Bstloop'] = (np.array([[m.e.get(n, 0) for n in var] for _, m in terms], dtype=int), np.array([m.c for _, m in terms], dtype=float), np.array([r for r, _ in terms]))
    return st

def monomials(vals, E):
    """prod_j vals_j^E[:, j] by integer powers gathered per variable (no float pow: negative coefficients are safe on both backends)"""
    out = ones(E.shape[0])
    for j in np.nonzero(E.max(axis=0))[0]: out = out * stack([vals[j]**p for p in range(int(E[:, j].max()) + 1)])[E[:, j]]
    return out

def add_rows(out, pos, x):
    """out[..., pos, :] += x (distinct positions) on either backend"""
    if is_jax: return out.at[..., pos, :].add(x)
    out[..., pos, :] += x; return out

def merge_rows(out, groups, x, f):
    """adds the template rows x (..., Nrow, Nt), weighted by c f^p, to the merged rows out (..., n, Nt) (groups of bk_merge_spec)"""
    for p, r, pos, c in groups: out = add_rows(out, pos, (c * f**p)[:, None] * x[..., r, :])
    return out

class Bispectrum(Bird):
    """Bird with the bispectrum: templates (Nl_bk, Nterm, Nt) B211, Bstoch1, Bstoch2, the one-loop diagrams B222, B321_I, B321_II, B411, Bctr1, Bctr2 (Bnnlo1, Bnnlo2)
    or their merged Bloop, Bstloop and B211fnl; the IR-resummed leg spectra (iso or aniso) and the bias contraction into fullBisp (Nl_bk, Nt)."""

    def __init__(self, with_bk_tree_level=False, with_bk_resum=True, bk_resum_method='aniso', with_bk_nnlo=False, **kwargs):

        self.tree_level = with_bk_tree_level
        self.with_bk_resum, self.bk_resum_method = with_bk_resum, bk_resum_method
        self.with_bk_nnlo = with_bk_nnlo

        super().__init__(**kwargs) # doing it after since this calls setcosmo() that needs bk attributes to be set

        if self.co.with_bk: 
            self.Bisp = [None] * 9 # empty(shape=(9, self.co.Nt))
            self.B211 = zeros(shape=(self.co.Nl_bk, self.co.N211, self.co.Nt))
            for name, n in (('B222', 'N222'), ('B321_I', 'N321_I'), ('B321_II', 'N321_II'), ('B411', 'N411'), ('Bctr1', 'Nctr1'), ('Bctr2', 'Nctr2'), ('Bnnlo1', 'Nnnlo1'), ('Bnnlo2', 'Nnnlo2')):
                if getattr(self.co, 'bk_merge', None) is None: setattr(self, name, zeros(shape=(self.co.Nl_bk, getattr(self.co, n), self.co.Nt))) # merged: absent, so that a stray read fails
            self.Bstoch1 = zeros(shape=(self.co.Nl_bk, self.co.Nstoch1, self.co.Nt))
            self.Bstoch2 = zeros(shape=(self.co.Nl_bk, self.co.Nstoch2, self.co.Nt))
            if 'Bstloop' in self.co.bk_diagrams: self.Bstloop = zeros(shape=(self.co.Nl_bk, 12, self.co.Nt)) # mixed one-loop stochastic term, on the Pk loop rows
            if getattr(self.co, 'bk_merge', None) is not None: self.Bloop = zeros(shape=(self.co.Nl_bk, len(self.co.bk_merge['E']), self.co.Nt)) # merged one-loop templates

            if self.with_bk_nnlo:
                self.Bispnnlo1 = empty(shape=(self.co.Nt))
                self.Bispnnlo2 = empty(shape=(self.co.Nt))

            if self.with_fnl: 
                n_tree = self.co._k123.shape[-1] if (
                    self.co.with_bk_binning
                    or self.co.with_bk_survey_mask
                    or self.co.with_bk_tripoSH
                    or self.co.with_bk_sh
                    or getattr(self.co, 'linear_ap_tree', False)
                ) else self.co.Nt
                # All Bk templates use (multipole, ..., triangle).
                self.B211fnl = zeros(shape=(self.co.Nl_bk, len(self.fnl_shape), 20, n_tree))

    def setcosmo(self, cosmo):
        """Pk set-up, then the Bk leg spectra: tree (iPBtree, iPBtree1, iPBtree_ext), damped external (iPBloop) and undamped internal (iPBloopint) loop legs, with the iso
        (angle-averaged Sigma_tot^2: Plo, Pnlo) or aniso (per-leg Sigma_tot^2(mu)) IR resummation; one loop: the legs P1, P2, P3 on co.k123_loop"""
        super().setcosmo(cosmo)

        if self.co.with_bk: 
            def get_ilogpk(kk, pk): return interp1d(log(kk), log(pk), fill_value="extrapolate", kind='linear')
            def get_ipk(kk, pk): return interp1d(kk, pk, kind='cubic', bounds_error=False, fill_value=0.)

            if self.with_bk_resum:
                self.Pnw, self.Pw, self.Sigma2, self.delSigma2 = cosmo["Pnw"], cosmo["Pw"], cosmo["Sigma2"], cosmo["deltaSigma2"]
                self.Sigmat2 = lambda mu: (1. + self.f * mu**2 * (2. + self.f)) * self.Sigma2 + self.f**2 * mu**2 * (mu**2 - 1.) * self.delSigma2 # Sigma_tot^2(mu), 1804.05080
                self.Sigmat2avg = (1. + 1./3. * self.f * (2. + self.f)) * self.Sigma2 - (2./15.) * self.f**2 * self.delSigma2 # its angular average
                self.Plo = self.Pnw + (1. + self.kin**2 * self.Sigmat2avg) * exp(-self.kin**2 * self.Sigmat2avg) * self.Pw
                self.Pnlo = self.Pnw + exp(-self.kin**2 * self.Sigmat2avg) * self.Pw
            else: self.Plo = self.Pnlo = self.Pin

            self.ilogPlin, self.ilogPlo, self.ilogPnlo = get_ilogpk(self.kin, self.Pin), get_ilogpk(self.kin, self.Plo), get_ilogpk(self.kin, self.Pnlo)
            iP = self.ilogPnlo if self.tree_level else self.ilogPlo # one loop: + k^2 Sigma^2 cancels the IR-enhanced wiggles of the loops
            self.iPBtree, self.iPBtree1 = (lambda k, mu: exp(iP(log(k)))), (lambda k: exp(iP(log(k))))
            self.iPBtree_ext = (lambda k, mu: exp(self.ilogPnlo(log(k)))) # tree-level resummed power spectrum for external use (e.g., fnl at tree-level)

            self.resum_aniso = self.with_bk_resum and self.bk_resum_method == 'aniso'
            if self.resum_aniso: # each leg damped with its own Sigma_tot^2(mu): tree level on its angular grid, the other templates by bk_resum.bk_ResumAniso
                self.ilogPnw, self.iRw = get_ilogpk(self.kin, self.Pnw), interp1d(log(self.kin), self.Pw / self.Pnw, kind='linear', bounds_error=False, fill_value=0.)
                def iPaniso(k, mu, lo):
                    k2S = k**2 * self.Sigmat2(mu)
                    return exp(self.ilogPnw(log(k))) * (1. + (1. + k2S if lo else 1.) * exp(-k2S) * self.iRw(log(k))) # lo: + k^2 Sigma_tot^2(mu), the loops being damped alike
                self.iPBtree = (lambda k, mu: iPaniso(k, mu, not self.tree_level))
                self.iPBtree_ext = (lambda k, mu: iPaniso(k, mu, False))

            # --- bk loops ---
            self.iPBloop = (lambda k: exp(self.ilogPnlo(log(k))))    # external legs: damped 
            self.iPBloopint = (lambda k: exp(self.ilogPlin(log(k)))) # internal legs: undamped (see bk_NonLinear.Coef); the massive-propagator fit does not resolve the BAO wiggles anyway

            if not self.tree_level: self.set_legs(*(self.iPBloop(k) for k in self.co.k123_loop))

    def set_legs(self, P1, P2, P3):
        """external legs of the one-loop templates, and their pairs"""
        self.P1, self.P2, self.P3 = P1, P2, P3; self.P12, self.P23, self.P31 = P1 * P2, P2 * P3, P3 * P1

    def legs(self, k123):
        """undamped no-wiggle and wiggle parts of the legs k123: (Pnw, Pw), (3, Ntri) each"""
        Pnw, Rw = stack([exp(self.ilogPnw(log(k))) for k in k123]), stack([self.iRw(log(k)) for k in k123]); return Pnw, Pnw * Rw

    def setBias(self, bias):
        """Pk bias, then the Bk bias rows (b211, bst1, bst2, b222, ..., bnnlo1, bnnlo2) from the eth bias dict (bk_bias_rows; km^2/kr^2 rescaling of BK_VARIABLES),
        bstloop with Bstloop, and the merged rows bloop_bk with merged templates"""
        super().setBias(bias)

        if self.co.with_bk: 

            v = {n: (bias[k] * self.co.km**2 / self.co.kr**2 if s else bias[k]) if k in bias else 0. for n, (k, s) in BK_VARIABLES.items()}
            for name, r in bk_bias_rows(v, self.f, nnlo=self.with_bk_nnlo).items(): setattr(self, name, array(r))
            if 'Bstloop' in self.co.bk_diagrams: self.bstloop = array(bk_stloop_weights(v, self.co.bk_stoch_loop))
            if getattr(self.co, 'bk_merge', None) is not None: self.bloop_bk = monomials([v[n] for n in self.co.bk_merge['variables']], self.co.bk_merge['E']) # merged rows: f folded into Bloop

    def setBisp(self, bs, diagram='full'):
        """fullBisp (Nl_bk, Nt): the bias rows of bs contracted with the templates; diagram: 'full', or (unmerged templates only) '211', '222', '321_I', '321_II', '411'"""
        if self.co.with_bk: 

            self.setBias(bs)
            
            def _dot(b, Blbk): return einsum('b,lbk->lk', b, Blbk)
            if getattr(self.co, 'bk_merge', None) is not None: # merged one-loop templates
                if diagram != 'full': raise ValueError("Per-diagram bispectrum output (diagram=%r) needs the unmerged templates: set bk_merge_templates=False." % diagram)
                self.fullBisp = _dot(self.b211, self.B211) + _dot(self.bst1, self.Bstoch1) + _dot(self.bst2, self.Bstoch2) + _dot(self.bloop_bk, self.Bloop)
                if 'Bstloop' in self.co.bk_diagrams: self.fullBisp = self.fullBisp + _dot(self.bstloop, self.Bstloop)
                return
            self.Bisp[0] = _dot(self.b211, self.B211)
            self.Bisp[7] = _dot(self.bst1, self.Bstoch1)
            self.Bisp[8] = _dot(self.bst2, self.Bstoch2)
            if not self.tree_level:
                self.Bisp[1] = _dot(self.b222, self.B222)
                self.Bisp[2] = _dot(self.b321_I, self.B321_I)
                self.Bisp[3] = _dot(self.b321_II, self.B321_II)
                self.Bisp[4] = _dot(self.b411, self.B411)
                self.Bisp[5] = _dot(self.bctr1, self.Bctr1)
                self.Bisp[6] = _dot(self.bctr2, self.Bctr2)
            

            if diagram == "full": 
                if self.tree_level: self.fullBisp = self.Bisp[0] + self.Bisp[7] + self.Bisp[8]
                else: self.fullBisp = sum(array(self.Bisp), axis=0)    
                if self.with_bk_nnlo: self.fullBisp += _dot(self.bnnlo1, self.Bnnlo1) + _dot(self.bnnlo2, self.Bnnlo2)
                if 'Bstloop' in self.co.bk_diagrams: self.fullBisp = self.fullBisp + _dot(self.bstloop, self.Bstloop)
            elif diagram == "211" : self.fullBisp = self.Bisp[0]
            elif diagram == "222": 
                bst1 = self.bst1 ; bst1[0] *= 0. ; # removing the measured Bd1 k^0 from the diagram
                self.fullBisp = self.Bisp[1] + _dot(bst1, self.Bstoch1) 
            elif diagram == "321_I": 
                bst2 = self.bst2 ; bst2[0:4] *= 0. ; bst2[16:18] *= 0. # removing the measured Be1, Be5 ~ k^0 P11(k) from the diagram
                self.fullBisp = self.Bisp[2] + _dot(bst2, self.Bstoch2) 
            elif diagram == "321_II": self.fullBisp = self.Bisp[3] + self.Bisp[5]
            elif diagram == "411": self.fullBisp = self.Bisp[4] + self.Bisp[6]
            else: self.fullBisp = zeros_like(self.Bisp[0])
        return

    def getmarg_bk(self, bias, names, families=None):
        """Bk rows of getmarg, (n_params, Nl Nt): the derivatives of the bias rows of every active template family contracted with the templates (generic; merged templates).
        The derivatives are stacked into one (n_params, n_rows) matrix per family and contracted once: per-parameter contractions give one outer product each in the backward pass (vmapped surrogate gradients ~8x slower at batch 16)"""
        st, scale = self.co.bk_marg_structure, self.co.km**2 / self.co.kr**2
        key = {k: (j, scale if s else 1.) for j, (n, (k, s)) in enumerate(BK_VARIABLES.items())}
        vals = [bias.get(k, 0.) * (scale if s else 1.) for n, (k, s) in BK_VARIABLES.items()] + [self.f]
        one = np.eye(len(vals), dtype=int)
        d = lambda E, c, j, sc: sc * c * E[:, j] * monomials(vals, np.maximum(E - one[j], 0)) # derivative of the bias rows in variable j
        W = lambda E, c: stack([d(E, c, *key[p]) if p in key else zeros(len(c)) for p in names])
        families = [t for t in st if t in self.co.bk_diagrams and (families is None or t in families)]
        if 'Bstloop' in families: # its cubic channel is bilinear in Bb3, Bb8 and Be1, Be5 with bk_stoch_loop_cubic = 'exact'
            E, j = st['Bstloop'][0], [key[p][0] for p in names if p in key]
            if E[:, j].sum(axis=1).max() > 1: raise ValueError("bk_stoch_loop_cubic = 'exact': the Bstloop weights are bilinear in the marginalised parameters %s (g3 (s1 - b1 e) of its cubic channel); sample Bb3 and Bb8, or Be1 and Be5, or use 'linear' (independent Bs3a)." % [p for p in names if p in key and E[:, key[p][0]].any()])
        template = lambda t: getattr(self, t)[:, st[t][2], :] if len(st[t]) == 3 else getattr(self, t) # Bstloop: one template row per term
        return total(einsum('pr,lrt->plt', W(*st[t][:2]), template(t)) for t in families).reshape(len(names), -1)

    def concatenate(self):
        """For Taylor expansion of the theory prediction: concatenate in 1D vector"""
        bird_1D = super().concatenate()
        if self.co.with_bk: bird_1D = concatenate([bird_1D] + [getattr(self, name).reshape(-1) for name in self._taylor_diagrams()])
        return bird_1D

    def _taylor_diagrams(self):
        """Templates in the Taylor-expanded vector: Bstoch1 depends on the cosmology(-like) parameters only through AP or the smearing"""
        varying = getattr(self.co, 'with_bk_ap', False) or getattr(self.co, 'with_redshift_smearing', False)
        return [name for name in self.co.bk_diagrams if name != 'Bstoch1' or varying]

    def unravel(self, bird_1D, fields=[], output=False):
        """For Taylor expansion of the theory prediction: unravel in attributes with native shapes"""
        idx = super().unravel(bird_1D, fields=fields, output=output)
        if self.co.with_bk: idx = self._unpack_fields(bird_1D, idx, self._taylor_diagrams(), fields=fields, output=output)
        return idx
        
