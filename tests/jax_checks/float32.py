"""NumPy float64 against JAX float32 in one process: P0 + P2 + B0 + Q3 (Q3 along the largest side), one loop with B NNLO, aniso Bk IR
resummation, AP (fiducial distances 1% off), merged templates; get() per output multipole row (normalised by its maximum) and every getmarg() template (with a unit
coefficient, relative to the model's maximum in each output multipole).
Prints the worst errors and exits non-zero above the tolerances. Run by tests/test_float32.py (the backend switch is one-way per process)."""
import sys
import numpy as np

TOL_GET, TOL_MARG = 2e-4, 2e-4 # get: per output multipole row; getmarg: per template and output multipole, relative to the model's maximum in that multipole
MARG = ['Bb3', 'Bb4', 'Bb6', 'Bb7', 'Bb8', 'Bb9', 'Bb10', 'Bb11'] + [f'Bc{i}' for i in range(1, 15)] + ['Bd1', 'Bd2', 'Bd3'] + [f'Be{i}' for i in range(1, 13)] + ['ce2', 'cr4', 'cr6', 'Bnnlo1', 'Bnnlo2']
BIAS = dict(Bb1=2., Bb2=0.6, Bb5=1.3, Bb3=1.7, Bb4=-1.1, Bb6=2.3, Bb7=-2.1, Bb8=-0.2, Bb9=-0.1, Bb10=-4., Bb11=0.25, Bc1=1., Bc2=-5.4, Bc3=0.26, Bc4=-11.3, Bc5=5.3, Bc6=-3.4,
            Bc7=-3.5, Bc8=2.4, Bc9=-6.2, Bc10=0.25, Bc11=0.56, Bc12=3.4, Bc13=-10.7, Bc14=4.2, Bd1=0.5, Bd2=-3.3, Bd3=-0.9, Be1=-0.26, Be2=0.45, Be3=4.5, Be4=-4.9, Be5=-0.8,
            Be6=2.3, Be7=1.8, Be8=1.3, Be9=11.9, Be10=1.4, Be11=14.4, Be12=4.2, ce2=-2.1, cr4=-0.6, cr6=-1.7, Bnnlo1=-0.43, Bnnlo2=-0.58)

def cosmology():
    from pybird.symbolic import Symbolic
    kk, z = np.geomspace(1e-5, 2., 512), 0.6
    e = Symbolic(); e.set({"omega_b": 0.02237, "omega_cdm": 0.12, "h": 0.6736, "ln10^{10}A_s": 3.044, "n_s": 0.9649}); e.compute(kk, z)
    return dict(kk=kk, pk_lin=np.asarray(e.pk_lin), D=float(e.D), f=float(e.f), DA=float(e.DA), H=float(e.H), z=z, Omega0_m=float(e.c['Omega_m']), h=0.6736)

def config(cd):
    c = np.round(np.arange(0.015, 0.16, 0.02), 4)
    k123 = np.array([(a, b, d) for i, a in enumerate(c) for j, b in enumerate(c[i:], i) for d in c[j:] if d <= a + b + 1e-9]).T
    return dict(output='bPk,bBk', z=cd['z'], multipole=2, xdata=np.arange(0.015, 0.2, 0.01), with_resum=True, with_ap=True, H_fid=1.01 * cd['H'], D_fid=cd['DA'] / 0.99,
                k123=k123, bk_multipole=[{'l': 0, 'mu_i': 1}, {'l': 2, 'mu_i': 3}], with_bk_resum=True, bk_resum_method='aniso', with_bk_ap=True, with_bk_nnlo=True,
                with_nnlo_counterterm=True, eft_basis='eth', km=0.7, kr=0.25, nd=3e-4, with_exact_time=False)

def run(cd, cast):
    from pybird.correlator import Correlator
    c = Correlator({k: cast(v) for k, v in config(cd).items()}); c.compute({k: cast(v) for k, v in cd.items()})
    out = [np.asarray(x, dtype=np.float64) for x in c.get(dict(BIAS))]
    return out, np.asarray(c.getmarg(dict(BIAS), MARG), dtype=np.float64), [np.asarray(x).size for x in out]

def rowrel(a, b):
    """max over rows (all axes but the last) of max |a - b| / max |b|, rows below 1e-8 of the array maximum skipped (zero in exact arithmetic, e.g. Q3 of a k^0 stochastic term)"""
    d, m = np.abs(a - b).reshape(-1, b.shape[-1]).max(-1), np.abs(b).reshape(-1, b.shape[-1]).max(-1); keep = m > 1e-8 * m.max()
    return float((d[keep] / m[keep]).max())

if __name__ == '__main__':
    cd = cosmology(); (pk64, bk64), marg64, sizes = run(cd, lambda v: v)
    from pybird.config import set_jax_enabled; set_jax_enabled(True, x64=False)
    import jax, jax.numpy as jnp; assert not jax.config.jax_enable_x64
    (pk32, bk32), marg32, _ = run(cd, lambda v: jnp.asarray(v, dtype=jnp.float32) if isinstance(v, np.ndarray) else v)
    e_pk, e_bk = rowrel(pk32, pk64), rowrel(bk32, bk64)
    split = lambda M: (M[:, :sizes[0]].reshape(len(MARG), *pk64.shape), M[:, sizes[0]:].reshape(len(MARG), *bk64.shape))
    (mp32, mb32), (mp64, mb64) = split(marg32), split(marg64)
    rel_model = lambda a, b, model: float((np.abs(a - b).max(-1) / np.abs(model).max(-1)).max()) # per output multipole, relative to the model's maximum there (unit coefficient)
    e_marg = {n: max(rel_model(mp32[i], mp64[i], pk64), rel_model(mb32[i], mb64[i], bk64)) for i, n in enumerate(MARG)}
    worst = max(e_marg, key=e_marg.get)
    print(f'get: P {e_pk:.2e}, B {e_bk:.2e}; getmarg worst {worst} {e_marg[worst]:.2e} (NNLO: Bnnlo1 {e_marg["Bnnlo1"]:.2e}, Bnnlo2 {e_marg["Bnnlo2"]:.2e})')
    sys.exit(0 if max(e_pk, e_bk) < TOL_GET and e_marg[worst] < TOL_MARG else 1)
