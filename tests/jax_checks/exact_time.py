"""Exact-time ODE on the JAX backend (argument 64 or 32 for float64/float32): coefficients against the tight Green's-function references, and a jitted compute() with
exact time (Symbolic at w0 = -0.9; omega_cdm, h free) against its eager value, with jacfwd against central differences; modified gravity (MG_REFERENCES, jacfwd in alpha_B0
and sqrt_Omega_rc, also next to GR)."""
import sys
import numpy as np
from pybird.config import set_jax_enabled

x64 = sys.argv[1] == "64"
set_jax_enabled(True, x64=x64)
import jax  # noqa: E402
from pybird.module import asarray  # noqa: E402
from pybird.correlator import Correlator  # noqa: E402
from pybird.exact_time import compute_exact_time, exact_time  # noqa: E402
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1]))
from test_exact_time import MG_REFERENCES, REFERENCES  # noqa: E402


def main():
    for cosmology, quintessence, expected in REFERENCES:
        out = jax.jit(lambda c: compute_exact_time(c, quintessence=quintessence))(cosmology)
        for key, value in expected.items(): assert abs(float(out[key]) - value) < (3e-7 if x64 else 1e-6), (cosmology, key, float(out[key]), value)
    for background, mg, expected in MG_REFERENCES: # modified gravity: jitted, traced parameters
        values = {k: v for k, v in mg.items() if k != "model"}
        out = jax.jit(lambda v: exact_time(*background, mg={"model": mg["model"], **v}))(values)
        for key, value in expected.items(): assert abs(float(out[key]) - value) < (3e-7 if x64 else 1e-6), (mg, key, float(out[key]), value)
    # MG derivatives (jacfwd) of (f, Y1, G1t, V12t), also next to GR (alpha_B0 -> 0- at w0 = -0.9, where nu != 0; sqrt_Omega_rc = 0): float64 against fourth-order
    # central differences and these float64 values; float32 against the same values (its own differences are too noisy next to GR)
    keys = ("f", "Y1", "G1t", "V12t")
    for background, model, name, x, expected in (
            ((0.31, 0.5, -1., 0.), "eftofde", "alpha_B0", -0.3, [-0.07053740211, 0.0027496411, 0.01676468736, -0.004157390646]),
            ((0.31, 0.5, -0.9, 0.), "eftofde", "alpha_B0", -1e-3, [-0.002741532613, -0.0001028198531, -0.0004424854711, 3.980776419e-05]),
            ((0.31, 0.5, -1., 0.), "ndgp", "sqrt_Omega_rc", 0.5, [0.05864843748, -0.001754227604, -0.00222692817, -0.0002427080976]),
            ((0.31, 0.5, -1., 0.), "ndgp", "sqrt_Omega_rc", 0., [0.1240940852, -0.01092793253, -0.02645159513, 0.002734271479])):
        fun = lambda v: asarray([exact_time(*background, mg={"model": model, name: v})[k] for k in keys])
        J = jax.jacfwd(fun)(x); err = float(abs(J - asarray(expected)).max() / abs(J).max())
        assert err < (1e-8 if x64 else 1e-4), (model, name, x, err, J)
        if x64:
            h = 1e-4; fd = (8. * (fun(x + h) - fun(x - h)) - (fun(x + 2 * h) - fun(x - 2 * h))) / (12 * h)
            assert float(abs(J - fd).max() / abs(J).max()) < 1e-6, (model, name, x, J, fd)
    for mg in ({"model": "eftofde", "alpha_B0": -0.2}, {"model": "ndgp", "sqrt_Omega_rc": 0.3}): # background derivatives with MG (float32: no overflowing powers at a0)
        J = jax.jacfwd(lambda q: asarray([exact_time(q[0], 0.57, q[1], 0., mg=mg)[k] for k in keys]))(asarray([0.31, -0.95]))
        assert bool(np.isfinite(np.asarray(J)).all()), (mg, J)
    c = Correlator({"output": "bPk", "multipole": 3, "z": 0.57, "kmax": 0.25, "xdata": asarray(np.linspace(0.02, 0.2, 10)), "with_exact_time": True, "with_resum": False, "eft_basis": "eth"})
    bias = {"Bb1": 2., "Bb2": 1.2, "Bb5": 0.3, "Bb3": 0.2, "Bb8": 0.1, "Bc1": 0.5, "Bc2": 0.3, "Bc3": 0.1, "Bc4": 0.2, "Be1": 0.1, "Be2": 0.2, "ce2": 0.}
    def model(q):
        c.compute({"omega_b": 0.02235, "omega_cdm": q[0], "h": q[1], "ln10^{10}A_s": 3.044, "n_s": 0.965, "m_ncdm": 0., "w0_fld": -0.9}, cosmo_module="Symbolic")
        return c.get(dict(bias))
    q = asarray([0.12, 0.675]); eager = model(q); jitted = jax.jit(model)(q)
    assert float(abs(jitted - eager).max() / abs(eager).max()) < (1e-12 if x64 else 1e-5)
    if x64:
        J = jax.jacfwd(model)(q); h = asarray([1e-4, 1e-4])
        for i in range(2):
            e = h * np.eye(2)[i]; fd = (model(q + e) - model(q - e)) / (2 * h[i])
            assert float(abs(J[..., i] - fd).max() / abs(J[..., i]).max()) < 1e-5, i
    print("ok")


if __name__ == "__main__":
    main()
