"""The JAX backend: P_ell against the NumPy reference (data/reference.h5), jit and derivatives of the cosmology inputs, the tripoSH projection, the Pk and Bk UV
matching, the compact Taylor packing and the Gaussian smoothing. Run by tests/test_jax_reference.py."""

from pathlib import Path

import numpy as np

from pybird.config import set_jax_enabled


set_jax_enabled(True)

from pybird.correlator import Correlator
from pybird.bk_projection import bk_Projection
from pybird.cosmo import get_smooth_wiggle_gauss
from pybird.inference import Inference
from pybird.io_pb import load_hdf5
from pybird.module import array, einsum_path, ones, zeros


def check_cosmology_accepts_jax_float_scalars():
    from contextlib import redirect_stdout
    from io import StringIO

    from jax import grad, jit
    from jax.numpy import float32, float64

    def validated_h_squared(h):
        correlator = Correlator({}, load_engines=False)
        correlator._Correlator__read_cosmo({"h": h})
        assert correlator.cosmo["h"] is h
        return correlator.cosmo["h"] ** 2

    output = StringIO()
    with redirect_stdout(output):
        for dtype in (float32, float64):
            h = array(0.68, dtype=dtype)
            np.testing.assert_allclose(validated_h_squared(h), h ** 2)
            np.testing.assert_allclose(jit(validated_h_squared)(h), h ** 2)
            np.testing.assert_allclose(jit(grad(validated_h_squared))(h), 2 * h)
    assert "Input error" not in output.getvalue(), output.getvalue()

    def rejects_invalid_h(h):
        option = Correlator({}, load_engines=False).cosmo_catalog["h"]
        assert not option.check("h", h)
        assert option.value is None
        return h

    with redirect_stdout(StringIO()):
        for h in (array([0.68]), array(1), array(True), array(0.68 + 0j)):
            rejects_invalid_h(h)
            jit(rejects_invalid_h)(h)


def check_triposh_projection_is_eager_and_jit_safe():
    from jax import jit

    projection = bk_Projection.__new__(bk_Projection)
    projection.co = type("Common", (), {"Nl_bk": 2})()
    projection.Lmax_tSH = 0
    projection.k12_shape = 2
    projection.mu_shape = 3
    projection.k123_for_tSH_unsorted = ones((3, 6))
    projection.mat_leg_to_tSH = ones((1, 2, 3))
    fake_bispectrum = ones((2, 1, 2, 3))
    projection.optipath_tripoSH = einsum_path(
        'lpm,p...am->l...a', projection.mat_leg_to_tSH, fake_bispectrum,
        optimize='optimal',
    )[0]

    def project(amplitude):
        return projection._tripoSH(
            lambda points: amplitude * ones((2, points.shape[-1]))
        )

    eager = project(array(2.0))
    compiled = jit(project)(array(2.0))
    np.testing.assert_allclose(np.asarray(compiled), np.asarray(eager))


def check_gaussian_smoothing_has_stable_cubic_derivatives():
    from jax import jacfwd
    from jax.numpy import exp, geomspace, linalg, sin

    k = geomspace(1.e-5, 2., 512)

    def smooth(h):
        pk = h**3 * k**0.96 * exp(-k) * (
            1. + 0.04 * h * k
            + 0.05 * sin(90. * k * (1. + 0.2 * (h - 0.68)))
        )
        return get_smooth_wiggle_gauss(k, pk)[2]

    h0 = array(0.68)
    dh = array(5.e-4)
    first_ad = jacfwd(smooth)(h0)
    second_ad = jacfwd(jacfwd(smooth))(h0)
    center = smooth(h0)
    lower = smooth(h0 - dh)
    upper = smooth(h0 + dh)
    first_fd = (upper - lower) / (2. * dh)
    second_fd = (upper - 2. * center + lower) / dh**2

    first_error = linalg.norm(first_ad - first_fd) / linalg.norm(first_fd)
    second_error = linalg.norm(second_ad - second_fd) / linalg.norm(second_fd)
    assert first_error < 2.e-5, first_error
    assert second_error < 2.e-4, second_error


def check_bispectrum_uv_match_updates_jax_arrays():
    import pybird.bk_nonlinear as bk_nonlinear

    nonlinear = bk_nonlinear.bk_NonLinear.__new__(bk_nonlinear.bk_NonLinear)
    nonlinear.co = type(
        "Common",
        (),
        {
            "bk_multipole": [{"l": 0, "mu_i": 1}],
            "_k123_low": ones((3, 2)),
        },
    )()
    nonlinear.k123 = nonlinear.co._k123_low
    nonlinear.renorm_cutoff = 0.7  # UV matching on (it is skipped for a negative cutoff)
    nonlinear.qUV = array([0.7, 1.0, 2.0])
    nonlinear.Coef = lambda bird: zeros(1)

    original_basis = bk_nonlinear.basis_fun1
    original_basis_prime = bk_nonlinear.basis_fun1_prime
    original_basis_prime_prime = bk_nonlinear.basis_fun1_prime_prime
    original_uv222 = bk_nonlinear.UV222
    original_uv321 = bk_nonlinear.UV321_I
    original_uv_pairs = bk_nonlinear.UV_pairs
    try:
        bk_nonlinear.basis_fun1 = lambda q: zeros((1, q.size))
        bk_nonlinear.basis_fun1_prime = lambda q: zeros((1, q.size))
        bk_nonlinear.basis_fun1_prime_prime = lambda q: zeros((1, q.size))
        bk_nonlinear.UV222 = lambda *args: ones((2, 2))
        bk_nonlinear.UV321_I = lambda *args: ones((3, 2))
        bk_nonlinear.UV_pairs = lambda *args: ones((4, 2))
        bird = type(
            "Bird",
            (),
            {
                "B222": zeros((1, 2, 2)),
                "B321_I": zeros((1, 3, 2)),
                "B321_II": zeros((1, 4, 2)),
                "B411": zeros((1, 4, 2)),
                "iPBloop": lambda self, k: ones(k.shape),
                "P1": ones(2),
                "P2": ones(2),
                "P3": ones(2),
            },
        )()

        nonlinear.setMtadpole(*nonlinear.k123) # tabulated B321_I tadpole, per unit int q^2 P11^2 (zero here: the basis vanishes)
        nonlinear.UVsub_tadpole(bird)
        nonlinear.UVmatch_k2(bird)

        np.testing.assert_array_equal(np.asarray(bird.B222), 2.0 * np.ones((1, 2, 2)))
        np.testing.assert_array_equal(np.asarray(bird.B321_I), np.ones((1, 3, 2)))
        np.testing.assert_array_equal(np.asarray(bird.B411), np.ones((1, 4, 2)))
    finally:
        bk_nonlinear.basis_fun1 = original_basis
        bk_nonlinear.basis_fun1_prime = original_basis_prime
        bk_nonlinear.basis_fun1_prime_prime = original_basis_prime_prime
        bk_nonlinear.UV222 = original_uv222
        bk_nonlinear.UV321_I = original_uv321
        bk_nonlinear.UV_pairs = original_uv_pairs


def check_power_spectrum_uv_matching_is_differentiable():
    from jax import jacfwd
    from jax.numpy import geomspace, isfinite

    from pybird.uvsub import UVSub

    class ConstantFFT:
        x = geomspace(1.e-4, 100., 32)
        Pow = array([-2.])

        def Coef(self, kin, pin):
            return array([pin[0]])

    common = type(
        "Common",
        (),
        {"exact_time": False, "N13": 13, "k": array([0.1, 0.2])},
    )()
    matching = UVSub(
        type("NonLinear", (), {"fft": ConstantFFT()})(),
        renorm_cutoff=0.7,
        co=common,
    )

    def matched_pieces(amplitude):
        bird = type(
            "Bird",
            (),
            {
                "kin": array([0.1, 1.0]),
                "Pin": array([amplitude, amplitude]),
                "P11": ones(2),
                "P13": zeros((10, 2)),
                "P22": zeros((28, 2)),
                "C13l": zeros((1, 10, 2)),
                "Cct": ones((1, 2)),
            },
        )()
        matching.UVPsCf(bird)
        return array([bird.P13[0, 0], bird.P22[0, 0]])

    value = matched_pieces(array(1.0))
    derivative = jacfwd(matched_pieces)(array(1.0))
    assert isfinite(value).all()
    assert isfinite(derivative).all()
    np.testing.assert_allclose(np.asarray(derivative[0]), np.asarray(value[0]))
    np.testing.assert_allclose(np.asarray(derivative[1]), 2.0 * np.asarray(value[1]))


def check_compact_taylor_reconstructs_cubic_polynomial():
    def polynomial(x):
        return array([
            2. + x[0] - 3. * x[1] + 4. * x[0] * x[1]
            + 5. * x[0]**2 * x[1] - 2. * x[1]**3,
            x[0]**3 + 2. * x[0] * x[1]**2,
        ])

    point = array([0.27, -0.22])
    for mode in ["jacfwd", "serial_jvp"]:
        inference = Inference.__new__(Inference)
        inference.l = {
            "maxp_pos": {"x": 0.2, "y": -0.3},
            "boltzmann": "Symbolic",
        }
        inference.taylor_ad_mode = mode
        inference._set_taylor(
            polynomial,
            bird_correlator=False,
            log_measure=True,
            taylor_order=3,
            verbose=False,
        )

        np.testing.assert_allclose(
            np.asarray(inference.T_logm.compute(point)),
            np.asarray(polynomial(point)),
            rtol=2e-12,
            atol=2e-12,
        )
        assert [term.shape[-1:] for term in inference.T_logm.fn[1:]] == [(2,), (3,), (4,)]


def main():
    check_cosmology_accepts_jax_float_scalars()
    check_triposh_projection_is_eager_and_jit_safe()
    check_bispectrum_uv_match_updates_jax_arrays()
    check_power_spectrum_uv_matching_is_differentiable()
    check_compact_taylor_reconstructs_cubic_polynomial()
    check_gaussian_smoothing_has_stable_cubic_derivatives()
    reference = load_hdf5(
        Path(__file__).parents[1] / "data" / "reference.h5"
    )["reference"]
    pk_reference = reference["bPk"]
    correlator = Correlator(
        {
            "output": "bPk",
            "multipole": 3,
            "xdata": array(pk_reference["x"]),
            "eft_basis": "eftoflss",
            "with_resum": True,
            "with_stoch": True,
            "fftaccboost": 1,
        }
    )
    correlator.compute(
        {
            "kk": array(reference["input"]["kk"]),
            "pk_lin": array(reference["input"]["pk_lin"]),
            "f": reference["input"]["f"],
        }
    )
    bias = {name: 0.0 for name in correlator.eft_parameters_list}
    bias.update(
        {
            "b1": 1.95,
            "b2": 0.41,
            "b3": -0.36,
            "b4": 0.41,
            "cct": 0.18,
            "cr1": -0.84,
            "cr2": -0.81,
            "ce0": 1.50,
            "ce1": 0.0,
            "ce2": -1.63 * (correlator.c["kr"] / correlator.c["km"])**2,
        }
    )
    prediction = np.asarray(correlator.get(bias))
    expected = np.vstack([pk_reference[f"l{ell}"] for ell in (0, 2, 4)])
    np.testing.assert_allclose(prediction, expected, rtol=2e-3, atol=10.0)


if __name__ == "__main__":
    main()
