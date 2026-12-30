"""Symbolic cosmology engine: parameter aliases, LCDM against the reference, w0wa needing JAX, massive neutrinos (P_cb), the sound horizon and comoving distances."""
import numpy as np

from pybird.symbolic import Symbolic


def test_symbolic_accepts_h_and_h0_aliases():
    common = {
        "omega_b": 0.02235,
        "omega_cdm": 0.120,
        "ln10^{10}A_s": 3.044,
        "n_s": 0.965,
    }
    with_h = Symbolic()
    with_h.set({**common, "h": 0.675})
    with_h0 = Symbolic()
    with_h0.set({**common, "H0": 67.5})

    assert with_h.c["h"] == with_h0.c["h"]
    assert with_h.c["Omega_m"] == with_h0.c["Omega_m"]
    assert with_h.c["A_s"] == with_h0.c["A_s"]


def test_symbolic_set_is_idempotent():
    symbolic = Symbolic()
    symbolic.set(
        {
            "omega_b": 0.02235,
            "omega_cdm": 0.120,
            "H0": 67.36,
            "n_s": 0.9649,
            "sigma_8": 0.81,
        }
    )
    normalized = dict(symbolic.c)

    symbolic.set(normalized)

    assert symbolic.c == normalized
    assert symbolic.lcdm


def test_symbolic_lcdm_matches_the_reference(cosmological_parameters):
    kk = np.array([1e-5, 1e-3, 0.1, 1.0])
    symbolic = Symbolic()
    symbolic.set(cosmological_parameters)
    symbolic.compute(kk, 0.57)

    np.testing.assert_allclose(
        symbolic.pk_lin,
        [25.56055509, 2133.13285392, 3080.36516568, 38.30782463],
        rtol=2e-9,
    )


def test_symbolic_dynamical_dark_energy_requires_jax_in_numpy_mode(
    cosmological_parameters,
):
    symbolic = Symbolic(smooth_de=True)

    with np.testing.assert_raises_regex(ValueError, "Need to turn on JAX"):
        symbolic.set(
            {**cosmological_parameters, "w0_fld": -0.9, "wa_fld": 0.1}
        )


# CLASS v3.3.4 references (one massive species, N_ur = 2.0328): P_cb (Mpc/h)^3 at k = 0.02, 0.1, 0.2 h/Mpc, z = 0.5, f(z = 0.5), r_d (Mpc/h)
_NU = {"omega_b": 0.02237, "omega_cdm": 0.12, "h": 0.6736, "ln10^{10}A_s": 3.044, "n_s": 0.9649}
_CLASS_NU = {0.06: ([14181.7104, 3246.9148, 1162.4197], 0.7589562172128385, 99.08457486239763),
             0.15: ([13871.5465, 3126.8959, 1117.4507], 0.7574775175496907, 99.06088024030875)}


def test_symbolic_massive_neutrinos_give_pcb_and_cb_growth():
    """P_lin is P_cb with the neutrino suppression (was the massless LCDM fit, 2.6% / 7.8% high), f is sourced by (1 - f_nu) Omega_m."""
    for m, (pcb, f, _) in _CLASS_NU.items():
        for smooth_de in (True, False):
            S = Symbolic(smooth_de=smooth_de); S.set({**_NU, "m_ncdm": m}); S.compute(np.array([0.02, 0.1, 0.2]), 0.5)
            np.testing.assert_allclose(S.pk_lin, pcb, rtol=1e-2)
            np.testing.assert_allclose(S.f, f, rtol=3e-4)


def test_symbolic_pcb_over_pm_limits():
    from pybird.symbolic import pcb_over_pm
    Om, Ob, h, m = 0.32, 0.049, 0.6736, 0.15
    fnu = m / 93.14 / h**2 / Om
    r = pcb_over_pm(np.array([1e-5, 1e2]), Om, Ob, h, m, 0.5)
    np.testing.assert_allclose(r, [1., (1. - fnu)**-2], rtol=1e-4) # EH: delta_nu -> delta_cb up to O(1/D_1)


def test_symbolic_sound_horizon():
    """r_d decreases with omega_b (2404.03002 eq. 2.5: exponent -0.13) and matches CLASS to 0.15%; massive neutrinos are not in omega_bc."""
    from pybird.symbolic import rs_drag
    r = [rs_drag(h=0.6736, omega_bc=0.02237 + 0.12, omega_b=ob) for ob in (0.0214, 0.0244)]
    np.testing.assert_allclose(np.log(r[1] / r[0]) / np.log(0.0244 / 0.0214), -0.13, rtol=1e-10)
    for ob, ref in ((0.0214, 99.82832997308905), (0.0244, 97.61957180050938)):
        S = Symbolic(); S.set({**_NU, "omega_b": ob})
        np.testing.assert_allclose(S.get_bao_distance(0.5)[2], ref, rtol=1.5e-3)
    for m, (_, _, ref) in _CLASS_NU.items():
        S = Symbolic(); S.set({**_NU, "m_ncdm": m})
        np.testing.assert_allclose(S.get_bao_distance(0.5)[2], ref, rtol=1.5e-3)


def test_symbolic_comoving_distance_from_zero():
    """D_M = c/H0 int_0^z dz'/E(z') (was integrated from z = 1e-3: -3.6e-3 at z = 0.3)."""
    from scipy.integrate import quad
    from pybird.symbolic import comoving_distance, Hubble
    for z in (0.01, 0.3, 0.93, 2.3):
        ref = 2997.92458 * quad(lambda x: 1. / Hubble(0.31, x, -0.9, 0.2), 0., z, epsabs=0, epsrel=1e-12)[0]
        np.testing.assert_allclose(comoving_distance(0.31, z, -0.9, 0.2), ref, rtol=1e-9)
