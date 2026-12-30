"""Bird: the default EFT basis, construction from a linear cosmology, EdS coefficients, the assembled power spectrum, and the Taylor concatenate/unravel round trip."""
import numpy as np

from pybird.bird import Bird
from pybird.bk_bird import Bispectrum
from pybird.common import Common
from pybird.exact_time import compute_exact_time


def test_bird_defaults_to_eth_basis():
    bird = Bird()

    assert bird.eft_basis == "eth"
    assert bird.with_uvsub_tadpole is True


def test_subtract_P22_tadpole_removes_low_k_constant(linear_cosmology):
    common = Common(Nl=2, kmax=0.1, eft_basis="eth", exact_time=False)
    bird = Bird(
        cosmology=linear_cosmology,
        with_bias=False,
        co=common,
        with_uvsub_tadpole=False,
    )
    bird.Ploopl.fill(1.0)

    bird.subtract_P22_tadpole()

    np.testing.assert_array_equal(bird.Ploopl, 0.0)
    assert bird.with_uvsub_tadpole is False


def test_bird_initializes_from_linear_cosmology(linear_cosmology):
    common = Common(Nl=2, kmax=0.2, eft_basis="eth", exact_time=True)
    cosmology = {
        **linear_cosmology,
        **compute_exact_time(linear_cosmology),
    }
    bird = Bird(cosmology=cosmology, with_bias=False, co=common)

    assert bird.kin.shape == linear_cosmology["kk"].shape
    assert bird.Pin.shape == linear_cosmology["pk_lin"].shape
    assert bird.P11.shape == common.k.shape
    assert np.all(np.isfinite(bird.P11))
    assert np.all(bird.P11 > 0.0)


def test_bird_uses_eds_coefficients_when_exact_time_is_disabled(linear_cosmology):
    common = Common(Nl=2, kmax=0.2, eft_basis="eth", exact_time=False)
    bird = Bird(cosmology=linear_cosmology, with_bias=False, co=common)

    assert bird.G1 == 1.0
    assert bird.Y1 == 0.0
    assert bird.G1t == 3.0 / 7.0
    assert bird.V12t == 1.0 / 7.0


def test_bird_assembles_deterministic_power_spectrum(linear_cosmology):
    common = Common(Nl=2, kmax=0.2, eft_basis="eftoflss", exact_time=False)
    bird = Bird(
        cosmology=linear_cosmology,
        with_bias=True,
        eft_basis="eftoflss",
        with_stoch=True,
        co=common,
    )
    bird.P22 = np.arange(common.N22 * common.Nk, dtype=float).reshape(
        common.N22, common.Nk
    ) / 1000.0
    bird.P13 = np.arange(common.N13 * common.Nk, dtype=float).reshape(
        common.N13, common.Nk
    ) / 2000.0
    bias = {
        "b1": 1.9,
        "b2": 0.2,
        "b3": -0.1,
        "b4": 0.3,
        "cct": 0.1,
        "cr1": -0.2,
        "cr2": 0.05,
        "ce0": 0.3,
        "ce1": 0.0,
        "ce2": -0.1,
    }

    bird.setBias(bias)
    bird.setPs(bias)
    bird.setfullPs()

    assert bird.Ps.shape == (2, common.Nl, common.Nk)
    assert bird.fullPs.shape == (common.Nl, common.Nk)
    assert np.all(np.isfinite(bird.fullPs))


def test_bird_concatenate_and_unravel_round_trip(linear_cosmology):
    common = Common(Nl=2, kmax=0.1, eft_basis="eth", exact_time=False)
    bird = Bird(cosmology=linear_cosmology, with_bias=False, co=common)
    bird.P11l.fill(1.0)
    bird.Ploopl.fill(2.0)
    bird.Pctl.fill(3.0)

    packed = bird.concatenate()
    clone = Bird(cosmology=linear_cosmology, with_bias=False, co=common)
    clone.unravel(packed)

    np.testing.assert_array_equal(clone.P11l, bird.P11l)
    np.testing.assert_array_equal(clone.Ploopl, bird.Ploopl)
    np.testing.assert_array_equal(clone.Pctl, bird.Pctl)


def test_taylor_round_trip_includes_primordial_templates():
    common = type("Common", (), {"with_cf": False, "with_bk": True, "bk_diagrams": ['B211', 'B211fnl', 'Bstoch1', 'Bstoch2']})()

    def make_bird(fill):
        bird = Bispectrum.__new__(Bispectrum)
        bird.co = common
        bird.f, bird.H, bird.DA = fill + 0.1, fill + 0.2, fill + 0.3
        bird.with_fnl = True
        bird.with_stoch = False
        bird.with_nnlo_counterterm = False
        bird.tree_level = True
        bird.with_bk_nnlo = False
        bird.P11l = np.full((1, 1, 2), fill + 1.0)
        bird.Pctl = np.full((1, 1, 2), fill + 2.0)
        bird.Ploopl = np.full((1, 1, 2), fill + 3.0)
        bird.Pfnll = np.full((1, 2, 1, 2), fill + 4.0)
        bird.B211 = np.full((1, 2, 2), fill + 5.0)
        bird.Bstoch2 = np.full((1, 1, 2), fill + 6.0)
        bird.B211fnl = np.arange(80.).reshape(1, 2, 20, 2) + fill + 7.0
        return bird

    source = make_bird(0.0)
    clone = make_bird(-10.0)
    packed = source.concatenate()
    consumed = clone.unravel(packed)

    assert consumed == packed.size
    np.testing.assert_array_equal(clone.Pfnll, source.Pfnll)
    np.testing.assert_array_equal(clone.B211fnl, source.B211fnl)
