"""The power-spectrum emulator: packaged assets, initialisation and model loading (JAX)."""
from importlib.resources import files

import numpy as np
import pytest

from pybird.common import Common


def test_emulator_assets_are_package_resources():
    data = files("pybird").joinpath("emu_data")
    expected = {
        "k_emu.h5",
        "knots.h5",
        "ploopl_mono_80knots_jax_model.h5",
        "irps11_80knots_jax_model.h5",
    }

    assert expected <= {entry.name for entry in data.iterdir()}


@pytest.mark.jax
def test_emulator_initializes_with_current_public_signature():
    pytest.importorskip("jax")
    pytest.importorskip("flax")
    from pybird.emulator import Emulator

    emu_path = str(files("pybird").joinpath("emu_data"))
    common = Common(Nl=3, kmax=0.2, with_emu=True)
    emulator = Emulator(emu_path, load_models=False, co=common)

    assert emulator.emu_path == emu_path
    assert emulator.co is common
    assert emulator.knots.ndim == 1
    assert emulator.co.Nk == emulator.co.k.size
    assert np.all(np.diff(np.asarray(emulator.knots)) > 0.0)


@pytest.mark.slow
@pytest.mark.jax
def test_emulator_models_load_from_packaged_data():
    pytest.importorskip("jax")
    pytest.importorskip("flax")
    from pybird.emulator import Emulator

    emu_path = str(files("pybird").joinpath("emu_data"))
    emulator = Emulator(emu_path, co=Common(Nl=3, kmax=0.2, with_emu=True))

    assert hasattr(emulator, "emu_ploopl_mono")
    assert hasattr(emulator, "emu_IRPs11")
