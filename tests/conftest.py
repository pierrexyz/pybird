"""Shared fixtures: a Symbolic linear cosmology, bias dictionaries per EFT basis, a one-sky likelihood dataset, the numerical reference, and the runner of the JAX checks."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import pybird
from pybird.io_pb import ReadWrite, save_hdf5
from pybird.symbolic import Symbolic


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_FILE = Path(__file__).parent / "data" / "reference.h5"
JAX_CHECKS = Path(__file__).parent / "jax_checks"


def _child_env(**updates):
    """Environment for a child Python: imports the pybird under test (not another installed checkout), JAX on the CPU unless set."""
    env = {**os.environ, "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS", "cpu"), **updates}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path(pybird.__file__).resolve().parents[1]), env.get("PYTHONPATH")]))
    return env


@pytest.fixture
def child_env():
    """_child_env(**updates): environment for a subprocess that must import the pybird under test."""
    return _child_env


@pytest.fixture
def run_check():
    """Run jax_checks/<name>.py in a fresh process (the JAX backend and its precision are fixed at import); fail with its output."""
    def run(name, *args, timeout=1200, **env):
        pytest.importorskip("jax")
        r = subprocess.run([sys.executable, str(JAX_CHECKS / f"{name}.py"), *map(str, args)], cwd=ROOT, env=_child_env(**env), capture_output=True, text=True, timeout=timeout)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
        return r
    return run


@pytest.fixture(scope="session")
def cosmological_parameters():
    return {
        "omega_b": 0.02235,
        "omega_cdm": 0.120,
        "h": 0.675,
        "ln10^{10}A_s": 3.044,
        "n_s": 0.965,
    }


@pytest.fixture(scope="session")
def linear_cosmology(cosmological_parameters):
    kk = np.geomspace(1e-5, 2.0, 512)
    engine = Symbolic()
    engine.set(cosmological_parameters)
    engine.compute(kk, 0.57)
    return {
        "kk": kk,
        "pk_lin": np.asarray(engine.pk_lin),
        "pk_lin_2": None,
        "D": engine.D,
        "f": engine.f,
        "DA": engine.DA,
        "H": engine.H,
        "z": 0.57,
        "Omega0_m": engine.c["Omega_m"],
    }


BK_TRIANGLES = np.array([[0.05, 0.06, 0.08], [0.05, 0.08, 0.10], [0.06, 0.10, 0.12]]) # (3, Nt): k1 <= k2 <= k3 per column


@pytest.fixture
def tree_config():
    """tree_config(**updates): a tree-level, unbinned bispectrum config on BK_TRIANGLES, without resummation or exact time"""
    def factory(**updates):
        return {"output": "bBk", "z": 0.57, "k123": BK_TRIANGLES, "bk_binsize": 0.01, "with_bk_tree_level": True, "with_bk_binning": False,
                "with_bk_resum": False, "with_exact_time": False, **updates}
    return factory


@pytest.fixture
def make_bias():
    def factory(correlator, **updates):
        bias = {name: 0.0 for name in correlator.eft_parameters_list}
        defaults = {
            "eth": {"Bb1": 1.95, "Bb2": 0.41, "Bb5": 0.41},
            "eftoflss": {"b1": 1.95, "b2": 0.41, "b3": -0.36, "b4": 0.41},
            "westcoast": {"b1": 1.95, "c2": 0.41, "b3": -0.36, "c4": 0.41},
            "eastcoast": {"b1": 1.95, "bt2": 0.41, "bG2": -0.36, "bGamma3": 0.41},
            "pbj": {"b1": 1.95, "bt2": 0.41, "bG2": -0.36, "bGamma3": 0.41},
        }
        bias.update(defaults[correlator.c["eft_basis"]])
        bias.update(updates)
        return bias

    return factory


def _write_pk_sky(writer, x, multipoles, covariance):
    sky = {}
    writer.write_common(
        sky,
        zmin=0.50,
        zmax=0.65,
        zeff=0.57,
        Omega_m_fid=0.31,
        H_fid=1.0,
        D_fid=1.0,
    )
    writer.write_pk(
        sky,
        mult_pk=multipoles.shape[0],
        kk=x,
        pk=multipoles,
        cov_pk=covariance,
        nsims=2048,
    )
    return sky


@pytest.fixture
def likelihood_dataset(tmp_path):
    x = np.linspace(0.02, 0.16, 8)
    multipoles = np.vstack((1000.0 / (1.0 + 10.0 * x), -200.0 * x))
    covariance = np.diag(np.linspace(1.0, 2.0, multipoles.size))
    data_path = tmp_path / "likelihood.h5"
    save_hdf5(data_path, {"sky_1": _write_pk_sky(ReadWrite(), x, multipoles, covariance)})

    config = {
        "output": "bPk",
        "data_path": str(tmp_path),
        "data_file": data_path.name,
        "sky": {
            "sky_1": {
                "min_pk": [float(x[0]), float(x[0])],
                "max_pk": [float(x[-1]), float(x[-1])],
            }
        },
        "multipole": 2,
        "eft_basis": "eth",
        "with_resum": False,
        "with_stoch": False,
        "with_ap": False,
        "with_survey_mask": False,
        "with_binning": False,
        "eft_prior": {
            "Bb1": {"type": "gauss", "mean": [1.9], "range": [0.5]},
            "Bb2": {"type": "gauss", "mean": [0.0], "range": [1.0]},
            "Bb5": {"type": "gauss", "mean": [0.0], "range": [1.0]},
        },
    }
    return config, x, multipoles, covariance


@pytest.fixture(scope="session")
def reference_data():
    from pybird.io_pb import load_hdf5

    return load_hdf5(REFERENCE_FILE)
