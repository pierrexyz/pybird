"""BOSS DR12 with Cobaya: the input files, and the cobaya/check_boss_dr12.py checker (slow, needs the cobaya extra)."""
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest
import yaml



ROOT = Path(__file__).resolve().parents[1]
COBAYA_DIR = ROOT / "cobaya"
INPUT_DIR = COBAYA_DIR / "input"
SKIES = ("cmass_ngc", "cmass_sgc", "lowz_ngc", "lowz_sgc")


def _require_cobaya_stack():
    pytest.importorskip("cobaya")
    pytest.importorskip("classy")


@pytest.mark.parametrize(
    ("filename", "config_file", "n_marginalized", "expected_count"),
    [
        ("pybird_boss_dr12_pk.yaml", "boss_pk_eth_4sky.yaml", 9, 17),
    ],
)
def test_boss_cobaya_inputs(filename, config_file, n_marginalized, expected_count):
    cobaya = pytest.importorskip("pybird.cobaya")
    with (INPUT_DIR / filename).open() as stream:
        config = yaml.safe_load(stream)
    component = config["likelihood"]["pybird.cobaya.PyBirdLikelihood"]

    assert component["config_file"] == "likelihood_config/%s" % config_file
    assert component["n_cosmo_params"] == 5
    assert len(component["input_params"]) == 3 * len(SKIES)
    assert cobaya._resolve_config_path(component["config_file"]).is_file()

    likelihood = cobaya.PyBirdLikelihood.__new__(cobaya.PyBirdLikelihood)
    likelihood.c = {"sky": {sky: {} for sky in SKIES}}
    likelihood._free_b_name = component["input_params"]
    likelihood.n_cosmo_params = component["n_cosmo_params"]
    likelihood.L = SimpleNamespace(Ng=n_marginalized)
    assert likelihood.get_covariance_parameter_counts() == [expected_count] * 4


@pytest.mark.slow
@pytest.mark.cobaya
def test_boss_cobaya_checker(tmp_path, child_env, case="pk"):
    _require_cobaya_stack()

    env = child_env(MPLCONFIGDIR=str(tmp_path / "matplotlib"), JAX_PLATFORMS="cpu")
    result = subprocess.run(
        [sys.executable, COBAYA_DIR / "check_boss_dr12.py", "--case", case],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "native chi2" in result.stdout
    assert "Cobaya chi2" in result.stdout
