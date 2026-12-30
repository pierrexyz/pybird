"""DESI DR1 FS + BAO with Cobaya: the cobaya/check_desi_dr1_fs_bao.py checker and the cobaya/run_desi_dr1_fs_bao.ipynb notebook (slow, need the cobaya extra and classy)."""
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
COBAYA_DIR = ROOT / "cobaya"


def _require_cobaya_stack():
    pytest.importorskip("cobaya")
    pytest.importorskip("classy")


@pytest.mark.slow
@pytest.mark.cobaya
def test_desi_cobaya_checker(tmp_path, child_env):
    _require_cobaya_stack()
    env = child_env(MPLCONFIGDIR=str(tmp_path / "matplotlib"), JAX_PLATFORMS="cpu")
    result = subprocess.run(
        [sys.executable, COBAYA_DIR / "check_desi_dr1_fs_bao.py", "--sky", "LRG2"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "native chi2" in result.stdout
    assert "Cobaya chi2" in result.stdout


@pytest.mark.slow
@pytest.mark.cobaya
def test_desi_cobaya_notebook(tmp_path, child_env):
    _require_cobaya_stack()
    env = child_env(JUPYTER_CONFIG_DIR=str(tmp_path / "jupyter-config"), JUPYTER_DATA_DIR=str(tmp_path / "jupyter-data"),
                    JUPYTER_RUNTIME_DIR=str(tmp_path / "jupyter-runtime"), MPLCONFIGDIR=str(tmp_path / "matplotlib"), JAX_PLATFORMS="cpu")
    output = tmp_path / "run_desi_dr1_fs_bao.executed.ipynb"
    jupyter = Path(sys.executable).with_name("jupyter")
    result = subprocess.run(
        [
            jupyter,
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "run_desi_dr1_fs_bao.ipynb",
            "--output",
            output.name,
            f"--output-dir={tmp_path}",
            "--ExecutePreprocessor.timeout=180",
            "--ExecutePreprocessor.kernel_name=python3",
        ],
        cwd=COBAYA_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    notebook = json.loads(output.read_text())
    errors = [
        item
        for cell in notebook["cells"]
        for item in cell.get("outputs", [])
        if item.get("output_type") == "error"
    ]
    assert errors == []
