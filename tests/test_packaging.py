"""Packaging: supported Python versions, optional extras (JAX, Cobaya), packaged data, the NumPy backend without JAX, and no pointers to development material."""
from importlib.resources import files
from pathlib import Path
import subprocess
import sys
import tomllib

from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]


def _project_metadata():
    with (ROOT / "pyproject.toml").open("rb") as stream:
        return tomllib.load(stream)["project"]


def test_python_metadata_supports_312_and_newer():
    project = _project_metadata()

    assert project["requires-python"] == ">=3.12"
    assert "Programming Language :: Python :: 3.12" in project["classifiers"]
    assert "Programming Language :: Python :: 3.13" in project["classifiers"]
    assert not any(
        f"Programming Language :: Python :: 3.{minor}" in project["classifiers"]
        for minor in range(8, 12)
    )


def test_jax_is_only_an_optional_dependency():
    project = _project_metadata()
    core = {Requirement(value).name for value in project["dependencies"]}
    jax = {
        Requirement(value).name
        for value in project["optional-dependencies"]["jax"]
    }

    assert "jax" not in core
    assert {"jax", "jaxlib", "flax", "interpax"} <= jax


def test_cobaya_is_an_optional_dependency():
    project = _project_metadata()
    core = {Requirement(value).name for value in project["dependencies"]}
    cobaya = {
        Requirement(value).name
        for value in project["optional-dependencies"]["cobaya"]
    }

    assert "cobaya" not in core
    assert cobaya == {"cobaya"}


def test_packaged_runtime_data_is_discoverable():
    package = files("pybird")

    assert package.joinpath("emu_data", "k_emu.h5").is_file()
    assert package.joinpath("emu_data", "knots.h5").is_file()
    assert package.joinpath("data", "eh_spec.dat").is_file()


def test_numpy_backend_import_does_not_require_jax(child_env):
    script = """
import importlib.abc
import sys

class BlockJax(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'jax' or fullname.startswith('jax.'):
            raise ImportError('JAX intentionally unavailable')
        return None

sys.meta_path.insert(0, BlockJax())
from pybird.correlator import Correlator
from pybird.symbolic import Symbolic
assert Correlator and Symbolic
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=child_env(),
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_package_has_no_pointers_to_development_material():
    """The public tree has no work/, notes/, tests/accuracy/ or plan files: the package must not cite them, nor absolute home paths."""
    import re
    pattern = re.compile(r"work/|notes/|tests/accuracy|docs/plan|docs/logs|docs/physics|pybird-dev|pybird-milan|/Users/|/home/")
    hits = [f"{p.relative_to(ROOT)}:{i}" for p in sorted((ROOT / "pybird").rglob("*.py")) for i, line in enumerate(p.read_text().splitlines(), 1) if pattern.search(line)]
    hits += ["pybird/data/loop_matrices.json"] if pattern.search((ROOT / "pybird" / "data" / "loop_matrices.json").read_text()) else []
    assert not hits, hits
