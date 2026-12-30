"""Download and cache of the bispectrum loop matrices (loop_matrices.py): SHA-256 checks, failed transfers, cache repair, release URLs, the pybird-download-matrices command."""
import hashlib
import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from pybird import loop_matrices as matrices


@pytest.fixture
def matrix_source(tmp_path, monkeypatch):
    name = "Mbisp_l0mu0_k3slope_12_7_9.h5"
    payload = b"fixture matrix contents"
    source = tmp_path / "source"
    source.mkdir()
    (source / name).write_bytes(payload)
    cache = tmp_path / "cache"
    manifest = {"base_url": None, "files": {
        name: {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    }}
    monkeypatch.setattr(matrices, "matrix_manifest", lambda: manifest)
    monkeypatch.setattr(matrices, "_get_path_cache", lambda: str(cache))
    for key in ("PYBIRD_LOOP_MATRIX_BASE_URL", "GH_TOKEN", "GITHUB_TOKEN"): monkeypatch.delenv(key, raising=False)
    matrices._release_assets.cache_clear()
    return name, payload, source, cache


def test_download_verified_and_reused_without_network(matrix_source, monkeypatch):
    name, payload, source, cache = matrix_source
    path = matrices.download_matrix(name, base_url=source.as_uri())
    assert path == cache / name
    assert path.read_bytes() == payload
    assert not list(cache.glob("*.part"))
    monkeypatch.setattr(matrices, "urlopen", lambda *a, **kw: pytest.fail("Cache reuse accessed network"))
    assert matrices.download_matrix(name) == path


@pytest.mark.parametrize("contents", [b"too short", b"x" * 23, b"x" * 100])
def test_failed_verification_preserves_existing_file(matrix_source, contents):
    name, _, source, cache = matrix_source
    cache.mkdir()
    destination = cache / name
    destination.write_bytes(b"existing custom matrix")
    (source / name).write_bytes(contents)
    with pytest.raises(ValueError, match="size|SHA256"):
        matrices.download_matrix(name, base_url=source.as_uri(), force=True)
    assert destination.read_bytes() == b"existing custom matrix"
    assert not list(cache.glob("*.part"))


def test_failed_transfer_cleans_up(matrix_source, monkeypatch):
    name, _, source, cache = matrix_source

    def fail(*args, **kwargs):
        raise OSError("connection interrupted")

    monkeypatch.setattr(matrices, "urlopen", fail)
    with pytest.raises(OSError, match="connection interrupted"):
        matrices.download_matrix(name, base_url=source.as_uri())
    assert not (cache / name).exists()
    assert not list(cache.glob("*.part"))


def test_resolver_downloads_missing_default_only(matrix_source, monkeypatch, tmp_path):
    name, payload, source, cache = matrix_source
    monkeypatch.setenv("PYBIRD_LOOP_MATRIX_BASE_URL", source.as_uri())
    assert matrices.ensure_loop_matrix(cache / name).read_bytes() == payload
    custom = tmp_path / "custom" / name
    with pytest.raises(FileNotFoundError, match="Custom loop matrix"):
        matrices.ensure_loop_matrix(custom)
    custom.parent.mkdir()
    custom.write_bytes(b"custom matrix is intentionally different")
    assert matrices.ensure_loop_matrix(custom) == custom


RELEASE = "https://github.com/owner/repo/releases/download/loop-matrices-v1"


def test_github_release_with_token_uses_api(matrix_source, monkeypatch):
    name, payload, _, cache = matrix_source
    requests = []

    def fake_urlopen(request, timeout=None):
        requests.append(request)
        if request.full_url.endswith("/releases/tags/loop-matrices-v1"):
            return io.BytesIO(json.dumps({"assets": [{"name": name, "url": "https://api.github.com/repos/owner/repo/releases/assets/7"}]}).encode())
        return io.BytesIO(payload)

    monkeypatch.setenv("GH_TOKEN", "secret")
    monkeypatch.setattr(matrices, "urlopen", fake_urlopen)
    assert matrices.download_matrix(name, base_url=RELEASE).read_bytes() == payload
    assert [r.full_url for r in requests] == ["https://api.github.com/repos/owner/repo/releases/tags/loop-matrices-v1", "https://api.github.com/repos/owner/repo/releases/assets/7"]
    assert requests[1].get_header("Accept") == "application/octet-stream"
    assert all(r.unredirected_hdrs["Authorization"] == "Bearer secret" and "Authorization" not in r.headers for r in requests)
    with pytest.raises(FileNotFoundError, match="not an asset"):
        matrices._open_matrix(RELEASE, "missing.h5")


def test_github_release_without_token_explains_404(matrix_source, monkeypatch):
    name = matrix_source[0]

    def not_found(url, timeout=None):
        raise HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(matrices, "urlopen", not_found)
    with pytest.raises(FileNotFoundError, match="GH_TOKEN or GITHUB_TOKEN"):
        matrices.download_matrix(name, base_url=RELEASE)
    assert not list(matrix_source[3].glob("*.part"))


def test_no_source_or_unregistered_quadrupole_has_actionable_error(matrix_source):
    name, _, _, cache = matrix_source
    with pytest.raises(FileNotFoundError, match="pybird-download-matrices"):
        matrices.ensure_loop_matrix(cache / name)
    with pytest.raises(ValueError, match="No verified download"):
        matrices.ensure_loop_matrix(cache / "Mbisp_l2mu1_kspline_compressed.h5")


def test_resolver_reuses_verified_cache_without_network(matrix_source, monkeypatch):
    name, payload, _, cache = matrix_source
    cache.mkdir()
    path = cache / name
    path.write_bytes(payload)
    monkeypatch.setattr(matrices, "urlopen", lambda *a, **kw: pytest.fail("Cache reuse accessed network"))
    assert matrices.ensure_loop_matrix(path) == path


@pytest.mark.parametrize("same_size", [False, True])
@pytest.mark.parametrize("symlink", [False, True])
def test_resolver_rejects_invalid_cache_without_source(matrix_source, tmp_path, same_size, symlink):
    name, payload, _, cache = matrix_source
    cache.mkdir()
    path = cache / name
    target = tmp_path / "old_matrix.h5" if symlink else path
    contents = b"x" * len(payload) if same_size else b"truncated"
    target.write_bytes(contents)
    if symlink:
        path.symlink_to(target)
    with pytest.raises(FileNotFoundError, match="Missing or unverified.*"):
        matrices.ensure_loop_matrix(path)
    assert path.read_bytes() == contents
    assert path.is_symlink() == symlink


def test_resolver_repairs_invalid_cache_from_verified_source(matrix_source, monkeypatch):
    name, payload, source, cache = matrix_source
    cache.mkdir()
    path = cache / name
    path.write_bytes(b"x" * len(payload))
    monkeypatch.setenv("PYBIRD_LOOP_MATRIX_BASE_URL", source.as_uri())
    assert matrices.ensure_loop_matrix(path) == path
    assert path.read_bytes() == payload


def test_resolver_preserves_cache_when_replacement_is_invalid(matrix_source, monkeypatch):
    name, payload, source, cache = matrix_source
    cache.mkdir()
    path = cache / name
    contents = b"x" * len(payload)
    path.write_bytes(contents)
    (source / name).write_bytes(b"y" * len(payload))
    monkeypatch.setenv("PYBIRD_LOOP_MATRIX_BASE_URL", source.as_uri())
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        matrices.ensure_loop_matrix(path)
    assert path.read_bytes() == contents
    assert not list(cache.glob("*.part"))


def test_resolver_keeps_unregistered_cache_files(matrix_source):
    _, _, _, cache = matrix_source
    cache.mkdir()
    path = cache / "Mbisp_kspline_custom_grid_compressed.h5"
    path.write_bytes(b"custom grid without a release checksum")
    assert matrices.ensure_loop_matrix(path) == path


def test_list_needs_no_source_or_cache(matrix_source, capsys):
    name, _, _, cache = matrix_source
    matrices.main(["--list"])
    assert name in capsys.readouterr().out
    assert not cache.exists()


def test_command_downloads_all_four_by_default(matrix_source, monkeypatch):
    name, payload, source, cache = matrix_source
    manifest = matrices.matrix_manifest()
    for index in (1, 2, 3):
        extra_name = f"Mbisp_l2mu{index}_kspline_compressed.h5"
        contents = payload + bytes([index])
        (source / extra_name).write_bytes(contents)
        manifest["files"][extra_name] = {
            "size": len(contents), "sha256": hashlib.sha256(contents).hexdigest()
        }
    matrices.main(["--source-dir", str(source)])
    assert {p.name for p in cache.iterdir()} == set(manifest["files"])
    assert all(matrices._verified(cache / key, entry) for key, entry in manifest["files"].items())


def test_command_installs_selected_basis_only(matrix_source):
    name, payload, source, cache = matrix_source
    manifest = matrices.matrix_manifest()
    manifest["files"][name]["basis"] = "legendre"
    extra_name = "Mbisp_kspline_asym_0p21_0p42_compressed.h5"
    (source / extra_name).write_bytes(payload + b"asym")
    manifest["files"][extra_name] = {"size": len(payload) + 4, "sha256": hashlib.sha256(payload + b"asym").hexdigest(), "basis": "tripoSH"}
    matrices.main(["--source-dir", str(source), "--basis", "tripoSH"])
    assert {p.name for p in cache.iterdir()} == {extra_name}


def test_packaged_manifest_and_entry_point():
    import tomllib
    from pybird.bk_common import loop_matrix_name, loop_matrix_ext_name

    manifest = matrices.matrix_manifest()
    release = "https://github.com/pierrexyz/pybird/releases/download/loop-matrices-v1"
    labels = ("l0mu0", "l2mu1", "l2mu2", "l2mu3")
    names = {"%s_v4%s" % ("tripoSH" if tsh else "legendre", "_boost" if b == 2 else ""): {loop_matrix_name(l, tsh, b) for l in labels}
             for tsh in (False, True) for b in (1, 2)} # the defaults, bk_common.LOOP_GRID
    names["legendre_v4_kmax0p31"] = {loop_matrix_ext_name(l) for l in labels} # their extension, bk_common.LOOP_GRID_EXT
    assert {basis: {n for n, e in manifest["files"].items() if e["basis"] == basis} for basis in names} == names and len(manifest["files"]) == 20
    assert len({entry["sha256"] for entry in manifest["files"].values()}) == 20
    assert manifest["base_url"] == release and all(e["base_url"] == release for e in manifest["files"].values())
    entry = manifest["files"]["Mbisp_l0mu0_k3slope_12_7_9.h5"]
    assert entry["size"] > 0
    assert len(bytes.fromhex(entry["sha256"])) == 32
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)
    assert project["project"]["scripts"]["pybird-download-matrices"] == "pybird.loop_matrices:main"


def test_file_release_url_overrides_the_manifest_default(matrix_source, tmp_path):
    name, payload, source, cache = matrix_source
    manifest = matrices.matrix_manifest()
    manifest["base_url"] = (tmp_path / "missing").as_uri() # newer release: does not hold this file
    manifest["files"][name]["base_url"] = source.as_uri()
    assert matrices.download_matrix(name).read_bytes() == payload
