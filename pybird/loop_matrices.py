"""Install checksum-verified bispectrum matrices into the PyBird cache.

No network access occurs on import. Files are fetched from the release named by
the bundled manifest, or from PYBIRD_LOOP_MATRIX_BASE_URL / --base-url. For a release of a
private repository (e.g. a fork), set GH_TOKEN or GITHUB_TOKEN to a token with read
access: GitHub release assets are then downloaded through the REST API.
"""
import argparse
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import re
import tempfile
from functools import lru_cache
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pybird.utils import _get_path_cache


def matrix_manifest():
    """The bundled manifest pybird/data/loop_matrices.json: {'version', 'base_url', 'files': {name: {size, sha256, basis, base_url, description}}}."""
    return json.loads(files("pybird").joinpath("data", "loop_matrices.json").read_text())


_GITHUB_RELEASE = re.compile(r"https://github\.com/([^/]+)/([^/]+)/releases/download/([^/]+)")


def _github_request(url, token, accept):
    """GitHub API request; the token is not forwarded to the signed storage URL GitHub redirects to."""
    request = Request(url, headers={"Accept": accept, "X-GitHub-Api-Version": "2022-11-28"})
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


@lru_cache
def _release_assets(owner, repo, tag, token):
    """Asset name -> API URL of a GitHub release."""
    with urlopen(_github_request(f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}", token, "application/vnd.github+json"), timeout=60) as response:
        return {asset["name"]: asset["url"] for asset in json.load(response)["assets"]}


def _open_matrix(source, name):
    """Open the download stream of a matrix; GitHub release assets go through the API when a token is set."""
    url, release, token = source.rstrip("/") + "/" + name, _GITHUB_RELEASE.fullmatch(source.rstrip("/")), os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if release and token:
        assets = _release_assets(*release.groups(), token)
        if name not in assets: raise FileNotFoundError(f"{name} is not an asset of release {release[3]} of {release[1]}/{release[2]}")
        return urlopen(_github_request(assets[name], token, "application/octet-stream"), timeout=60)
    try: return urlopen(url, timeout=60)
    except HTTPError as error:
        if release and error.code == 404: raise FileNotFoundError(f"{url} not found (HTTP 404). If the repository is private, set GH_TOKEN or GITHUB_TOKEN to a token with read access to it.") from error
        raise


def _verified(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]


def download_matrix(name, *, base_url=None,
                    cache_dir=None, force=False):
    """Fetch a known matrix atomically; reuse an existing verified copy.

    Source: base_url, else $PYBIRD_LOOP_MATRIX_BASE_URL, else the release of the
    manifest entry; HTTPS and local file:// directories are supported. Existing files
    are replaced only after the complete download passes size and SHA256 checks.
    A failed transfer leaves any existing file untouched. Returns the cached path.
    """
    manifest = matrix_manifest()
    if name not in manifest["files"]:
        raise ValueError(f"No verified download is registered for {name!r}. "
                         "Supply a validated matrix using bk_loop_matrix_path.")
    entry = manifest["files"][name]
    destination = Path(cache_dir if cache_dir is not None else _get_path_cache()) / name
    if not force and _verified(destination, entry):
        return destination
    source = base_url or os.environ.get("PYBIRD_LOOP_MATRIX_BASE_URL") or entry.get("base_url") or manifest.get("base_url") # files of older releases carry their own
    if not source:
        raise FileNotFoundError(
            f"Missing or unverified loop matrix: {destination}. "
            "No download URL is configured. "
            "Run pybird-download-matrices --base-url <HTTPS-directory-or-file-URI>, "
            "set PYBIRD_LOOP_MATRIX_BASE_URL, or supply bk_loop_matrix_path."
        )
    parsed = urlparse(source)
    if parsed.scheme not in ("https", "file") or parsed.query or parsed.fragment:
        raise ValueError("The matrix base URL must be an HTTPS or file:// directory without query or fragment")
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name} ({entry['size'] / 1024**2:.1f} MiB)", flush=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=name + ".",
                                         suffix=".part", delete=False) as output:
            temporary = Path(output.name)
            checksum = hashlib.sha256()
            size = 0
            with _open_matrix(source, name) as response:
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > entry["size"]:
                        raise ValueError(f"Downloaded {name} exceeds its expected size")
                    checksum.update(block)
                    output.write(block)
            if size != entry["size"] or checksum.hexdigest() != entry["sha256"]:
                raise ValueError(f"Size or SHA256 mismatch for {name}; the cache was not replaced")
        os.replace(temporary, destination)
        return destination
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def ensure_loop_matrix(path):
    """Verify registered default cache files and resolve missing matrices.

    Registered cache files must match the release size and SHA256. Missing or
    invalid copies are downloaded if a source is configured; otherwise an error
    explains how to install them. Existing custom paths and unregistered cache
    files are used unchanged.
    """
    path = Path(path)
    in_cache = path.parent.resolve() == Path(_get_path_cache()).resolve()
    if in_cache and path.name in matrix_manifest()["files"]:
        return download_matrix(path.name, cache_dir=path.parent)
    if path.is_file():
        return path
    if not in_cache:
        raise FileNotFoundError(f"Custom loop matrix does not exist: {path}")
    return download_matrix(path.name, cache_dir=path.parent)


def loop_grid_spec(paths):
    """Loop grid the matrices tabulate, from their 'pb_loop_grid' attribute (JSON: map ('k3_slope' or 'k2_axis'), kmin, kmax, nodes (3 counts), laws (3 grid_nodes argument lists));
    None for files without it (older matrices, no longer supported). An entry may be a list: a file followed by its extensions (stitched by bk_nonlinear._LoopMatMultiplier),
    each extending the grid of the previous one (its 'pb_loop_grid_base' attribute); the entry then tabulates the grid of the last one"""
    import h5py
    def attrs(path):
        with h5py.File(path, "r") as hfile: return [None if s is None else json.loads(s) for s in (hfile.attrs.get("pb_loop_grid"), hfile.attrs.get("pb_loop_grid_base"))]
    specs = []
    for entry in paths:
        files = [entry] if isinstance(entry, (str, os.PathLike)) else list(entry); spec = attrs(files[0])[0]
        for path in files[1:]:
            grid, base = attrs(path)
            if base is None or base != spec: raise ValueError(f"Loop matrix extension {path} does not extend the grid of {files[0]}: {base} against {spec}")
            spec = grid
        specs.append(spec)
    if any(s != specs[0] for s in specs): raise ValueError(f"Bispectrum loop matrices tabulate different grids: {dict(zip(map(str, paths), specs))}")
    return specs[0]


def order_loop_matrices(paths, multipoles):
    """Reorder the loop matrix entries to the internal Legendre components ``multipoles``, from their 'l', 'mu_i' attributes (monopole: mu_i = 0); every file of an entry (a file and its extensions) must carry the same component"""
    import h5py
    def label(path):
        with h5py.File(path, "r") as hfile: l, mu = hfile.attrs.get("l"), hfile.attrs.get("mu_i")
        if l is None or mu is None: raise ValueError(f"Loop matrix {path} carries no 'l', 'mu_i' attributes: cannot tell which Legendre component it tabulates.")
        return int(l), 0 if int(l) == 0 else int(mu)
    entries = {}
    for entry in paths:
        files = [entry] if isinstance(entry, (str, os.PathLike)) else list(entry); labels = {label(p) for p in files}
        if len(labels) > 1: raise ValueError(f"Loop matrix entry {files} mixes Legendre components {sorted(labels)}.")
        if (key := labels.pop()) in entries: raise ValueError(f"Two loop matrix entries tabulate the component l{key[0]}mu{key[1]}: {entries[key]} and {entry}.")
        entries[key] = entry
    keys = [(m['l'], 0 if m['l'] == 0 else m['mu_i']) for m in multipoles]
    if missing := [f"l{l}mu{mu}" for l, mu in keys if (l, mu) not in entries]: raise ValueError(f"No loop matrix for the internal components {missing}; supplied: {sorted(f'l{l}mu{mu}' for l, mu in entries)}.")
    return [entries[k] for k in keys]


def main(argv=None):
    """Command-line entry point ``pybird-download-matrices`` (``--list`` shows the registered files)."""
    manifest = matrix_manifest()
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--base-url", help="Directory hosting matrices; defaults to PYBIRD_LOOP_MATRIX_BASE_URL, then the release of the manifest")
    source.add_argument("--source-dir", type=Path, help="Install and verify matrices already downloaded to a local directory")
    parser.add_argument("--cache-dir", type=Path, help="Override the standard PyBird cache destination")
    parser.add_argument("--basis", action="append", choices=sorted({e.get("basis", "legendre") for e in manifest["files"].values()}),
                        help="Install the matrices of this bispectrum basis only (repeatable); default: all bases")
    parser.add_argument("--matrix", action="append", choices=sorted(manifest["files"]),
                        help="File to install (repeatable); default: all registered files of the selected bases")
    parser.add_argument("--list", action="store_true", help="Show registered files without downloading")
    parser.add_argument("--force", action="store_true", help="Download again even if the cached copy verifies")
    args = parser.parse_args(argv)
    base_url = args.source_dir.resolve().as_uri() if args.source_dir is not None else args.base_url
    names = args.matrix or [name for name, entry in manifest["files"].items() if args.basis is None or entry.get("basis", "legendre") in args.basis]
    if args.list:
        for name in names:
            entry = manifest["files"][name]
            print(f"{name} ({entry.get('basis', 'legendre')}): {entry['size'] / 1024**2:.1f} MiB; SHA256 {entry['sha256']}")
        return
    try:
        for name in names:
            path = download_matrix(name, base_url=base_url, cache_dir=args.cache_dir,
                                   force=args.force)
            print(f"Verified: {path}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

def spike_nodes(co, values, threshold=10.):
    """Corrupted nodes of the loop grid of co (bk_Common): values (rows, N) at its unique triangles (e.g. per-leg contractions); each node is predicted, along each cube axis, by the
    cubic through its 4 nearest other nodes on that line; a node is flagged when its value misses the prediction by more than threshold times the neighbours' magnitude along every
    axis whose stencil does not collapse (a spike: steep but smooth structure misses along one axis only). Returns {unique triangle: (cube axis, neighbours' triangles, weights)}, the
    stencil of its best prediction, from which the data of a flagged node can be repaired linearly"""
    import numpy as np
    xyz, P = [np.asarray(a) for a in co.xyz_low], np.asarray(co.p123_low).reshape([len(a) for a in co.xyz_low]); V = np.asarray(values)[:, P] # (rows, nx, ny, nz)
    size = np.asarray(co._k123_low).sum(axis=0) # perimeters: stencils whose nearest node differs in size by more than 2 extrapolate across scales, and do not count
    V = V[np.abs(V).reshape(len(V), -1).max(axis=1) > 1e-10*np.abs(V).max()] # non-vanishing rows
    miss, best = np.full(P.shape, np.inf), {}
    for ax in range(3):
        x, m = xyz[ax], P.shape[ax]
        for i in range(m):
            nb = [j for j in sorted(range(m), key=lambda j: abs(j - i)) if j != i][:4]
            w = np.array([np.prod([(x[i] - x[l])/(x[j] - x[l]) for l in nb if l != j]) for j in nb])
            g, q = np.moveaxis(V, ax + 1, -1), np.moveaxis(P, ax, -1)
            r = (np.abs(g[..., i] - np.tensordot(g[..., nb], w, axes=(-1, 0)))/(np.abs(g[..., nb]).max(axis=-1) + 1e-300)).max(axis=0) # worst row
            ok = np.apply_along_axis(lambda v: len(set(v)) == 5 and 0.5 <= size[v[0]]/size[v[-1]] <= 2., -1, q[..., nb + [i]]); r = np.where(ok, r, np.inf) # collapsed stencils, or across scales, do not count
            idx = np.moveaxis(np.indices(P.shape), ax + 1, -1)[..., i] # cube indices of the nodes i along this axis
            for c in zip(*[a.ravel() for a in idx]):
                c2 = tuple(c[k] for k in range(3)); rr = r[tuple(c2[k] for k in range(3) if k != ax)]
                if np.isfinite(rr) and rr < best.get(c2, (np.inf,))[0]: best[c2] = (rr, ax, [int(np.moveaxis(P, ax, -1)[tuple(c2[k] for k in range(3) if k != ax)][j]) for j in nb], w)
    out = {}
    for c2, (rr, ax, nbk, w) in best.items():
        if rr > threshold: out[int(P[c2])] = (ax, nbk, w)
    return out
