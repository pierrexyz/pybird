"""Taylor expansion of the cosmology-dependent pieces in (cosmology, vsmear^2) against the direct computation, with redshift smearing."""
import sys
import tempfile
from pathlib import Path

import numpy as np

from pybird.config import set_jax_enabled

set_jax_enabled(True)

from pybird.inference import Inference  # noqa: E402
from pybird.io_pb import ReadWrite, save_hdf5  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1]))
from conftest import _write_pk_sky  # noqa: E402


def main():
    x = np.linspace(0.02, 0.2, 10)
    multipoles = np.vstack((1000.0 / (1.0 + 10.0 * x), -200.0 * x))
    covariance = np.diag(np.linspace(1.0, 2.0, multipoles.size))
    tmp = Path(tempfile.mkdtemp())
    sky = _write_pk_sky(ReadWrite(), x, multipoles, covariance)
    dv = np.linspace(-3000., 3000., 2001)
    sky["redshift_error"] = {"dv": dv, "pdf": np.exp(-0.5 * (dv / 300.)**2), "dv_unit": "km/s"}
    sky["fid"]["H"] = 1.5  # E(z) of the fiducial conversion
    save_hdf5(tmp / "likelihood.h5", {"sky_1": sky})
    names = ("Bb1", "Bb2", "Bb5", "Bb3", "Bb8", "Bc1", "Bc2", "Bc3", "Bc4")
    config = {"output": "bPk", "data_path": str(tmp), "data_file": "likelihood.h5", "multipole": 2, "eft_basis": "eth",
              "sky": {"sky_1": {"min_pk": [float(x[0])] * 2, "max_pk": [float(x[-1])] * 2}}, "with_redshift_smearing": True,
              "with_resum": False, "with_stoch": False, "with_ap": False, "with_survey_mask": False, "with_binning": False,
              "write": {"save": False, "fake": False, "plot": False, "show": False, "out_path": str(tmp), "out_name": "x"},
              "eft_prior": {n: {"type": "gauss", "mean": [0.0], "range": [1.0]} for n in names}}
    cosmo = {"omega_b": 0.02235, "omega_cdm": 0.120, "h": 0.675, "ln10^{10}A_s": 3.044, "n_s": 0.965, "vsmear2": 4.0}  # vsmear2: cosmology-like, PyBird only
    fiducial = {**dict.fromkeys(names, 0.0), "Bb1": 1.9}
    inference = Inference(["ln10^{10}A_s", "vsmear2"], cosmo, config, boltzmann="Symbolic", free_nuisance_name=["Bb1", "Bb2", "Bb5"], fiducial_nuisance=fiducial,
                          flat_prior={"vsmear2": [0., 2500.]}, verbose=False)
    inference.l["maxp_pos"] = {"ln10^{10}A_s": 3.044, "vsmear2": 4.0, "Bb1": 1.9, "Bb2": 0.0, "Bb5": 0.0}  # stands in for a minimisation
    exact, _, _ = inference.init(jax_jit=True, verbose=False)
    taylor, x0, _ = inference.init(jax_jit=True, taylor=True, taylor_order=3, verbose=False)
    assert inference.T.x0.size == 2 and abs(float(inference.T.x0[1]) - 4.0) < 1e-12  # (ln10^10 A_s, vsmear^2)
    assert float(exact(np.asarray(x0) - np.array([0., 5., 0, 0, 0]))) < -1e29  # flat prior: vsmear^2 < 0 rejected
    for step in ([0.0, 0.0, 0, 0, 0], [0.02, 2.25, 0, 0, 0], [-0.02, -2.31, 0.1, 0, 0], [0.0, -4.0, 0, 0, 0]):  # vsmear^2 = 4, 6.25, 1.69, 0
        point = np.asarray(x0) + np.array(step)
        e, t = (np.asarray(inference._get_model(point, marg_lkl=False, taylor=taylor_)[0]) for taylor_ in (False, True))
        unsmeared = np.asarray(inference._get_model(np.r_[point[0], 0., point[2:]], marg_lkl=False)[0])
        print(f"vsmear^2 = {point[1]:.2f}: model max rel. diff Taylor vs exact {np.max(np.abs(t / e - 1)):.1e} (smearing effect {np.max(np.abs(e / unsmeared - 1)):.2f})")
        assert np.max(np.abs(t / e - 1)) < 1e-3, (point, np.max(np.abs(t / e - 1)))
    ### the tree-level angular grid, built lazily inside a first jitted call, must not leak into a second one
    import jax
    from pybird.correlator import Correlator
    k123 = jax.numpy.array([[.03, .05], [.04, .06], [.05, .08]])
    c = Correlator({"output": "bBk", "z": 0.57, "k123": k123, "k123_eff": k123, "with_bk_tree_level": True, "with_bk_resum": False, "with_bk_binning": False,
                    "H_fid": 1.5, "D_fid": 0.4, "with_redshift_smearing": True, "redshift_smearing_pdf": sky["redshift_error"]})
    cosmo_bk = {key: jax.numpy.asarray(value) for key, value in inference.L.correlator_sky[0].cosmo.items() if key in ("kk", "pk_lin")}
    cosmo_bk.update(f=0.8, D=0.7, z=0.57, Omega0_m=0.31, H=1.5, DA=0.4)
    def bk(v2, amplitude): c.compute({**cosmo_bk, "pk_lin": cosmo_bk["pk_lin"] * amplitude, "vsmear2": v2}); return c.bird.B211.sum()
    first, second = jax.jit(bk)(4., 1.), jax.jit(lambda v2: bk(v2, 1.))(4.)
    np.testing.assert_allclose(float(first), float(second), rtol=1e-12)
    ### Chebyshev surrogate: vsmear^2 on nodes with Taylor in ln10^10 A_s, then all on nodes; boxes of +-3 Fisher sigma within the flat prior
    for cheb in (["vsmear2"], "all"):
        inference.chebyshev, inference.chebyshev_nodes, inference.chebyshev_nsigma = cheb, {"vsmear2": 8}, 500.  # the toy data are too precise: wide boxes
        surrogate, _, _ = inference.init(jax_jit=True, taylor=True, verbose=False)
        box = inference.T.box
        assert set(box) == ({"vsmear2"} if cheb != "all" else {"ln10^{10}A_s", "vsmear2"}) and box["vsmear2"][0] >= 0.
        for a, v in [(.3, .2), (.7, .9), (.55, .45)]:  # fractions of the boxes, off the nodes
            point = np.asarray(x0).copy()
            point[0] = box["ln10^{10}A_s"][0] + a * np.diff(box["ln10^{10}A_s"])[0] if cheb == "all" else point[0] + .02 * (2 * a - 1)
            point[1] = box["vsmear2"][0] + v * np.diff(box["vsmear2"])[0]
            e, t = (np.asarray(inference._get_model(point, marg_lkl=False, taylor=taylor_)[0]) for taylor_ in (False, True))
            print(f"Chebyshev {cheb}, ln10^10 A_s = {point[0]:.4f}, vsmear^2 = {point[1]:.2f}: model max rel. diff vs exact {np.max(np.abs(t / e - 1)):.1e}")
            assert np.max(np.abs(t / e - 1)) < 1e-3, (cheb, point, np.max(np.abs(t / e - 1)))
        point[1] = box["vsmear2"][1] + 1.
        assert float(surrogate(point)) < -1e29  # the box is a hard bound
    fisher = inference.fisher_cache[1]
    assert inference.get_fisher(np.array(list(inference.l["maxp_pos"].values()))) is fisher  # computed once, reused
    print("ok")


if __name__ == "__main__":
    main()
