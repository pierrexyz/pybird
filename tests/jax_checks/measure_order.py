"""The jitted H-measure must see the model cached at the mode (otherwise 'H' silently reduces to 'F')."""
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
    x = np.linspace(0.02, 0.16, 8)
    multipoles = np.vstack((1000.0 / (1.0 + 10.0 * x), -200.0 * x))
    covariance = np.diag(np.linspace(1.0, 2.0, multipoles.size))
    tmp = Path(tempfile.mkdtemp())
    save_hdf5(tmp / "likelihood.h5", {"sky_1": _write_pk_sky(ReadWrite(), x, multipoles, covariance)})
    config = {"output": "bPk", "data_path": str(tmp), "data_file": "likelihood.h5", "multipole": 2, "eft_basis": "eth",
              "sky": {"sky_1": {"min_pk": [float(x[0])] * 2, "max_pk": [float(x[-1])] * 2}},
              "with_resum": False, "with_stoch": False, "with_ap": False, "with_survey_mask": False, "with_binning": False,
              "write": {"save": False, "fake": False, "plot": False, "show": False, "out_path": str(tmp), "out_name": "x"},
              "eft_prior": {name: {"type": "gauss", "mean": [0.0], "range": [1.0]} for name in ("Bb1", "Bb2", "Bb5", "Bb3", "Bb8", "Bc1", "Bc2", "Bc3", "Bc4")}}
    cosmo = {"omega_b": 0.02235, "omega_cdm": 0.120, "h": 0.675, "ln10^{10}A_s": 3.044, "n_s": 0.965}
    fiducial = {"Bb1": 1.9, "Bb2": 0.0, "Bb5": 0.0, "Bb3": 0.0, "Bb8": 0.0, "Bc1": 0.0, "Bc2": 0.0, "Bc3": 0.0, "Bc4": 0.0}  # counterterms fixed to 0
    inference = Inference([], cosmo, config, boltzmann="Symbolic", free_nuisance_name=["Bb1", "Bb2", "Bb5"], fiducial_nuisance=fiducial, verbose=False)
    inference.l["maxp_pos"] = {"Bb1": 1.9, "Bb2": 0.0, "Bb5": 0.0}  # stands in for a minimisation
    get_logp, initial_pos, _ = inference.init(measure=True, hessian_type="H", verbose=False)
    assert inference.L.Tng_k_cache is not None
    point = np.asarray(initial_pos) + np.array([0.3, 0.2, -0.1])  # away from the mode, where H and F differ
    measure = float(get_logp(point)) - float(inference._logp(point))  # measure term of the jitted log-posterior
    measure_H, measure_F = (float(inference._logm(point, hessian_type=h)) for h in ("H", "F"))
    np.testing.assert_allclose(measure, measure_H, rtol=1e-6, atol=1e-3)
    assert abs(measure_H - measure_F) > 1e-2 * abs(measure_F), (measure_H, measure_F)
    print("ok", measure, measure_H, measure_F)


if __name__ == "__main__":
    main()
