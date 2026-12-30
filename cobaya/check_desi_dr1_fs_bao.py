"""Compare the native and Cobaya DESI DR1 FS+BAO likelihoods."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import yaml
from cobaya.model import get_model

from pybird.run import Run


ROOT = Path(__file__).resolve().parents[1]
FIDUCIAL_COSMOLOGY = {
    "omega_b": 0.02235,
    "omega_cdm": 0.120,
    "H0": 67.36,
    "ln10^{10}A_s": 3.0364,
    "n_s": 0.9649,
}
FIDUCIAL_ALL_NUISANCE = {
    "b1_BGS": 1.631,
    "c2_BGS": 0.733,
    "b1_LRG1": 1.887,
    "c2_LRG1": 0.947,
    "b1_LRG2": 1.947,
    "c2_LRG2": 0.272,
    "b1_LRG3": 2.163,
    "c2_LRG3": 0.465,
    "b1_ELG2": 1.401,
    "c2_ELG2": 2.601,
    "b1_QSO": 2.186,
    "c2_QSO": 0.183,
}


def evaluate(sky="ALL", verbose=True):
    config_path = ROOT / "data" / "desi_dr1" / "likelihood_config_v1" / f"{sky}.yaml"
    with config_path.open() as stream:
        likelihood_config = yaml.safe_load(stream)
    likelihood_config["data_path"] = str(config_path.parent.parent)
    likelihood_config["get_maxlkl"] = True
    likelihood_config["drop_logdet"] = True

    nuisance = FIDUCIAL_ALL_NUISANCE if sky == "ALL" else {"b1": 2.0, "c2": 1.0}
    run_config = {
        "free_cosmo_name": [],
        "fiducial_cosmo": FIDUCIAL_COSMOLOGY,
        "fiducial_nuisance": nuisance,
        "boltzmann": "class",
    }
    run = Run(run_config, likelihood_config, ROOT, verbose=verbose)
    native = run.run(
        minimizers=["onestep"], output=True, plot_bestfit=False, verbose=verbose
    )
    native_chi2 = float(native["onestep"]["min chi2"])

    input_path = ROOT / "cobaya" / "input" / f"pybird_desi_dr1_kp_fs_bao_{sky}.yaml"
    with input_path.open() as stream:
        cobaya_config = yaml.safe_load(stream)
    cobaya_config.pop("sampler", None)
    cobaya_config.pop("output", None)
    component = cobaya_config["likelihood"]["pybird.cobaya.PyBirdLikelihood"]
    component["config_file"] = str(config_path)
    component["config_overrides"] = {"get_maxlkl": True, "drop_logdet": True}

    fiducial_point = dict(FIDUCIAL_COSMOLOGY)
    fiducial_point["logA"] = fiducial_point.pop("ln10^{10}A_s")
    fiducial_point["ns"] = fiducial_point.pop("n_s")
    fiducial_point.update(nuisance)

    posterior = get_model(cobaya_config).logposterior(fiducial_point, as_dict=True)
    cobaya_chi2 = float(-2 * next(iter(posterior["loglikes"].values())))
    return native_chi2, cobaya_chi2


def main(sky="ALL"):
    native_chi2, cobaya_chi2 = evaluate(sky)
    print("native chi2 = %.6f" % native_chi2)
    print("Cobaya chi2 = %.6f" % cobaya_chi2)
    np.testing.assert_allclose(cobaya_chi2, native_chi2, rtol=5e-4, atol=0.05)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--sky", choices=("ALL", "LRG2"), default="ALL")
    args = parser.parse_args()
    main(args.sky)
