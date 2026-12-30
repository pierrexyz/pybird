"""Compare the native and Cobaya BOSS DR12 likelihoods."""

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
    "h": 0.675,
    "ln10^{10}A_s": 3.044,
    "n_s": 0.965,
    "N_ncdm": 1,
    "N_ur": 2.0328,
    "m_ncdm": 0.06,
}
FIDUCIAL_NUISANCE = {
    "Bb1_cmass_ngc": 2.00,
    "Bb2_cmass_ngc": 0.50,
    "Bb5_cmass_ngc": 0.50,
    "Bb1_cmass_sgc": 2.00,
    "Bb2_cmass_sgc": 0.50,
    "Bb5_cmass_sgc": 0.50,
    "Bb1_lowz_ngc": 1.90,
    "Bb2_lowz_ngc": 0.50,
    "Bb5_lowz_ngc": 0.50,
    "Bb1_lowz_sgc": 1.90,
    "Bb2_lowz_sgc": 0.50,
    "Bb5_lowz_sgc": 0.50,
}
CASES = {
    "pk": ("boss_pk_eth_4sky.yaml", "pybird_boss_dr12_pk.yaml"),
}


def evaluate(case="pk", verbose=True):
    likelihood_name, cobaya_name = CASES[case]
    config_path = ROOT / "data" / "eftboss" / "likelihood_config" / likelihood_name
    with config_path.open() as stream:
        likelihood_config = yaml.safe_load(stream)
    likelihood_config["data_path"] = str(config_path.parent.parent)
    likelihood_config["get_maxlkl"] = True
    likelihood_config["drop_logdet"] = True

    run_config = {
        "free_cosmo_name": [
            "omega_b", "omega_cdm", "h", "ln10^{10}A_s", "n_s"
        ],
        "fiducial_cosmo": FIDUCIAL_COSMOLOGY,
        "free_nuisance_name": list(FIDUCIAL_NUISANCE),
        "fiducial_nuisance": FIDUCIAL_NUISANCE,
        "boltzmann": "class",
    }
    run = Run(run_config, likelihood_config, ROOT, verbose=verbose)
    native = run.run(
        minimizers=["onestep"], output=True, plot_bestfit=False, verbose=verbose
    )
    native_chi2 = float(native["onestep"]["min chi2"])

    input_path = ROOT / "cobaya" / "input" / cobaya_name
    with input_path.open() as stream:
        cobaya_config = yaml.safe_load(stream)
    cobaya_config.pop("sampler", None)
    cobaya_config.pop("output", None)
    component = cobaya_config["likelihood"]["pybird.cobaya.PyBirdLikelihood"]
    component["config_file"] = str(config_path)
    component["config_overrides"] = {"get_maxlkl": True, "drop_logdet": True}

    fiducial_point = {
        "omega_b": FIDUCIAL_COSMOLOGY["omega_b"],
        "omega_cdm": FIDUCIAL_COSMOLOGY["omega_cdm"],
        "H0": 100. * FIDUCIAL_COSMOLOGY["h"],
        "logA": FIDUCIAL_COSMOLOGY["ln10^{10}A_s"],
        "ns": FIDUCIAL_COSMOLOGY["n_s"],
    }
    fiducial_point.update(FIDUCIAL_NUISANCE)

    posterior = get_model(cobaya_config).logposterior(fiducial_point, as_dict=True)
    cobaya_chi2 = float(-2. * next(iter(posterior["loglikes"].values())))
    return native_chi2, cobaya_chi2


def main(case="pk"):
    native_chi2, cobaya_chi2 = evaluate(case)
    print("native chi2 = %.6f" % native_chi2)
    print("Cobaya chi2 = %.6f" % cobaya_chi2)
    np.testing.assert_allclose(cobaya_chi2, native_chi2, rtol=5.e-4, atol=0.1)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--case", choices=tuple(CASES), default="pk")
    args = parser.parse_args()
    main(args.case)
