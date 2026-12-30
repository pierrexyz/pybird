"""Generate compact numerical references from a selected PyBird checkout."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from pybird.correlator import Correlator
from pybird.io_pb import ReadWrite, save_hdf5
from pybird.symbolic import Symbolic


COSMOLOGY = {
    "omega_b": 0.02235,
    "omega_cdm": 0.120,
    "h": 0.675,
    "ln10^{10}A_s": 3.044,
    "n_s": 0.965,
}


def get_linear_cosmology():
    kk = np.geomspace(1e-5, 2.0, 512)
    engine = Symbolic()
    engine.set(COSMOLOGY)
    engine.compute(kk, 0.57)
    return kk, np.asarray(engine.pk_lin), engine


def get_bias(correlator, values):
    bias = {name: 0.0 for name in correlator.eft_parameters_list}
    bias.update(values)
    return bias


def generate(output):
    kk, pk_lin, engine = get_linear_cosmology()
    cosmo = {"kk": kk, "pk_lin": pk_lin, "f": engine.f}

    kd = np.array([0.02, 0.05, 0.08, 0.12, 0.18])
    pk_correlator = Correlator(
        {
            "output": "bPk",
            "multipole": 3,
            "xdata": kd,
            "eft_basis": "eftoflss",
            "with_resum": True,
            "with_stoch": True,
            "fftaccboost": 1,
        }
    )
    pk_correlator.compute(cosmo)
    legacy_bias = get_bias(
        pk_correlator,
        {"b1": 1.95, "b2": 0.41, "b3": -0.36, "b4": 0.41,
         "cct": 0.18, "cr1": -0.84, "cr2": -0.81,
         "ce0": 1.50, "ce1": 0.0, "ce2": -1.63},
    )
    pk = np.asarray(pk_correlator.get(legacy_bias))

    sd = np.array([30.0, 60.0, 90.0, 120.0, 150.0])
    cf_correlator = Correlator(
        {
            "output": "bCf",
            "multipole": 3,
            "xdata": sd,
            "eft_basis": "eftoflss",
            "with_resum": True,
            "with_stoch": False,
            "fftaccboost": 1,
            "optiresum": False,  # the pre-2026-12-09 Cf defaults (now NFFT 1024 and optiresum)
        }
    )
    cf_correlator.compute(cosmo)
    cf = np.asarray(cf_correlator.get(legacy_bias))

    k123 = np.array(
        [[0.05, 0.06, 0.08], [0.05, 0.08, 0.10], [0.06, 0.10, 0.12]]
    )
    bk_correlator = Correlator(
        {
            "output": "bBk",
            "z": 0.57,
            "k123": k123,
            "bk_binsize": 0.01,
            "with_bk_tree_level": True,
            "with_bk_binning": True,
            "with_bk_resum": False,
        }
    )
    bk_correlator.compute(COSMOLOGY, cosmo_module="Symbolic")
    bk_bias = get_bias(
        bk_correlator,
        {"Bb1": 1.95, "Bb2": 0.41, "Bb5": 0.41},
    )
    bk = np.asarray(bk_correlator.get(bk_bias))

    writer = ReadWrite()
    reference = {
        "input": {
            "kk": kk,
            "pk_lin": pk_lin,
            "f": engine.f,
        }
    }
    writer.write_common(reference, 0.50, 0.65, 0.57, 0.31, 1.0, 1.0)
    writer.write_pk(reference, 3, kd, pk, np.eye(pk.size), nsims=0)
    writer.write_cf(reference, 3, sd, cf, np.eye(cf.size), nsims_cov_cf=0)
    writer.write_bk(reference, bk, k123=k123, cov_bk=np.eye(bk.size), nsims=0)
    reference["bBk"].pop("bk_multipole", None)
    reference["bBk"].pop("multipole_meta", None)
    save_hdf5(output, {"reference": reference})


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=Path(__file__).parent / "data" / "reference.h5",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generate(args.output)
