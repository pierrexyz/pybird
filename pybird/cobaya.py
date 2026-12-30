"""Cobaya likelihood adapter for PyBird."""

from pathlib import Path

import numpy as np
import yaml

from cobaya.likelihood import Likelihood

from pybird.utils import get_data_path


_BUNDLED_DATASETS = ("desi_dr1", "eftboss")


def _resolve_config_path(config_file):
    """The config file as given, else inside a bundled dataset (desi_dr1, eftboss; a leading data/<dataset>/ is dropped)."""
    path = Path(config_file).expanduser()
    if path.is_file():
        return path.resolve()

    parts = path.parts
    if len(parts) >= 2 and parts[0] == "data" and parts[1] in _BUNDLED_DATASETS:
        path = Path(*parts[2:])

    for dataset in _BUNDLED_DATASETS:
        bundled = get_data_path(dataset) / path
        if bundled.is_file():
            return bundled.resolve()

    raise FileNotFoundError(f"Could not find PyBird likelihood configuration: {config_file}")


class PyBirdLikelihood(Likelihood):
    """Cobaya component for the PyBird full-shape likelihood: the cobaya theory provides the linear P_cb, f, distances and r_drag,
    the EFT parameters are cobaya parameters (the marg_gauss ones are marginalised analytically).

    Cobaya options: ``config_file`` (likelihood config (YAML), a path or a path inside a bundled dataset: desi_dr1, eftboss); ``jax_jit`` (jit the
    log-likelihood, switching JAX on; also read from the config); ``emulate`` (use the PyBird emulator, switching JAX on); ``config_overrides`` (entries
    replacing those of the config); ``n_cosmo_params`` (number of sampled cosmological parameters, counted in the Percival correction).
    """

    config_file: str
    jax_jit: bool = False
    emulate: bool = False
    config_overrides: dict | None = None
    n_cosmo_params: int = 0

    def initialize(self):
        """Read the config, switch JAX on if needed, build the PyBird likelihood with its covariance corrections and the log-likelihood function."""
        config_path = _resolve_config_path(self.config_file)
        with config_path.open() as stream:
            self.c = yaml.safe_load(stream)
        if self.config_overrides:
            self.c.update(self.config_overrides)

        # Both maintained config directories live immediately below their data directory.
        self.c["data_path"] = str(config_path.parent.parent)
        self.jax_jit = self.jax_jit or self.c.get("jax_jit", False)
        self.with_jax = self.jax_jit or self.emulate or self.c.get("with_emu", False)
        if self.with_jax:
            import os

            os.environ.setdefault("JAX_PLATFORMS", "cpu")
            from pybird.config import set_jax_enabled

            set_jax_enabled(True)

        from pybird.module import array

        self._array = array
        from pybird.likelihood import Likelihood as PyBirdCoreLikelihood

        if self.emulate:
            self.c["with_emu"] = True
        self.L = PyBirdCoreLikelihood(self.c)

        self.k = np.geomspace(1.e-5, 2., 512)
        self.z = np.array([config["z"] for config in self.L.c_sky])
        self._free_b_name = list(self.input_params)
        self.L.set_covariance_correction(
            self.get_covariance_parameter_counts(), verbose=False
        )

        def get_loglkl(free_b, cosmo_dict):
            return self.L.loglkl(
                free_b,
                self._free_b_name,
                cosmo_module=None,
                cosmo_dict=cosmo_dict,
            )

        if self.jax_jit:
            from pybird.module import jit

            self.get_loglkl = jit(get_loglkl)
        else:
            self.get_loglkl = get_loglkl

    def get_covariance_parameter_counts(self):
        """Number of parameters per sky for the Percival correction: cosmological, shared and per-sky nuisances, and marginalised parameters."""
        local_counts = []
        for index, sky in enumerate(self.c["sky"]):
            suffixes = ("_%s" % sky, "_%s" % (index + 1))
            local_counts.append(
                sum(name.endswith(suffixes) for name in self._free_b_name)
            )
        n_global_nuisance = len(self._free_b_name) - sum(local_counts)
        n_shared = int(self.n_cosmo_params) + n_global_nuisance
        return [n_shared + count + self.L.Ng for count in local_counts]

    def get_requirements(self):
        """Linear P_cb, sigma8(z), f sigma8(z), D_A(z), H(z), H0 and r_drag."""
        return {
            "Pk_interpolator": {"z": self.z, "k_max": 10.0, "nonlinear": False, "vars_pairs": [("delta_nonu", "delta_nonu")]}, # P_cb: galaxies trace cdm+baryons
            "sigma8_z": {"z": self.z},
            "fsigma8": {"z": self.z},
            "angular_diameter_distance": {"z": self.z},
            "Hubble": {"z": np.concatenate(([0.0], self.z))},
            "H0": None,
            "rdrag": None,
        }

    def get_cosmo_for_pybird(self):
        """Cosmology dict of each sky from the provider: kk, pk_lin (P_cb in h/Mpc units), f = f sigma8 / sigma8, plus Pnw, Pw (resummed Bk),
        H, DA (AP, dimensionless) and rd, DH, DM (BAO reconstruction) when needed."""
        interpolator = self.provider.get_Pk_interpolator(
            ("delta_nonu", "delta_nonu"), nonlinear=False, extrap_kmin=1.e-6
        ).P
        h = self.provider.get_param("H0") / 100.0
        power = np.array([interpolator(z, self.k * h) * h**3 for z in self.z])
        sigma8 = self.provider.get_sigma8_z(self.z)
        growth = self.provider.get_fsigma8(self.z) / sigma8

        cosmologies = []
        for index, z in enumerate(self.z):
            cosmology = {"kk": self.k, "pk_lin": power[index], "f": growth[index]}
            config = self.L.c_sky[index]
            if "Bk" in config["output"] and config["with_bk_resum"]:
                from pybird.cosmo import get_smooth_wiggle

                _, _, pnw, pw = get_smooth_wiggle(
                    self.k, power[index], h=h,
                    method=config["bk_resum_smoothing"],
                )
                cosmology.update({"Pnw": pnw, "Pw": pw})
            if config['with_ap'] or config.get('with_bk_ap', False):
                cosmology.update(
                    {
                        "H": self.provider.get_Hubble(z) / self.provider.get_Hubble(0.0),
                        "DA": self.provider.get_angular_diameter_distance(z)
                        * self.provider.get_Hubble(0.0, units="1/Mpc"),
                    }
                )
            if self.L.c["with_bao_rec"]:
                cosmology.update(
                    {
                        "rd": self.provider.get_param("rdrag"),
                        "DH": 1.0 / self.provider.get_Hubble(z, units="1/Mpc"),
                        "DM": (1.0 + z) * self.provider.get_angular_diameter_distance(z),
                    }
                )
            cosmologies.append(cosmology)
        return cosmologies

    def jaxify_cosmo_dict(self, cosmologies):
        """Cosmology dicts with backend arrays."""
        return [
            {key: self._array(value) for key, value in cosmology.items()}
            for cosmology in cosmologies
        ]

    def logp(self, **params_values):
        """Log-likelihood (EFT priors included) at cobaya's parameter values."""
        free_b = self._array([params_values[key] for key in self._free_b_name])
        cosmologies = self.jaxify_cosmo_dict(self.get_cosmo_for_pybird())
        return float(self.get_loglkl(free_b, cosmologies))
