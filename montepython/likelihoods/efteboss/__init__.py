import os, yaml
from montepython.likelihood_class import Likelihood

class efteboss(Likelihood):
    """PyBird likelihood for MontePython 3: CLASS from MontePython, EFT parameters named <name>_<sky> (sky names of the likelihood config)."""

    def __init__(self, path, data, command_line):
        Likelihood.__init__(self, path, data, command_line)
        self.c = yaml.full_load(open(os.path.join(self.data_directory, self.config_file), 'r'))
        if self.c.get('with_emu'):
            os.environ.setdefault("JAX_PLATFORMS", "cpu")
            from pybird.config import set_jax_enabled
            set_jax_enabled(True)
        from pybird.likelihood import Likelihood as Likelihood_bird
        self.L = Likelihood_bird(self.c)
        known = {f"{b}_{s}" for b in self.L.b_name for s in self.L.c["sky"]} | {f"{b}_{i + 1}" for b in self.L.b_name for i in range(self.L.nsky)}
        unknown = [n for n in self.use_nuisance if n not in known]
        if unknown: raise ValueError(f"{self.__class__.__name__}: nuisance parameters {unknown} match no EFT parameter of the skies {list(self.L.c['sky'])} (expected <name>_<sky>)")
        self.need_cosmo_arguments(data, self.L.class_settings)
        self.first_evaluation = True

    def loglkl(self, cosmo, data):
        if self.first_evaluation: # with no varying cosmological parameter, the model is computed once
            data.update_cosmo_arguments()
            data.need_cosmo_update = True
            self.first_evaluation = False
        free_b = [data.mcmc_parameters[n]['current'] * data.mcmc_parameters[n]['scale'] for n in self.use_nuisance]
        return self.L.loglkl(free_b, self.use_nuisance, cosmo_engine=cosmo, cosmo_module='class', need_cosmo_update=data.need_cosmo_update)
