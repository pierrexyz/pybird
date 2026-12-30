"""MontePython wrappers (montepython/likelihoods/eftboss, efteboss) with a stand-in for MontePython 3's Likelihood base class."""
import importlib.util, sys, types
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


class _Likelihood:
    """MontePython 3's base class, reduced to what the wrappers use: the .data file sets attributes, need_cosmo_arguments collects the CLASS settings."""
    def __init__(self, path, data, command_line):
        name = Path(path).parent.name
        exec(open(path).read().replace(name + '.', 'self_.'), {'data': data, 'self_': self})
    def need_cosmo_arguments(self, data, d): data.cosmo_arguments.update(d)


def _wrapper(name, monkeypatch):
    monkeypatch.setitem(sys.modules, 'montepython', types.ModuleType('montepython'))
    monkeypatch.setitem(sys.modules, 'montepython.likelihood_class', types.SimpleNamespace(Likelihood=_Likelihood))
    monkeypatch.chdir(ROOT) # the likelihood configs give data_path relative to the MontePython folder, here the repository
    spec = importlib.util.spec_from_file_location(f'mp_{name}', ROOT / 'montepython' / 'likelihoods' / name / '__init__.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    data = types.SimpleNamespace(path={'data': str(ROOT / 'data')}, cosmo_arguments={}, need_cosmo_update=True, update_cosmo_arguments=lambda: None)
    return getattr(module, name), ROOT / 'montepython' / 'likelihoods' / name / f'{name}.data', data


@pytest.mark.parametrize('name', ['eftboss', 'efteboss'])
def test_wrapper_nuisance_names_match_the_skies(name, monkeypatch):
    """Every sampled name is <EFT parameter>_<sky> of the likelihood config (a name matching no sky would be silently ignored by the likelihood)."""
    cls, path, data = _wrapper(name, monkeypatch)
    L = cls(str(path), data, None)
    assert L.use_nuisance and all(any(n == f'{b}_{s}' for b in L.L.b_name for s in L.L.c['sky']) for n in L.use_nuisance)
    assert {'output', 'z_max_pk', 'P_k_max_h/Mpc'} <= set(data.cosmo_arguments)


@pytest.fixture
def efteboss_with_old_names(tmp_path, monkeypatch):
    cls, path, data = _wrapper('efteboss', monkeypatch)
    text = path.read_text().replace("'b1_ngc'", "'b1_eN'"); (tmp_path / 'efteboss').mkdir(); bad = tmp_path / 'efteboss' / 'efteboss.data'; bad.write_text(text)
    return cls, bad, data


def test_wrapper_raises_on_a_name_matching_no_sky(efteboss_with_old_names):
    cls, path, data = efteboss_with_old_names
    with pytest.raises(ValueError, match='b1_eN'): cls(str(path), data, None)


@pytest.mark.slow
def test_wrapper_loglkl_depends_on_the_sampled_nuisances(monkeypatch):
    """With CLASS: the log-likelihood changes with the sampled b1 (it did not when the names matched no sky)."""
    classy = pytest.importorskip('classy')
    cls, path, data = _wrapper('efteboss', monkeypatch); L = cls(str(path), data, None)
    cosmo = classy.Class(); cosmo.set({'omega_b': 0.02268, 'omega_cdm': 0.120, 'h': 0.675, 'ln10^{10}A_s': 3.044, 'n_s': 0.965, **data.cosmo_arguments}); cosmo.compute()
    lkl = []
    for b1 in (2.0, 2.4):
        data.mcmc_parameters = {n: {'current': b1 if n.startswith('b1') else 0.5, 'scale': 1.} for n in L.use_nuisance}
        lkl.append(L.loglkl(cosmo, data)); data.need_cosmo_update = False
    assert np.all(np.isfinite(lkl)) and abs(lkl[1] - lkl[0]) > 1.
