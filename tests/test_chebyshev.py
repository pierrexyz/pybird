"""Chebyshev surrogate: exactness and node values, flat-prior clipping, coarse-surrogate boxes without a JAX-differentiable Boltzmann code, staged minimisation, box sigma with the Gaussian cosmological prior"""
import itertools, numpy as np, pytest
from types import SimpleNamespace

def _stub_inference(f, bounds, nodes, boltzmann='class', flat_prior={}, explicit=True):
    """Inference with a stub likelihood: f(x) plays the concatenated bird pieces, all free parameters on Chebyshev nodes in explicit boxes"""
    from pybird.inference import Inference
    I = Inference.__new__(Inference)
    names = list(bounds)
    I.l = dict(free_cosmo_name=names, cosmo={k: np.mean(v) for k, v in bounds.items()}, maxp_pos={k: np.mean(v) for k, v in bounds.items()}, boltzmann=boltzmann)
    I.flat_prior, I.chebyshev, I.chebyshev_nodes, I.chebyshev_bounds = flat_prior, 'all', nodes, bounds if explicit else {}
    I.L = SimpleNamespace(c={}, nsky=1, d_sky=[{}])
    g = lambda x, return_size_per_sky=False: (f(np.asarray(x)), [len(f(np.asarray(x)))]) if return_size_per_sky else f(np.asarray(x))
    I.set_taylor(g, bird_correlator=True, verbose=False); I._g = g
    return I

@pytest.mark.parametrize('degree, exact', [(3, True), (4, False)])
def test_chebyshev_surrogate_is_exact_below_the_number_of_nodes(degree, exact):
    """4 Lobatto nodes per parameter: polynomials of degree 3 in each parameter are reproduced, degree 4 are not"""
    bounds = {'a': [0.1, 0.14], 'b': [0.6, 0.75]}
    f = lambda x: np.array([(x[0] - 0.11)**degree * (x[1] + 1.)**3 + x[0] * x[1], (x[1] - 0.7)**degree])
    I = _stub_inference(f, bounds, nodes=4)
    rng = np.random.default_rng(0)
    for x in [np.array([rng.uniform(*bounds['a']), rng.uniform(*bounds['b'])]) for _ in range(5)]:
        I.T.compute(x)
        assert np.allclose(I.T.bird_1D, f(x), rtol=1e-10, atol=1e-14) == exact
    assert I.T.box == bounds and I._hard_bounds(taylor=True) == bounds

def test_chebyshev_surrogate_matches_at_the_nodes():
    bounds = {'a': [0.1, 0.14], 'b': [0.6, 0.75]}
    f = lambda x: np.array([np.exp(5 * x[0]) * np.sin(10 * x[1]), np.log(x[0] + x[1])])
    I = _stub_inference(f, bounds, nodes={'a': 3, 'b': 5})
    for x in itertools.product(*I.T.surrogate.nodes):
        I.T.compute(np.array(x)); assert np.allclose(I.T.bird_1D, f(np.array(x)), rtol=1e-12)

def test_chebyshev_box_is_clipped_by_the_flat_prior():
    """An explicit box is intersected with the flat prior (CLASS runs pass both)"""
    I = _stub_inference(lambda x: np.array([x[0] * x[1]]), {'a': [0.1, 0.14], 'b': [0.6, 0.75]}, nodes=3, flat_prior={'a': [0.12, 0.2]})
    assert I.T.box == {'a': [0.12, 0.14], 'b': [0.6, 0.75]}

def test_chebyshev_node_where_the_model_fails_is_named():
    """A model undefined on part of the box (an emulator outside its domain, e.g. w0 + wa > 0 in a (w0, wa) grid) raises an error naming the node"""
    f = lambda x: np.array([np.sqrt(-(x[0] + x[1])), x[0]]) # NaN where a + b > 0
    with pytest.raises(ValueError, match=r"Chebyshev node \{'a': 0\.5, 'b': 1\.5\}"): _stub_inference(f, {'a': [-1.5, 0.5], 'b': [-2.5, 1.5]}, nodes=3)

def test_class_chebyshev_box_from_a_coarse_surrogate_fisher(monkeypatch):
    """No JAX-differentiable Boltzmann code nor explicit box: +-3 sigma from the Fisher of a coarse surrogate (5 nodes) on CHEBYSHEV_BOUNDS, kept within them"""
    import pybird.inference as inf
    seen = []
    def fisher(self, pos, taylor=False): seen.append((dict(self.T.box), [len(n) for n in self.T.surrogate.nodes], taylor)); return np.diag([.01**-2, .01**-2])
    monkeypatch.setattr(inf, 'is_jax', True); monkeypatch.setattr(inf.Inference, 'get_fisher', fisher)
    f = lambda x: np.array([(x[0] - .1)**3 * x[1]**3, np.exp(x[1])])
    I = _stub_inference(f, {'omega_cdm': [.11, .13], 'h': [.75, .77]}, nodes=4, explicit=False) # best fit (.12, .76)
    assert seen == [({k: inf.CHEBYSHEV_BOUNDS[k] for k in ['omega_cdm', 'h']}, [5, 5], True)]
    assert np.allclose(I.T.box['omega_cdm'], [.09, .15]) and np.allclose(I.T.box['h'], [.73, .78]) # h clipped by CHEBYSHEV_BOUNDS
    x = np.array([.1, .74]); I.T.compute(x); assert np.allclose(I.T.bird_1D[0], f(x)[0], rtol=1e-10)

def test_staged_minimisation_boxes_and_edge_guard(monkeypatch):
    """Staged minimisation: fixed box, then min(nsigma sigma, 1/3 of the previous box) around the previous best fit within it; a best fit on an inner box edge repeats the stage recentred; sampler settings restored"""
    import pybird.inference as inf
    monkeypatch.setattr(inf, 'is_jax', True); monkeypatch.setattr(inf.Inference, 'get_fisher', lambda self, pos, taylor=False: np.diag([.01**-2, .01**-2]))
    I = _stub_inference(lambda x: np.array([x[0] * x[1]]), {'omega_cdm': [.11, .13], 'h': [.75, .77]}, nodes=4, explicit=False)
    fits, boxes = iter([[.12, .70], [.125, .715], [.13, .72], [.13, .72]]), [] # the second lies on the upper h edge of its box
    def set_minimizer():
        I.set_taylor(I._g, bird_correlator=True, verbose=False)
        def get_maxp(initial_pos=None):
            boxes.append({k: list(np.round(v, 6)) for k, v in I.T.box.items()}); x = np.array(next(fits)); I.l['maxp_pos'] = dict(zip(['omega_cdm', 'h'], x)); return 0., x, ['omega_cdm', 'h']
        I.get_maxp = get_maxp
    chi2, x, _ = I.get_maxp_staged([['fixed', 3], [1.5, 3], [.5, 3]], set_minimizer, verbose=False)
    # half-widths min(nsigma sigma, width of the previous stage's box / 6): omega_cdm 0.08/6 then 0.0267/6 (shrink binds), h 1.5 sigma then 0.5 sigma (sigma binds)
    w1, w2 = .08 / 6, .08 / 18
    expected = [{k: inf.CHEBYSHEV_BOUNDS[k] for k in ['omega_cdm', 'h']}, {'omega_cdm': [.12 - w1, .12 + w1], 'h': [.685, .715]}, {'omega_cdm': [.125 - w1, .125 + w1], 'h': [.7, .73]}, {'omega_cdm': [.13 - w2, .13 + w2], 'h': [.715, .725]}]
    assert len(boxes) == 4 and all(np.allclose(b[k], e[k], atol=1e-6) for b, e in zip(boxes, expected) for k in e)
    assert np.allclose(x, [.13, .72]) and I.chebyshev_nodes == 4 and I.chebyshev_bounds == {}
    # sampler's surrogate: +-3 sigma from the last stage's Fisher, no new Fisher (CLASS would otherwise build a coarse surrogate)
    monkeypatch.setattr(inf.Inference, 'get_fisher', lambda self, pos, taylor=False: pytest.fail('Fisher recomputed'))
    I.set_taylor(I._g, bird_correlator=True, verbose=False)
    assert np.allclose(I.T.box['omega_cdm'], [.10, .16]) and np.allclose(I.T.box['h'], [.69, .75])

def test_box_sigma_includes_the_gaussian_cosmological_prior(monkeypatch):
    """Chebyshev boxes: Fisher of the data plus the Gaussian cosmological prior (e.g. BBN on omega_b) when the prior is on"""
    import pybird.inference as inf
    monkeypatch.setattr(inf, 'is_jax', True); monkeypatch.setattr(inf.Inference, 'get_fisher', lambda self, pos, taylor=False: np.diag([.01**-2, .01**-2]))
    I = _stub_inference(lambda x: np.array([x[0] * x[1]]), {'omega_b': [.021, .023], 'h': [.66, .68]}, nodes=3)
    I.cosmo_prior_config, I.cosmo_prior_on = {'name': ['n_s', 'omega_b'], 'mean': [.96, .022], 'inv_mat': [[1e4, 0.], [0., .005**-2]]}, True
    assert np.allclose(I._box_sigma(np.array([.022, .67])), [(.01**-2 + .005**-2)**-.5, .01])
    I.cosmo_prior_on = False; assert np.allclose(I._box_sigma(np.array([.022, .67])), [.01, .01])

def test_default_nodes_per_parameter():
    """Nodes default to CHEBYSHEV_NODES (7 in omega_cdm and h, 5 in ln10^{10}A_s, 5 for parameters it does not list); a dict is completed by the defaults"""
    bounds = {'omega_cdm': [.11, .13], 'h': [.66, .68], 'ln10^{10}A_s': [2.9, 3.1], 'm_ncdm': [0., .2]}
    I = _stub_inference(lambda x: np.array([x.sum()]), bounds, nodes=None)
    assert [len(n) for n in I.T.surrogate.nodes] == [7, 7, 5, 5]
    I.chebyshev_nodes = {'h': 3}; assert [n for _, n, _ in I._chebyshev_spec()[0]] == [7, 3, 5, 5]

@pytest.mark.parametrize('taylor, stages, staged', [(True, [['fixed', 3]], True), (True, [], False), (False, [['fixed', 3]], False)])
def test_run_minimises_on_staged_surrogates_only_with_the_chebyshev_surrogate(taylor, stages, staged):
    """Run: staged Chebyshev minimisation when sampling on the surrogate with Chebyshev parameters and stages; otherwise the plain minimiser"""
    from pybird.run import Run
    calls = []
    class Engine:
        need_cosmo_update, L = True, SimpleNamespace(y_all=np.zeros(10), Ng=0)
        def _chebyshev_names(self): return ['h']
        def set_minimizer(self, **kwargs): calls.append('set')
        def get_maxp(self, initial_pos=None): calls.append('plain'); return 5., np.array([.67]), ['h']
        def get_maxp_staged(self, stages, set_minimizer, initial_pos=None, verbose=True): calls.append('staged'); set_minimizer(); return 5., np.array([.67]), ['h']
    run = Run.__new__(Run); run.I = Engine()
    run.c = {**dict.fromkeys(['cosmo_prior', 'ext_probe', 'ext_loglkl', 'jax_jit', 'emulate', 'taylor_order', 'taylor_ad_mode', 'chebyshev', 'chebyshev_nodes', 'chebyshev_nsigma', 'chebyshev_bounds', 'chebyshev_coarse_nodes', 'minimizer_bounds', 'pte'], False), 'taylor': taylor, 'chebyshev_minimizer_stages': stages}
    out = run.run(minimizers='minuit', verbose=False)['minuit']
    assert calls == (['staged', 'set'] if staged else ['set', 'plain']) and out['min chi2'] == 5.
