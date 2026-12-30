"""Merged one-loop bispectrum templates: the merge maps against the bias rows of setBias."""
import numpy as np
import pytest

from pybird.bk_bird import BK_VARIABLES, bk_bias_rows, bk_merge_spec, BK_LOOP_TEMPLATES


def _values(seed=0):
    rng = np.random.default_rng(seed)
    return {n: rng.uniform(0.5, 1.5) * rng.choice([-1, 1]) for n in BK_VARIABLES}, rng.uniform(0.5, 1.)


@pytest.mark.parametrize('nnlo', [False, True])
def test_merge_spec_rebuilds_the_bias_rows(nnlo):
    """coefficient x f^p x prod v^E[u] reproduces every row of bk_bias_rows (the pair class lists every row of every template)"""
    s, (v, f) = bk_merge_spec(nnlo), _values()
    rows, m = bk_bias_rows(v, f, nnlo=True), np.prod(np.array([v[n] for n in s['variables']])**s['E'], axis=1)
    for t in s['names']:
        b, seen = np.array(rows[BK_LOOP_TEMPLATES[t]]), np.zeros(len(rows[BK_LOOP_TEMPLATES[t]]), dtype=int)
        for p, r, pos, c in s['groups'][(t, 2)]:
            np.testing.assert_allclose(c * f**p * m[s['legs'][2][pos]], b[r], rtol=1e-14); seen[r] += 1
        np.testing.assert_array_equal(seen, 1) # each row exactly once


def test_merge_spec_counts_and_leg_classes():
    s = bk_merge_spec()
    assert len(s['E']) == 118 and len(np.unique(s['E'], axis=0)) == 118
    assert {c: len(u) for c, u in s['legs'].items()} == {0: 20, 1: 44, 2: 118}
    assert s['E'].min() >= 0 and len(bk_merge_spec(nnlo=True)['E']) == 128


def test_merged_contraction_equals_the_unmerged_one():
    """sum_r b_r T_r over the templates = sum_u m_u B_u, with B_u = sum_(r -> u) c_r f^p_r T_r, for random templates T (Nl, Nrow, Nt), in each leg class"""
    s, (v, f) = bk_merge_spec(nnlo=True), _values(1)
    rows, m = bk_bias_rows(v, f, nnlo=True), np.prod(np.array([v[n] for n in s['variables']])**s['E'], axis=1)
    rng = np.random.default_rng(2)
    for cl in (0, 1, 2):
        names = [t for t in s['names'] if (t, cl) in s['groups']]
        T = {t: rng.normal(size=(2, len(rows[BK_LOOP_TEMPLATES[t]]), 5)) for t in names}
        B = np.zeros((2, len(s['legs'][cl]), 5))
        for t in names:
            for p, r, pos, c in s['groups'][(t, cl)]: B[:, pos] += (c * f**p)[:, None] * T[t][:, r]
        unmerged = sum(np.einsum('r,lrt->lt', np.array(rows[BK_LOOP_TEMPLATES[t]]), T[t]) for t in names)
        np.testing.assert_allclose(np.einsum('u,lut->lt', m[s['legs'][cl]], B), unmerged, rtol=1e-12)


### end to end: merged (default) against unmerged templates, every Bk EFT parameter non-zero

from pybird.correlator import Correlator

K123 = np.array([(a, b, c) for a in np.arange(0.02, 0.15, 0.04) for b in np.arange(a, 0.15, 0.04) for c in np.arange(b, 0.15, 0.04) if c <= a + b + 1e-9]).T
ALLM = [{'l': 0, 'mu_i': 1}, {'l': 2, 'mu_i': 1}, {'l': 2, 'mu_i': 2}, {'l': 2, 'mu_i': 3}]
BASE = dict(output='bBk', z=0.57, k123=K123, bk_binsize=0.04, with_bk_binning=False, with_exact_time=False, with_bk_resum=True)


def _merged_and_unmerged(cosmo, **updates):
    out = []
    for merge in (True, False):
        c = Correlator(dict(BASE, bk_merge_templates=merge, **updates)); c.compute(cosmo)
        assert ('Bloop' in c.co.bk_diagrams) is merge
        rng = np.random.default_rng(0); bias = {n: rng.uniform(-1., 1.) for n in sorted(c.eft_parameters_list)}; bias.update(Bb1=1.95, Bb2=0.41, Bb5=0.37)
        out.append((np.asarray(c.get(bias, concatenated=True)), np.asarray(c.getmarg(bias, list(c.gauss_eft_parameters_list)))))
    return out


def _assert_same(merged, unmerged, tol=1e-12):
    """get relative to its maximum; each getmarg row relative to its own maximum over all outputs (rows that vanish must stay zero)"""
    (g, m), (g0, m0) = merged, unmerged
    assert np.max(np.abs(g - g0)) <= tol * np.max(np.abs(g0))
    assert np.all(np.max(np.abs(m - m0), axis=1) <= tol * np.max(np.abs(m0), axis=1))


@pytest.mark.parametrize('updates', [dict(real_space=True, with_bk_resum=False), dict(with_bk_resum=False), dict(bk_resum_method='iso', renorm_cutoff=0.5, with_bk_nnlo=True)],
                         ids=['real_space', 'no_resum', 'iso_uv_nnlo'])
def test_merged_templates_match_the_unmerged_ones(linear_cosmology, updates):
    _assert_same(*_merged_and_unmerged(linear_cosmology, **updates))


@pytest.mark.slow
@pytest.mark.parametrize('updates', [dict(bk_resum_method='aniso', bk_multipole=ALLM, renorm_cutoff=0.5, with_bk_nnlo=True), dict(bk_resum_method='aniso', with_bk_binning=True),
                                     dict(bk_resum_method='aniso', renorm_cutoff=0., with_bk_irsub=False), dict(bk_resum_method='aniso', bk_multipole=[ALLM[0], ALLM[3]], with_bk_ap=True)],
                         ids=['aniso_all_uv_nnlo', 'aniso_binning', 'uv0_noirsub', 'aniso_ap'])
def test_merged_templates_match_the_unmerged_ones_projections(linear_cosmology, updates):
    if updates.get('with_bk_ap'): updates = dict(updates, H_fid=linear_cosmology['H'] * 1.01, D_fid=linear_cosmology['DA'] / 0.99)
    _assert_same(*_merged_and_unmerged(linear_cosmology, **updates))


def test_per_diagram_output_needs_the_unmerged_templates(linear_cosmology):
    c = Correlator(dict(BASE, with_bk_resum=False)); c.compute(linear_cosmology)
    bias = {n: 0.5 for n in c.eft_parameters_list}
    with pytest.raises(ValueError, match='bk_merge_templates=False'): c.get(bias, what='222')
    with pytest.raises(ValueError, match='bk_merge_templates=False'): c.getmarg(bias, ['Bc1'], diagram='222')
    assert c.co.bk_diagrams[-1] == 'Bloop' and c.bird.Bloop.shape[1] == 118
