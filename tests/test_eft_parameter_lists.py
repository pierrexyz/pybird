"""Required dictionaries documented in docs/source/eft_parameters.rst."""
import numpy as np
import pytest

from pybird.correlator import Correlator


@pytest.mark.parametrize('real', [True, False])
@pytest.mark.parametrize('basis,output',
    [('eth', o) for o in ['mPk', 'bPk', 'mBk', 'bBk', 'mPk,mBk', 'bPk,bBk']]
    + [(b, o) for b in ['eftoflss', 'westcoast', 'eastcoast', 'pbj'] for o in ['mPk', 'bPk']])
def test_documented_parameter_lists(basis, output, real):
    c = Correlator({'eft_basis': basis, 'output': output, 'real_space': real,
                    'k123': np.array([[.05], [.06], [.07]])}, load_engines=False)
    expected = set()
    if basis == 'eth':
        if 'Pk' in output:
            expected.update(['Bc1'] if real else ['Bc1', 'Bc2', 'Bc3', 'Bc4'])
            if 'bPk' in output:
                expected.update(['Bb1', 'Bb2', 'Bb3', 'Bb5', 'Bb8', 'Be1', 'Be2'] + ([] if real else ['ce2']))
        if 'Bk' in output:
            expected.update(f'Bc{i}' for i in ([1, 5, 6, 7, 8] if real else range(1, 15)))
            if 'bBk' in output:
                expected.update(f'Bb{i}' for i in range(1, 12))
                expected.update(['Bd1', 'Bd2'])
                expected.update(f'Be{i}' for i in ([1, 2, 5, 6, 7, 8] if real else range(1, 13)))
    else:
        expected.update(['c0'] if basis in ['eastcoast', 'pbj'] else ['cct'])
        if not real:
            expected.update(['c2', 'c4'] if basis in ['eastcoast', 'pbj'] else ['cr1', 'cr2'])
        if output == 'bPk':
            expected.update({'eftoflss': ['b1', 'b2', 'b3', 'b4'],
                             'westcoast': ['b1', 'c2', 'b3', 'c4'],
                             'eastcoast': ['b1', 'bt2', 'bG2', 'bGamma3'],
                             'pbj': ['b1', 'bt2', 'bG2', 'bGamma3']}[basis])
            expected.update(['ce0', 'ce1'])
            if not real or basis in ['eastcoast', 'pbj']:
                expected.add('ce2')
    assert set(c.eft_parameters_list) == expected
    assert len(c.eft_parameters_list) == len(expected)
    assert len(c.gauss_eft_parameters_list) == len(set(c.gauss_eft_parameters_list))
    c.cosmo = {'bias': None}
    c._Correlator__is_bias_conflict(dict.fromkeys(expected, 0.))
    for omitted in expected:
        with pytest.raises(Exception, match=f'{omitted} not found'):
            c._Correlator__is_bias_conflict(dict.fromkeys(expected - {omitted}, 0.))


@pytest.mark.parametrize('tree', [True, False])
@pytest.mark.parametrize('quadrupole', [True, False])
def test_bk_quadrupole_requires_bd3_at_one_loop_only(tree, quadrupole):
    c = Correlator({'output': 'bBk', 'with_bk_tree_level': tree,
                    'bk_multipole': [{'l': 2 if quadrupole else 0, 'mu_i': 1}],
                    'k123': np.array([[.05], [.06], [.07]])}, load_engines=False)
    assert ('Bd3' in c.eft_parameters_list) == (quadrupole and not tree)  # k^2 stochastic, like Bd2: beyond tree level
    assert 'ce2' not in c.eft_parameters_list
