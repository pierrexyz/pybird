"""TripoSH bispectrum multipoles: internal multipoles, loop paths, tree outputs, getmarg, and the 2D spline inputs kept for windows."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from pybird.bk_common import bk_Common
from pybird.bk_projection import bk_Projection
from pybird.correlator import Correlator
from pybird.bk_common import AP_MULTIPOLES, restore_legendre_symmetries


K123 = np.array([[0.05, 0.06, 0.08], [0.05, 0.08, 0.10], [0.06, 0.10, 0.12]]) # conftest.BK_TRIANGLES, the default of tree_config


@pytest.mark.parametrize('window', [False, True])
@pytest.mark.parametrize('diagonal', [False, True])
def test_triposh_next_consumer_retains_window_sectors(window, diagonal, monkeypatch):
    k12 = np.array([[.05, .07], [.05, .07] if diagonal else [.06, .09]])
    co = bk_Common(with_bk=True, with_bk_ap=True, with_bk_tripoSH=True,
                   bk_multipole=AP_MULTIPOLES, with_bk_survey_mask=window,
                   k12_eff=k12, bk_kmin=.01, bk_kmax=.13, bk_dk=.03)
    projection = bk_Projection(co=co)
    assert len(projection.tripoSH_input_multipoles) == (4 if window else 1)
    k = co._k123
    values = np.stack([(i+1)*(1+k[0]+k[1]**2+k[2]**3) for i in range(8)]).reshape(4, 2, -1)
    raw = co.get_spline_3d(values)
    fn = restore_legendre_symmetries(raw, AP_MULTIPOLES)
    full = fn(projection.k123_for_tSH_unsorted).reshape(4, 2, projection.k12_shape, projection.mu_shape)
    matrix = projection.mat_leg_to_tSH
    if window:
        expected = np.einsum('lpam,p...am->l...a', matrix, full)
    else:
        # Legacy scalar rotation: a four-column matrix with zero quadrupole weights.
        padded = np.zeros((matrix.shape[0], 4, matrix.shape[-1]))
        padded[:, :1] = matrix
        expected = np.einsum('lpm,p...am->l...a', padded, full)
    seen = []
    original = co.get_spline_3d
    def record(values, **kwargs):
        seen.append(values.shape[0])
        return original(values, **kwargs)
    monkeypatch.setattr(co, 'get_spline_3d', record)
    monkeypatch.setattr(co, 'bk_diagrams', ['Bstoch2'])
    bird = SimpleNamespace(Bstoch2=values)
    projection.tripoSH(bird)
    assert seen == [4 if window else 1]
    np.testing.assert_allclose(bird.Bstoch2, expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize(
    ("multipole", "expected_internal_multipoles"),
    [
        ({"l1": 1, "l2": 1, "L": 2}, 4),
        ({"l1": 2, "l2": 2, "L": 0}, 1),
    ],
)
def test_triposh_internal_multipoles_follow_total_angular_momentum(
    multipole, expected_internal_multipoles, tree_config
):
    correlator = Correlator(
        tree_config(
            with_bk_tripoSH=True,
            k123=None,
            k12=K123[:2],
            bk_tripoSH_multipole=[multipole],
        ),
        load_engines=False,
    )

    assert len(correlator.c["bk_multipole"]) == expected_internal_multipoles


def test_triposh_loop_paths_follow_final_internal_multipoles_and_geometry(tree_config):
    correlator = Correlator(
        tree_config(
            with_bk_tree_level=False,
            with_bk_tripoSH=True,
            k123=None,
            k12=K123[:2],
            bk_tripoSH_multipole=[{"l1": 1, "l2": 1, "L": 2}],
        ),
        load_engines=False,
    )

    assert correlator.c["bk_multipole"] == [
        {"l": 0, "mu_i": 1},
        {"l": 2, "mu_i": 1},
        {"l": 2, "mu_i": 2},
        {"l": 2, "mu_i": 3},
    ]
    assert [os.path.basename(path) for path in correlator.c["bk_loop_matrix_path"]] == [
        "Mbisp_l0mu0_k2axis_13_6_12.h5",
        "Mbisp_l2mu1_k2axis_13_6_12.h5",
        "Mbisp_l2mu2_k2axis_13_6_12.h5",
        "Mbisp_l2mu3_k2axis_13_6_12.h5",
    ]

    with pytest.raises(ValueError, match="all internal Legendre components"):
        Correlator(
            tree_config(
                with_bk_tree_level=False,
                with_bk_tripoSH=True,
                k123=None,
                k12=K123[:2],
                bk_tripoSH_multipole=[{"l1": 1, "l2": 1, "L": 2}],
                bk_loop_matrix_path=["monopole-only.h5"],
            ),
            load_engines=False,
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("multipole", "with_exact_tree"),
    [
        ({"l1": 1, "l2": 1, "L": 2}, False),
        ({"l1": 1, "l2": 1, "L": 2}, True),
        ({"l1": 2, "l2": 2, "L": 0}, False),
    ],
)
def test_triposh_tree_multipoles_compute_without_dimension_mismatch(
    multipole, with_exact_tree, linear_cosmology, make_bias, tree_config
):
    k12 = np.array([[0.04, 0.06], [0.05, 0.07]])
    correlator = Correlator(
        tree_config(
            with_bk_tripoSH=True,
            k123=None,
            k12=k12,
            bk_tripoSH_multipole=[multipole],
            bk_kmin=0.02,
            bk_kmax=0.10,
            bk_binsize=0.02,
            with_exact_tree_tripoSH=with_exact_tree,
        )
    )

    correlator.compute(linear_cosmology)
    prediction = np.asarray(correlator.get(make_bias(correlator)))

    assert prediction.shape == (1, k12.shape[1])
    assert np.all(np.isfinite(prediction))


def test_triposh_getmarg_covers_every_output_multipole(linear_cosmology, make_bias):
    # tripoSH [000, 110, 220] needs a single internal Legendre component (Nl_bk = 1) for three outputs.
    k = np.array([.03, .06, .09])
    modes = [{'l1': l1, 'l2': l2, 'L': 0} for l1, l2 in ((0, 0), (1, 1), (2, 2))]
    c = Correlator({'output': 'bBk', 'with_bk_tree_level': True, 'with_bk_tripoSH': True, 'with_bk_resum': False,
                    'bk_dk_intern': .03, 'bk_tripoSH_multipole': modes, 'k12': np.array([k, k])})
    c.compute(linear_cosmology)
    bias = make_bias(c, Bd1=.2, Be1=.3, Be5=.2)
    base = np.asarray(c.get(bias))
    assert c.co.Nl_bk == 1 and base.shape == (3, 3)
    for name in ['Bd1', 'Be1', 'Be5']:
        row = np.asarray(c.getmarg(bias, [name]))[0].reshape(base.shape)
        np.testing.assert_allclose(.1 * row, np.asarray(c.get({**bias, name: bias[name] + .1})) - base, rtol=1e-7, atol=1e-6)
