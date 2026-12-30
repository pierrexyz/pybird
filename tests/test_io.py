"""Data and configuration IO (io_pb.py, _io_*.py): HDF5 round trips, writers, configuration resolution, loop-matrix paths, covariance blocks and masks,
tripoSH cuts, wedges and legacy formats."""
import h5py
import numpy as np
import pytest
from copy import deepcopy

from pybird.io_pb import ReadWrite, get_dict_from_hdf5, load_hdf5, save_hdf5
from pybird._io_format import invert_covariance, percival_factor
from pybird._io_hdf5 import load_data_file
from pybird._io_schema import resolve_config


def test_resolve_config_does_not_disable_stochastic_templates():
    resolved = resolve_config({"output": "bPk"})

    assert "with_stoch" not in resolved


@pytest.mark.parametrize("global_paths", [None, ["global.h5"]])
def test_config_loop_matrix_paths_use_global_default_and_sky_override(global_paths):
    config = {
        "output": "bBk",
        "sky": {"first": {}, "second": {"bk_loop_matrix_path": ["second.h5"]}},
    }
    if global_paths is not None:
        config["bk_loop_matrix_path"] = global_paths
    original = deepcopy(config)
    configs = ReadWrite().config(config, [{"z": .57}, {"z": .61}])

    assert configs[0].get("bk_loop_matrix_path") == global_paths
    assert configs[1]["bk_loop_matrix_path"] == ["second.h5"]
    assert config == original


@pytest.mark.parametrize("output,tree_level", [("bPk", False), ("bBk", True)])
def test_config_ignores_loop_matrix_paths_when_unused(output, tree_level):
    config = {
        "output": output,
        "with_bk_tree_level": tree_level,
        "bk_loop_matrix_path": ["global.h5"],
        "sky": {"sky": {"bk_loop_matrix_path": ["sky.h5"]}},
    }
    configs = ReadWrite().config(config, [{"z": .57}])
    assert "bk_loop_matrix_path" not in configs[0]


def test_global_loop_matrix_paths_reach_binned_correlator():
    from pybird.correlator import Correlator

    paths = ["custom_monopole.h5", "custom_mu3.h5", "custom_mu1.h5", "custom_mu2.h5"]
    config = {
        "output": "bBk", "with_bk_binning": True,
        "bk_multipole": [{"l": 0, "mu_i": 1}, {"l": 2, "mu_i": 3}],
        "bk_loop_matrix_path": paths, "sky": {"sky": {}},
    }
    formatted = {"z": .57, "k123": np.array([[.04, .06], [.05, .07], [.06, .08]])}
    model_config = ReadWrite().config(config, [formatted])[0]
    correlator = Correlator(model_config, load_engines=False)
    assert correlator.c["bk_loop_matrix_path"] == paths
    assert correlator.co.bk_multipole == [
        {"l": 0, "mu_i": 1}, {"l": 2, "mu_i": 3},
        {"l": 2, "mu_i": 1}, {"l": 2, "mu_i": 2},
    ]


def test_nested_hdf5_round_trip(tmp_path):
    path = tmp_path / "nested.h5"
    expected = {
        "array": np.arange(5.0),
        "nested": {"integer": 4, "scalar": 1.5},
    }

    save_hdf5(path, expected)
    actual = load_hdf5(path)

    np.testing.assert_array_equal(actual["array"], expected["array"])
    assert actual["nested"]["integer"] == 4
    assert actual["nested"]["scalar"] == 1.5


def test_hdf5_round_trip_preserves_supported_python_types(tmp_path):
    path = tmp_path / "types.h5"
    expected = {
        "none": None,
        "string": "hello",
        "strings": ["hello", "world"],
        "tuple": (1, 2),
        "nested_sequence": [{"name": "l0", "l": 0, "mu_i": 1}],
        "boolean": True,
        "nan_array": np.array([1.0, np.nan]),
    }

    save_hdf5(path, expected)
    actual = load_hdf5(path)

    assert actual["none"] is None
    assert actual["string"] == "hello"
    assert actual["strings"] == ["hello", "world"]
    assert actual["tuple"] == (1, 2)
    assert actual["nested_sequence"] == expected["nested_sequence"]
    assert actual["boolean"]
    np.testing.assert_equal(actual["nan_array"], expected["nan_array"])


def test_hdf5_reader_supports_unmarked_scalar_strings(tmp_path):
    path = tmp_path / "legacy-string.h5"
    with h5py.File(path, "w") as hfile:
        hfile.create_dataset("label", data="legacy", dtype=h5py.string_dtype("utf-8"))

    with h5py.File(path, "r") as hfile:
        actual = get_dict_from_hdf5(hfile)

    assert actual["label"] == "legacy"


def test_corrupt_hdf5_is_not_loaded_as_pickle(tmp_path):
    path = tmp_path / "corrupt.h5"
    path.write_text("not an HDF5 file")
    config = {"data_path": str(tmp_path), "data_file": path.name}

    with pytest.raises(OSError):
        ReadWrite().read(config, verbose=False)


def test_readwrite_writes_pk_and_bk_metadata():
    writer = ReadWrite()
    sky = {}
    writer.write_common(sky, 0.4, 0.6, 0.5, 0.31, 1.0, 1.0)
    writer.write_pk(
        sky,
        mult_pk=2,
        kk=np.array([0.05, 0.10]),
        pk=np.array([[10.0, 9.0], [1.0, 0.5]]),
        cov_pk=np.eye(4),
        nsims=1000,
    )
    writer.write_bk(
        sky,
        bk_arr=np.array([[3.0, 4.0]]),
        k123=np.array([[0.05, 0.06], [0.06, 0.07], [0.08, 0.09]]),
        cov_bk=np.eye(2),
        nsims=1000,
    )

    assert sky["bPk"]["multipole"] == 2
    assert sky["bBk"]["bk_multipole"] == [
        {"name": "l0", "l": 0, "mu_i": 1}
    ]
    assert "multipoles" not in sky["bBk"]
    assert isinstance(sky["cov"]["nsims"], int)


def test_write_bk_accepts_one_dimensional_monopole():
    sky = {}
    values = np.array([3.0, 4.0])

    ReadWrite().write_bk(
        sky,
        bk_arr=values,
        k123=np.array([[0.05, 0.06], [0.06, 0.07], [0.08, 0.09]]),
        cov_bk=np.eye(2),
    )

    np.testing.assert_array_equal(sky["bBk"]["l0"], values)


def test_bk_triposh_mask_uses_pair_sum_and_ratio_cuts():
    writer = ReadWrite()
    k12 = np.array(
        [[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5]]
    )
    config = {
        "output": "bBk",
        "multipole": 1,
        "sky": {
            "sky": {
                "min_bk": [0.0],
                "max_bk": [10.0],
                "S_max": [0.5],
                "R_max": [1.4],
            }
        },
    }
    data = {
        "sky": {
            "bBk": {"k12": k12, "000": np.arange(4.0)},
            "cov": {"cov_bk": np.eye(4)},
            "z": {"eff": 0.5},
        }
    }

    with pytest.warns(UserWarning, match="bk_tripoSH_multipole"):
        formatted = writer.format(config, data, verbose=False)

    np.testing.assert_array_equal(formatted[0]["bk_mask"], [2, 3])


def test_bk_triposh_diagonal_cuts_are_per_multipole():
    writer = ReadWrite()
    k = np.array([0.05, 0.1, 0.2, 0.3])
    config = {
        "output": "bBk",
        "multipole": 1,
        "bk_tripoSH_multipole": ["000"],
        "sky": {"sky": {"min_bk": [0.0, 0.0], "max_bk": [0.25, 0.06]}},
    }
    data = {
        "sky": {
            "bBk": {"k12": np.array([k, k]), "000": np.arange(4.0)},
            "cov": {"cov_bk": np.eye(4)},
            "z": {"eff": 0.5},
        }
    }

    formatted = writer.format(config, data, verbose=False)

    np.testing.assert_array_equal(formatted[0]["bk_mask"], [0, 1, 2])


def test_check_returns_resolved_config_without_mutating_input():
    config = {
        "output": "bPk",
        "multipole": 1,
        "with_survey_mask": True,
        "with_binning": True,
        "sky": {"sky": {"min_pk": [0.0], "max_pk": [1.0]}},
    }
    original = {
        "output": "bPk",
        "multipole": 1,
        "with_survey_mask": True,
        "with_binning": True,
        "sky": {"sky": {"min_pk": [0.0], "max_pk": [1.0]}},
    }
    data = {
        "sky": {
            "bPk": {
                "x": np.array([0.1]),
                "l0": np.array([1.0]),
                "survey_mask": {"arr_p": np.array([0.1]), "mat_kp": np.eye(1)},
            },
            "cov": {"cov_pk": np.eye(1)},
            "z": {"eff": 0.5},
        }
    }

    resolved = ReadWrite().check(config, data, verbose=False)

    assert config == original
    assert resolved["with_binning"] is False
    assert resolved["with_resum"] is True


def test_triposh_radial_binsize_reaches_correlator(tmp_path):
    from pybird.correlator import Correlator

    k12 = np.array([[0.025, 0.035], [0.035, 0.035]])
    save_hdf5(tmp_path / "triposh.h5", {
        "sky": {
            "bBk": {"k12": k12, "000": np.ones(2)},
            "cov": {"cov_bk": np.eye(2), "nsims": -1},
            "z": {"eff": 0.95},
        },
    })
    config = {
        "data_path": str(tmp_path), "data_file": "triposh.h5",
        "output": "bBk", "with_bk_tripoSH": True,
        "bk_tripoSH_multipole": [{"l1": 0, "l2": 0, "L": 0}],
        "with_bk_tree_level": True, "with_bk_binning": True,
        "bk_binsize": 0.005,
        "sky": {"sky": {"min_bk": 0.02, "max_bk": 0.04}},
    }

    _, configs, _ = ReadWrite().read(config, verbose=False)
    correlator = Correlator(configs[0], load_engines=False)

    # The selected grid has 0.01 spacing; the actual radial bins are narrower.
    assert correlator.c["bk_binsize"] == 0.005


def test_singular_covariance_requires_explicit_regularization():
    covariance = np.ones((2, 2))

    with pytest.raises(ValueError, match="covariance is singular"):
        invert_covariance(covariance, "sky")

    with pytest.warns(UserWarning, match="regularizing singular covariance"):
        precision = invert_covariance(covariance, "sky", regularization=1e-8)
    assert np.isfinite(precision).all()


def test_percival_factor_depends_on_actual_parameter_count():
    factor_5 = percival_factor(nsims=2048, nbin=100, n_parameters=5)
    factor_20 = percival_factor(nsims=2048, nbin=100, n_parameters=20)

    assert factor_5 != factor_20


def test_canonical_writers_round_trip_without_duplicate_bk_arrays(tmp_path):
    writer = ReadWrite()
    sky = {}
    writer.write_common(sky, 0.4, 0.6, 0.5, 0.31, 1.0, 1.0)
    writer.write_pk(sky, 1, np.array([0.1]), np.array([[2.0]]), np.eye(1), nsims=0)
    writer.write_bk(
        sky,
        np.array([[3.0], [4.0]]),
        k123=np.array([[0.1], [0.1], [0.1]]),
        cov_bk=np.eye(2),
        bk_multipole=[{"l": 0, "mu_i": 1}, {"l": 2, "mu_i": 3}],
    )
    writer.write_bao_rec(
        sky, 147.0, None, None, None, None, np.eye(1),
        alpha_iso=1.01,
        bao_rec_fid={"iso": True, "rd": 147.0, "DH_over_rd_fid": 20.0, "DM_over_rd_fid": 15.0},
    )
    path = tmp_path / "canonical.h5"

    save_hdf5(path, {"sky": sky})
    actual = load_hdf5(path)["sky"]

    np.testing.assert_array_equal(actual["bBk"]["l0"], [3.0])
    np.testing.assert_array_equal(actual["bBk"]["l2mu_3"], [4.0])
    assert "multipoles" not in actual["bBk"]
    assert actual["bBk"]["bk_multipole"][1]["mu_i"] == 3
    assert actual["bao_rec"]["alpha"]["iso"] == pytest.approx(1.01)


def test_triposh_writer_round_trip_is_formattable(tmp_path):
    writer = ReadWrite()
    sky = {"z": {"eff": 0.5}, "cov": {}}
    writer.write_bk(
        sky,
        np.array([[3.0, 4.0], [1.0, 2.0]]),
        k12=np.array([[0.1, 0.2], [0.1, 0.2]]),
        cov_bk=np.eye(4),
        bk_multipole=[{"code": "000"}, {"code": "202"}],
    )
    path = tmp_path / "triposh.h5"
    save_hdf5(path, {"sky": sky})
    data = load_hdf5(path)
    config = {
        "output": "bBk",
        "multipole": 1,
        "bk_tripoSH_multipole": ["000", "202"],
        "sky": {"sky": {"min_bk": [0.0, 0.0], "max_bk": [1.0, 1.0]}},
    }

    formatted = writer.format(config, data, verbose=False)[0]

    np.testing.assert_array_equal(formatted["bk_data"], [[3.0, 4.0], [1.0, 2.0]])


def test_legacy_grouped_bk_multipoles_remain_formattable():
    config = {
        "output": "bBk",
        "multipole": 1,
        "bk_multipole": [{"l": 0, "mu_i": 1}],
        "sky": {"sky": {"min_bk": 0.0, "max_bk": 1.0}},
    }
    data = {
        "sky": {
            "z": {"eff": 0.5},
            "bBk": {
                "k123": np.array([[0.1, 0.2], [0.1, 0.2], [0.1, 0.2]]),
                "multipoles": {"l0": np.array([3.0, 4.0])},
                "multipole_meta": [{"name": "l0", "l": 0, "mu_i": 1}],
            },
            "cov": {"cov_bk": np.eye(2)},
        }
    }

    formatted = ReadWrite().format(config, data, verbose=False)[0]

    np.testing.assert_array_equal(formatted["bk_data"], [[3.0, 4.0]])


@pytest.mark.parametrize(
    ("wedge_type", "nmult_in"),
    [("PA-w1-w2", 3), ("Q0-w1-w2", 3), ("PA-P2", 2)],
)
def test_square_wedge_unrotation_inverts_rotation(wedge_type, nmult_in):
    writer = ReadWrite()
    rotation = writer.get_wedge_rotation_matrix(wedge_type, nmult_in=nmult_in)
    unrotation = writer.get_wedge_unrotation_matrix(wedge_type, nmult_in=nmult_in)

    np.testing.assert_allclose(unrotation @ rotation, np.eye(nmult_in), atol=1e-12)


def test_rectangular_wedge_unrotation_recovers_stored_multipoles():
    writer = ReadWrite()
    rotation = writer.get_wedge_rotation_matrix("PA-P0-P2", nmult_in=2)
    unrotation = writer.get_wedge_unrotation_matrix("PA-P0-P2", nmult_in=2)

    np.testing.assert_allclose(unrotation @ rotation, np.eye(2), atol=1e-12)


def test_lossy_wedge_unrotation_is_rejected():
    with pytest.raises(ValueError, match="Cannot uniquely unrotate"):
        ReadWrite().get_wedge_unrotation_matrix("PA-P2", nmult_in=3)


def test_read_does_not_mutate_caller_config(likelihood_dataset):
    config, _, _, _ = likelihood_dataset
    original = deepcopy(config)

    ReadWrite().read(config, verbose=False)

    assert config == original


def test_legacy_numpy_loading_is_explicit_and_deprecated(tmp_path):
    path = tmp_path / "legacy.npy"
    np.save(path, {"value": np.array([1.0, 2.0])})

    with pytest.warns(DeprecationWarning, match="Legacy NumPy data files"), pytest.raises(ValueError, match="pickled objects"):
        load_data_file(path) # unpickling runs arbitrary code: explicit opt-in only
    with pytest.warns(DeprecationWarning, match="Legacy NumPy data files"):
        actual = load_data_file(path, allow_pickle=True)

    np.testing.assert_array_equal(actual["value"], [1.0, 2.0])


def test_canonical_cf_writer_is_readable(tmp_path):
    writer = ReadWrite()
    sky = {}
    writer.write_common(sky, 0.4, 0.6, 0.5, 0.31, 1.0, 1.0)
    writer.write_cf(
        sky, 1, np.array([20.0, 30.0]), np.array([[0.1, 0.2]]), np.eye(2),
        nsims_cov_cf=0,
    )
    path = tmp_path / "cf.h5"
    save_hdf5(path, {"sky": sky})
    config = {
        "data_path": str(tmp_path),
        "data_file": path.name,
        "output": "bCf",
        "multipole": 1,
        "sky": {"sky": {"min": [20.0], "max": [30.0]}},
    }

    _, _, formatted = writer.read(config, verbose=False)

    np.testing.assert_allclose(formatted[0]["y"], [0.1, 0.2])
    np.testing.assert_allclose(formatted[0]["p"], np.eye(2))


def test_extracted_plotters_preserve_readwrite_api():
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    writer = ReadWrite()
    pk_figure = writer._plot_pk_fit(
        {"with_wedge": False},
        {
            "x_arr": [np.array([0.1, 0.2])],
            "y_arr": [np.array([2.0, 1.0])],
            "y_err": [np.array([0.1, 0.1])],
        },
        {"y_arr": [np.array([2.0, 1.0])]},
        "sky",
    )
    bk_figure = writer._plot_bk_fit(
        {"bk_multipole": [{"l": 0, "mu_i": 1}]},
        {
            "k123": np.array([[0.1, 0.1], [0.1, 0.2], [0.1, 0.2]]),
            "bk_data": np.array([[3.0, 4.0]]),
            "bk_mask": np.array([0, 1]),
            "bk_mask_arr": [np.array([0, 1])],
            "bkerr": np.array([0.1, 0.1]),
            "bk_multipole": [{"l": 0, "mu_i": 1}],
        },
        {"bk_arr_unmasked": np.array([[3.0, 4.0]])},
        "sky",
    )

    assert len(pk_figure.axes) == 2
    assert len(bk_figure.axes) == 3
    plt.close(pk_figure)
    plt.close(bk_figure)


def test_extracted_output_orchestrator_preserves_readwrite_api():
    config = {
        "output": "bPk",
        "sky": {"sky": {}},
        "write": {"fake": False, "save": False, "plot": False, "show": False},
    }

    assert ReadWrite().write(config, [{}], out=[{}]) is None


def test_missing_pk_bk_cross_covariance_warns_and_zero_fills():
    config = {
        "output": "bPk,bBk",
        "multipole": 1,
        "bk_multipole": [{"l": 0, "mu_i": 1}],
        "sky": {
            "sky": {
                "min_pk": [0.0], "max_pk": [1.0],
                "min_bk": 0.0, "max_bk": 1.0,
            }
        },
    }
    data = {
        "sky": {
            "z": {"eff": 0.5},
            "bPk": {"x": np.array([0.1]), "l0": np.array([2.0])},
            "bBk": {
                "k123": np.array([[0.1], [0.1], [0.1]]),
                "l0": np.array([3.0]),
            },
            "cov": {"cov_pk": np.eye(1), "cov_bk": np.eye(1)},
        }
    }

    with pytest.warns(UserWarning, match="cov_pkbk missing"):
        formatted = ReadWrite().format(config, data, verbose=False)[0]

    np.testing.assert_allclose(formatted["p"], np.eye(2))


@pytest.mark.parametrize("representation", ["legendre", "triposh"])
@pytest.mark.parametrize(
    ("requested", "expected_cross"),
    [([1], [0.03, 0.04]), ([1, 0], [0.03, 0.04, 0.01, 0.02])],
)
def test_bk_alpha_cross_covariance_follows_requested_multipoles(
    representation, requested, expected_cross
):
    k = np.array([0.1, 0.2])
    if representation == "legendre":
        bk_data = {
            "k123": np.array([k, k, k]),
            "l0": np.array([1.0, 2.0]),
            "l2mu_3": np.array([3.0, 4.0]),
        }
        multipoles = [
            {"l": 0, "mu_i": 1},
            {"l": 2, "mu_i": 3},
        ]
        config_multipoles = {"bk_multipole": [multipoles[i] for i in requested]}
    else:
        bk_data = {
            "k12": np.array([k, k]),
            "000": np.array([1.0, 2.0]),
            "202": np.array([3.0, 4.0]),
        }
        multipoles = ["000", "202"]
        config_multipoles = {
            "bk_tripoSH_multipole": [multipoles[i] for i in requested]
        }

    config = {
        "output": "bBk",
        "multipole": 1,
        "with_bao_rec": True,
        **config_multipoles,
        "sky": {"sky": {"min_bk": [0.0], "max_bk": [1.0]}},
    }
    data = {
        "sky": {
            "z": {"eff": 0.5},
            "bBk": bk_data,
            "bao_rec": {
                "fid": {"iso": True},
                "alpha": {"iso": 1.0},
                "cov": {
                    "alpha": np.eye(1),
                    "cross-bBk": np.array([[0.01], [0.02], [0.03], [0.04]]),
                },
            },
            "cov": {"cov_bk": np.eye(4)},
        }
    }

    formatted = ReadWrite().format(config, data, verbose=False)[0]
    covariance = np.linalg.inv(formatted["p"])

    np.testing.assert_allclose(covariance[:-1, -1], expected_cross)


def test_bk_covariance_blocks_follow_stored_metadata_order():
    writer = ReadWrite()
    sky = {"z": {"eff": 0.5}, "cov": {}}
    k = np.array([0.1, 0.2])
    writer.write_bk(sky, np.array([[3.0, 4.0], [1.0, 2.0]]), k12=np.array([k, k]),
                    cov_bk=np.diag([200.0, 200.0, 1.0, 1.0]), bk_multipole=[{"code": "202"}, {"code": "000"}])
    config = {"output": "bBk", "multipole": 1, "bk_tripoSH_multipole": ["000"],
              "sky": {"sky": {"min_bk": [0.0], "max_bk": [1.0]}}}

    formatted = writer.format(config, {"sky": sky}, verbose=False)[0]

    np.testing.assert_array_equal(formatted["bk_data"], [[1.0, 2.0]])
    np.testing.assert_array_equal(np.diag(formatted["c"]), [1.0, 1.0])


def test_redundant_legendre_quadrupoles_are_masked():
    writer = ReadWrite()
    sky = {"z": {"eff": 0.5}, "cov": {}}
    k123 = np.array([[.1, .1, .1, .1], [.2, .1, .2, .1], [.3, .2, .2, .1]])  # generic, k1 = k2 < k3, k1 < k2 = k3, equilateral
    mult = [{"l": 0, "mu_i": 1}, {"l": 2, "mu_i": 3}, {"l": 2, "mu_i": 1}, {"l": 2, "mu_i": 2}]
    writer.write_bk(sky, np.arange(16.).reshape(4, 4) + 1., k123=k123, cov_bk=np.eye(16), bk_multipole=mult)
    config = {"output": "bBk", "multipole": 1, "bk_multipole": mult, "sky": {"sky": {"min_bk": [0.] * 4, "max_bk": [1.] * 4}}}

    formatted = writer.format(config, {"sky": sky}, verbose=False)[0]

    assert [list(m) for m in formatted["bk_mask_arr"]] == [[0, 1, 2, 3], [0, 1, 2, 3], [0, 2], [0, 1]]  # B0, Q3: all; Q1: not at k1 = k2; Q2: not at k2 = k3


@pytest.mark.parametrize("names, q1_isosceles, expected", [
    (["B0", "Q1", "Q2"], False, [[0, 1, 2, 3], [0, 2], [0, 1, 2, 3]]),  # Q1 = Q2 at k1 = k2 only; Q2 kept at k2 = k3 (no Q3)
    (["B0", "Q3", "Q1"], False, [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2]]),  # Q1 = Q3 at the equilateral triangle only
    (["B0", "Q3", "Q1"], True, [[0, 1, 2, 3], [0, 1, 2, 3], [0, 2]]),  # covariance workaround: Q1 also removed at k1 = k2 < k3
    (["B0", "Q1"], False, [[0, 1, 2, 3], [0, 1, 2, 3]]),  # a single quadrupole: no duplicate
])
def test_redundant_quadrupole_mask_follows_the_requested_multipoles(names, q1_isosceles, expected):
    writer = ReadWrite()
    sky = {"z": {"eff": 0.5}, "cov": {}}
    k123 = np.array([[.1, .1, .1, .1], [.2, .1, .2, .1], [.3, .2, .2, .1]])  # generic, k1 = k2 < k3, k1 < k2 = k3, equilateral
    mult = {"B0": {"l": 0, "mu_i": 1}, "Q3": {"l": 2, "mu_i": 3}, "Q1": {"l": 2, "mu_i": 1}, "Q2": {"l": 2, "mu_i": 2}}
    writer.write_bk(sky, np.arange(16.).reshape(4, 4) + 1., k123=k123, cov_bk=np.eye(16), bk_multipole=list(mult.values()))
    config = {"output": "bBk", "multipole": 1, "bk_multipole": [mult[n] for n in names], "bk_mask_q1_isosceles": q1_isosceles,
              "sky": {"sky": {"min_bk": [0.] * len(names), "max_bk": [1.] * len(names)}}}

    formatted = writer.format(config, {"sky": sky}, verbose=False)[0]

    assert [list(m) for m in formatted["bk_mask_arr"]] == expected


def _bk_sky_file(path, stored):
    """one sky, Pk l0, l2 and Bk stored in the given order, distinct values and covariance blocks"""
    from pybird.io_pb import ReadWrite, save_hdf5
    W, x = ReadWrite(), np.linspace(0.02, 0.2, 6); N, M0 = 6, 5
    k123 = np.array([[.02, .04, .04, .06, .08], [.04, .06, .08, .08, .1], [.06, .08, .1, .12, .14]])
    pk, bk = np.vstack([1e4 / (1 + 10 * x), -2e3 * x]), np.vstack([np.full(M0, 7. + i) for i in range(len(stored))])
    ntot = 2 * N + len(stored) * M0; C = np.diag(np.arange(1, ntot + 1.))
    sky = {}; W.write_common(sky, .5, .6, .55, .31, 1., 1.)
    W.write_pk(sky, 2, x, pk, C[:2 * N, :2 * N], nsims=1000)
    W.write_bk(sky, bk, k123=k123, cov_bk=C[2 * N:, 2 * N:], cov_pkbk=C[:2 * N, 2 * N:], bk_multipole=stored, nsims=1000)
    save_hdf5(path, {'s1': sky})
    return bk, C[2 * N:, 2 * N:], M0


def test_default_bk_multipole_reaches_correlator_and_covariance(tmp_path):
    """Without bk_multipole, the monopole is set on the config the Correlator and the Likelihood receive, and its own covariance block is used
    (the default was set on a copy: the Correlator got none, and a fake written from it paired B0 with the first stored block)."""
    from pybird.io_pb import ReadWrite
    bk, Cbk, M0 = _bk_sky_file(tmp_path / 'd.h5', [{'l': 2, 'mu_i': 3}, {'l': 0, 'mu_i': 1}])
    cfg = {'output': 'bPk, bBk', 'data_path': str(tmp_path), 'data_file': 'd.h5', 'multipole': 2, 'sky': {'s1': {'min_pk': [.0, .0], 'max_pk': [1., 1.], 'min_bk': 0., 'max_bk': 1.}}}
    with pytest.warns(UserWarning, match='monopole'): c, _, fc, fd = ReadWrite().read(cfg, verbose=False, return_config=True)
    assert c['bk_multipole'] == fc[0]['bk_multipole'] == [{'l': 0, 'mu_i': 1}]
    np.testing.assert_array_equal(fd[0]['y'][-M0:], bk[1])
    np.testing.assert_array_equal(np.diag(fd[0]['c'])[-M0:], np.diag(Cbk)[M0:])


def test_bk_without_a_stored_monopole_needs_explicit_multipoles(tmp_path):
    from pybird.io_pb import ReadWrite
    _bk_sky_file(tmp_path / 'd.h5', [{'l': 2, 'mu_i': 1}])
    cfg = {'output': 'bBk', 'data_path': str(tmp_path), 'data_file': 'd.h5', 'sky': {'s1': {'min_bk': 0., 'max_bk': 1.}}}
    with pytest.raises(ValueError, match='no Bk monopole'): ReadWrite().read(cfg, verbose=False)
    c, _, fc, _ = ReadWrite().read({**cfg, 'bk_multipole': 1}, verbose=False, return_config=True) # legacy integer: the first stored
    assert fc[0]['bk_multipole'] == [{'l': 2, 'mu_i': 1}]


def test_read_only_cache_hit_does_not_fail(tmp_path, monkeypatch):
    """A cache hit refreshes the mtime (pybird-clear-cache); on a read-only cache that fails and the cached file is used as it is"""
    from pybird import bk_projection
    f = tmp_path / 'm.h5'; f.write_bytes(b'')
    def deny(*a, **k): raise PermissionError('read-only')
    monkeypatch.setattr(bk_projection.os, 'utime', deny)
    bk_projection._touch(str(f))
