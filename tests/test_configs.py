"""The likelihood configurations and data shipped in data/ (BOSS, DESI DR1, Stage IV) load and give the documented data vectors; the Cobaya component is discoverable."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from pybird.correlator import Correlator
from pybird.io_pb import ReadWrite, load_hdf5


REPO_ROOT = Path(__file__).resolve().parents[1]
EFTBOSS_DIR = REPO_ROOT / "data" / "eftboss"
STAGE4_DIR = REPO_ROOT / "data" / "stage4"


EFTBOSS_CONFIG_COUNTS = {
    "boss_cf.yaml": (4, 292),
    "boss_cmass_ngc_cf_wc.yaml": (1, 72),
    "boss_cmass_ngc_pk_ec.yaml": (1, 40),
    "boss_cmass_ngc_pk_eft.yaml": (1, 53),
    "boss_cmass_ngc_pk_wc.yaml": (1, 40),
    "boss_pk.yaml": (4, 160),
    "boss_pk_eth.yaml": (2, 80),
    "boss_pk_eth_4sky.yaml": (4, 144),
    "boss_pk_fast.yaml": (4, 216),
    "boss_pk_wc.yaml": (4, 160),
}


@pytest.mark.parametrize("name", ["ALL", "LRG2"])
def test_desi_dr1_fs_bao_config_and_data(name):
    config_path = REPO_ROOT / "data" / "desi_dr1" / "likelihood_config_v1" / f"{name}.yaml"
    config = yaml.safe_load(config_path.read_text())

    assert config["eft_basis"] == "westcoast"
    if name == "ALL":
        assert "ap_n_GL" not in config
    else:
        assert config["ap_n_GL"] == 12
    assert list(config["sky"]) == (["BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO"] if name == "ALL" else ["LRG2"])
    for prior in config["eft_prior"].values():
        assert len(prior["mean"]) == len(config["sky"])
        assert len(prior["range"]) == len(config["sky"])

    _, correlator_configs, data = ReadWrite().read(config, verbose=False)
    assert len(correlator_configs) == len(config["sky"])
    assert len(data) == len(config["sky"])
    assert all(
        Correlator(item, load_engines=False).c["ap_n_GL"]
        == (4 if name == "ALL" else 12)
        for item in correlator_configs
    )
    assert all(item["bao_rec_fid"] for item in data)
    for sky, item in zip(config["sky"], data):
        alpha_size = 1 if item["bao_rec_fid"].get("iso", False) else 2
        assert item["data_mask"].size == item["mask"].size + alpha_size
        assert item["y"].size == item["p"].shape[0] == item["data_mask"].size

    if name == "ALL":
        zero_model_chi2 = sum(item["y"] @ item["p"] @ item["y"] for item in data)
        assert sum(item["y"].size for item in data) == 442
        assert zero_model_chi2 == pytest.approx(155418.91146582036, rel=1e-12)


@pytest.mark.parametrize(
    ("name", "expected_skies", "expected_points"),
    [(name, *counts) for name, counts in EFTBOSS_CONFIG_COUNTS.items()],
)
def test_eftboss_configs_load(name, expected_skies, expected_points):
    config_path = EFTBOSS_DIR / "likelihood_config" / name
    config = yaml.safe_load(config_path.read_text())
    config["data_path"] = str(EFTBOSS_DIR)

    _, correlator_configs, data = ReadWrite().read(config, verbose=False)

    assert len(correlator_configs) == expected_skies
    assert len(data) == expected_skies
    assert sum(item["y"].size for item in data) == expected_points


def test_eftboss_config_directory_lists_every_config():
    config_dir = EFTBOSS_DIR / "likelihood_config"

    exclude = REPO_ROOT / "release" / "exclude.txt" # on master: configs removed from the public tree at export
    extra = {Path(l).name for l in exclude.read_text().splitlines() if l.startswith("data/eftboss/likelihood_config/")} if exclude.is_file() else set()
    assert {path.name for path in config_dir.glob("*.yaml")} - extra == set(EFTBOSS_CONFIG_COUNTS)
    assert not (EFTBOSS_DIR / "config").exists()


def test_stage4_config_loads():
    config = yaml.safe_load((STAGE4_DIR / "likelihood_config" / "stage4.yaml").read_text())
    config["data_path"] = str(STAGE4_DIR)

    _, correlator_configs, data = ReadWrite().read(config, verbose=False)

    assert len(correlator_configs) == len(data) == 7
    for cfg, d in zip(correlator_configs, data):
        assert d["y"].size == d["p"].shape[0] == 2 * 19 + 2 * 805
        assert cfg["with_ap"] and cfg["with_bk_ap"] and cfg["with_binning"] and cfg["with_bk_binning"]
        assert "bk_loop_matrix_path" not in cfg


def test_stage4_data_contract():
    data = load_hdf5(STAGE4_DIR / "stage4.h5")

    assert set(data) == {f"z{i}" for i in range(1, 8)}
    for sky in data.values():
        assert sky["bPk"]["l0"].shape == sky["bPk"]["l2"].shape == (19,)
        assert sky["bBk"]["k123"].shape == (3, 805)
        assert np.all(np.diff(sky["bBk"]["k123"], axis=0) >= 0.)  # k1 <= k2 <= k3
        for key in ("cov_pk", "cov_bk"):
            np.testing.assert_allclose(sky["cov"][key], sky["cov"][key].T)
            assert np.all(np.diag(sky["cov"][key]) > 0.)


def test_stage4_bispectrum_quadrupole_selection():
    config = yaml.safe_load((STAGE4_DIR / "likelihood_config" / "stage4.yaml").read_text())
    config["data_path"] = str(STAGE4_DIR)
    config["bk_multipole"] = [{"l": 2, "mu_i": 3}]

    _, correlator_configs, data = ReadWrite().read(config, verbose=False)

    assert data[0]["y"].size == data[0]["p"].shape[0] == 2 * 19 + 805
    assert data[0]["bk_multipole"] == correlator_configs[0]["bk_multipole"] == [{"l": 2, "mu_i": 3}]


def test_boss_cf_config_loads():
    config_path = REPO_ROOT / "data" / "eftboss" / "likelihood_config" / "boss_cmass_ngc_cf_wc.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["data_path"] = str(REPO_ROOT / config["data_path"])

    _, correlator_configs, data = ReadWrite().read(config, verbose=False)

    assert correlator_configs[0]["output"] == "bCf"
    assert correlator_configs[0]["xdata"].shape == data[0]["x"].shape
    assert data[0]["y"].size == data[0]["p"].shape[0]


def test_cf_cannot_be_combined_with_other_outputs():
    config_path = REPO_ROOT / "data" / "eftboss" / "likelihood_config" / "boss_cmass_ngc_cf_wc.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["data_path"] = str(REPO_ROOT / config["data_path"])
    config["output"] = "bCf,bPk"

    with pytest.raises(Exception, match="bCf cannot currently be combined"):
        ReadWrite().read(config, verbose=False)


def test_cobaya_component_is_package_discoverable():
    cobaya_likelihood = pytest.importorskip("cobaya.likelihood")
    from pybird.cobaya import PyBirdLikelihood, _resolve_config_path

    assert issubclass(PyBirdLikelihood, cobaya_likelihood.Likelihood)
    assert _resolve_config_path("likelihood_config_v1/LRG2.yaml").is_file()
    assert _resolve_config_path(
        "likelihood_config/boss_pk_eth_4sky.yaml"
    ).is_file()
