"""pybird.fake: default nuisance parameters, prior normalisation and the data it writes (engines and writers stubbed)."""
import numpy as np




def test_fake_default_westcoast_nuisance_parameters():
    from pybird.fake import Fake

    fake = Fake.__new__(Fake)
    fake.n_sky = 1
    fake.c = {
        "output": "bPk",
        "eft_basis": "westcoast",
        "with_nnlo_counterterm": False,
    }
    fake.set_nuisance()

    assert fake.fiducial_nuisance[0]["cct"] == 0.1843
    assert fake.fiducial_nuisance[0]["ce0"] == 0.0
    assert "Bc1" not in fake.fiducial_nuisance[0]


def test_fake_normalizes_all_active_prior_shapes(tmp_path):
    from pybird.fake import Fake

    class Engine:
        def compute(self, *_args, **_kwargs):
            pass

        def get(self, _nuisance):
            return np.ones((1, 1))

    class Writer:
        def write_common(self, *_args, **_kwargs):
            pass

        def write_pk(self, *_args, **_kwargs):
            pass

    fake = Fake.__new__(Fake)
    fake.n_sky = 1
    fake.c = {
        "multipole": 1,
        "eft_prior": {
            "b1": {
                "type": "flat",
                "mean": [0.8] * 4,
                "range": [0.8944] * 4,
            },
            "inactive": {
                "type": "gauss",
                "mean": [0.0] * 4,
                "range": [2.0] * 4,
            },
        },
    }
    fake.fiducial_nuisance = [{"b1": 1.9542}]
    fake.cosmo = {}
    fake.boltzmann = "Symbolic"
    fake.e = [Engine()]
    fake.cov = [np.eye(1)]
    fake.io = Writer()
    fake.save_dict_to_hdf5 = lambda *_args, **_kwargs: None
    fake.zmin = fake.zmax = fake.zeff = fake.Omega_m_fid = [0.5]
    fake.H_fid = fake.D_fid = [1.0]
    fake.kd = np.array([0.1])
    fake.dk = 0.01
    fake.path = str(tmp_path)
    fake.fake_data_filename = "fake.h5"
    fake.path_to_file = str(tmp_path / fake.fake_data_filename)
    fake.path_to_config = str(tmp_path / "fake.yaml")

    fake.set()

    assert fake.c["eft_prior"]["b1"]["mean"] == [1.9542]
    assert fake.c["eft_prior"]["b1"]["range"] == [0.8944]
    assert fake.c["eft_prior"]["inactive"]["range"] == [2.0] * 4


def test_fake_writes_joint_pk_bk_data(tmp_path):
    from pybird.fake import Fake

    class Engine:
        def compute(self, *_args, **_kwargs):
            pass

        def get(self, _nuisance):
            return [np.array([[1.0, 2.0]]), np.array([[3.0]])]

    class Writer:
        def __init__(self):
            self.pk = None
            self.bk = None

        def write_common(self, *_args, **_kwargs):
            pass

        def write_pk(self, _sky, _multipole, _k, values, covariance, **_kwargs):
            self.pk = (values, covariance)

        def write_bk(self, _sky, values, **kwargs):
            self.bk = (values, kwargs)

    fake = Fake.__new__(Fake)
    fake.n_sky = 1
    fake.c = {
        "output": "bPk,bBk",
        "multipole": 1,
        "bk_multipole": [{"l": 0, "mu_i": 1}],
        "eft_prior": {"Bb1": {"type": "flat", "mean": [2.0]}},
    }
    fake.fiducial_nuisance = [{"Bb1": 2.0}]
    fake.cosmo = {}
    fake.boltzmann = "Symbolic"
    fake.e = [Engine()]
    fake.cov = [np.eye(2)]
    fake.cov_bk = [np.eye(1)]
    fake.cov_pkbk = [np.array([[0.1], [0.2]])]
    fake.k123 = [np.array([[0.05], [0.05], [0.05]])]
    fake.k123_eff = fake.k123
    fake.bk_binsize = 0.01
    fake.io = Writer()
    fake.save_dict_to_hdf5 = lambda *_args, **_kwargs: None
    fake.zmin = fake.zmax = fake.zeff = [0.5]
    fake.Omega_m_fid = 0.31
    fake.H_fid = fake.D_fid = [1.0]
    fake.Veff = [1e9]
    fake.nbar = [3e-4]
    fake.kd = np.array([0.05, 0.10])
    fake.dk = 0.05
    fake.path = str(tmp_path)
    fake.fake_data_filename = "fake_bk.h5"
    fake.path_to_file = str(tmp_path / fake.fake_data_filename)
    fake.path_to_config = str(tmp_path / "fake_bk.yaml")

    fake.set()

    np.testing.assert_array_equal(fake.io.pk[0], [[1.0, 2.0]])
    np.testing.assert_array_equal(fake.io.bk[0], [[3.0]])
    np.testing.assert_array_equal(fake.io.bk[1]["cov_pkbk"], [[0.1], [0.2]])
    assert fake.io.bk[1]["bk_multipole"] == [{"l": 0, "mu_i": 1}]
