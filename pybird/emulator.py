from pybird.module import *
from pybird.common import co
import pybird.integrated_model_jax as integrated_model

class Emulator():
    """Neural-network emulator of the one-loop power spectrum templates (option ``with_emu``).

    The networks (`pybird.integrated_model_jax.IntegratedModel`, files in ``emu_path``) take the linear power spectrum,
    log(P/P_max) at the fixed ``knots`` (plus P_max and f for the resummed pieces), and return, per multipole, the 35 loop
    templates of the exact-time basis (``Nloop`` = 35), unresummed (``emu_ploopl_*``) or IR-resummed (``emu_IRPs*``),
    on the fixed emulator k array, up to ``kmax_emu`` = 0.4 h/Mpc.
    """

    def __init__(self, emu_path, load_models=True, co=co):
        """Read the emulator k array and knots from ``emu_path``, and load the networks if ``load_models``.

        Modifies ``co`` in place: kmax is capped at 0.4 h/Mpc, ``co.k`` is replaced by the emulator k array (up to kmax), ``co.Nloop`` = 35.
        """
        
        self.emu_path = emu_path
        self.kmax_emu = 0.4

        if co.kmax > self.kmax_emu:
            print(f"Warning: Asked kmax larger than kmax_emu. To avoid issues with the emulator, resetting the kmax to {self.kmax_emu}...")
            co.kmax = self.kmax_emu
        else:
            self.kmax_emu = co.kmax

        with h5py.File(self.emu_path + "/k_emu.h5", "r") as f: k_emu = array(f["k_emu"]) # load the fixed emulator k-array
        k_emu = k_emu[k_emu <= self.kmax_emu]
        co.k, co.Nk, co.Nloop = k_emu,  k_emu.shape[0], 35 # change internal k in the common class
        self.co = co

        with h5py.File(self.emu_path + "/knots.h5", "r") as f: self.knots = array(f["knots"]) # load the fixed knots for linear power spectrum spline decomposition
        self.logknots = log(self.knots)  # Sorting and removing duplicates

        if load_models:
            self.load_models()


    def load_models(self):
        """Load the eight networks (loops per multipole; IR-resummed P11, counterterm and loops per multipole) from the HDF5 files in ``emu_path``."""
        self.emu_ploopl_mono = integrated_model.IntegratedModel(None, None, None)
        self.emu_ploopl_mono.restore(self.emu_path + '/ploopl_mono_80knots_jax_model.h5')

        self.emu_ploopl_quad = integrated_model.IntegratedModel(None, None, None)
        self.emu_ploopl_quad.restore(self.emu_path + '/ploopl_quad_80knots_jax_model.h5')

        self.emu_ploopl_hex = integrated_model.IntegratedModel(None, None, None)
        self.emu_ploopl_hex.restore(self.emu_path + '/ploopl_hex_80knots_jax_model.h5')
        
        self.emu_IRPs11 = integrated_model.IntegratedModel(None, None, None)
        self.emu_IRPs11.restore(self.emu_path + '/irps11_80knots_jax_model.h5')

        self.emu_IRPsct = integrated_model.IntegratedModel(None, None, None)
        self.emu_IRPsct.restore(self.emu_path + '/irpsct_80knots_jax_model.h5')

        self.emu_IRPsloop_mono = integrated_model.IntegratedModel(None, None, None)
        self.emu_IRPsloop_mono.restore(self.emu_path + '/irpsloop_mono_80knots_jax_model.h5')

        self.emu_IRPsloop_quad = integrated_model.IntegratedModel(None, None, None)
        self.emu_IRPsloop_quad.restore(self.emu_path + '/irpsloop_quad_80knots_jax_model.h5')

        self.emu_IRPsloop_hex = integrated_model.IntegratedModel(None, None, None)
        self.emu_IRPsloop_hex.restore(self.emu_path + '/irpsloop_hex_80knots_jax_model.h5')



    def make_params(self, kk, pk, f=1.0, time=False, ir=False, pca=False):
        """Set the network inputs ``params``: log(P/P_max) at the knots (linear in log-log), followed by P_max and ``f`` if ``ir``; also sets ``pk_max``.

        Returns the log(P/P_max) at the knots. ``time`` and ``pca`` are unused.
        """

        pk_max = npmax(pk)
        self.pk_max = array(pk_max)

        pk_max_reshaped = self.pk_max.reshape(-1, 1)

        # Calculate ilogpk using JAX-compatible interp1d
        ilogpk = interp1d(log(kk), log(pk / pk_max_reshaped), axis=-1, kind='linear')
        logpk = ilogpk(self.logknots)

        if ir: 
            pk_max_array = array([[pk_max]]) # Make it two-dimensional
            f_array = array([[f]]) # Make it two-dimensional
            self.params = concatenate([logpk, pk_max_array, f_array], axis=1)
        
        else: 
            self.params = logpk

        return logpk

    def setPsCfl(self, bird, kk, pk, time, make_params=True):
        """Set ``bird.Ploopl`` (Nl, 35, Nk), the unresummed loops, from the emulator (inputs rebuilt from ``kk``, ``pk`` if ``make_params``; ``time`` is unused)."""
        if make_params: self.make_params(kk, pk, time=time,ir=False)

        predictions = hstack([
            self.emu_ploopl_mono.predict(self.params),
            self.emu_ploopl_quad.predict(self.params),
            self.emu_ploopl_hex.predict(self.params)
        ])

        shape = (3, 35, -1)
        scaling_factor = self.pk_max ** 2

        bird.Ploopl = predictions.reshape(shape)[:self.co.Nl, :, :self.co.Nk] * scaling_factor

    def PsCf_resum(self, bird, kk, pk, f, time, make_params=True,ir=True, pca=False):
        """Set the IR-resummed templates from the emulator: ``bird.Pctl`` and ``bird.Ploopl`` are replaced, the emulated IR correction is added to ``bird.P11l``."""
        if make_params: self.make_params(kk, pk, f=f, time=time, ir=ir, pca=pca)

        shape_3 = (3, 3, -1)
        shape_6 = (3, 6, -1)
        shape_35 = (3, 35, -1)
        scaling_factor = self.pk_max

        scaling_factor_squared = scaling_factor ** 2

        # Ensuring correct reshaping and multiplication
        fullIRPs11 = self.emu_IRPs11.predict(self.params).reshape(shape_3) * scaling_factor
        fullIRPsct = self.emu_IRPsct.predict(self.params).reshape(shape_6) * scaling_factor
        fullIRPsloop = hstack([
            self.emu_IRPsloop_mono.predict(self.params),
            self.emu_IRPsloop_quad.predict(self.params),
            self.emu_IRPsloop_hex.predict(self.params)
        ]).reshape(shape_35) * scaling_factor_squared

        bird.Pctl = fullIRPsct[:self.co.Nl, :, :self.co.Nk]
        bird.Ploopl = fullIRPsloop[:self.co.Nl, :, :self.co.Nk] 
        bird.P11l += fullIRPs11[:self.co.Nl, :, :self.co.Nk]
