"""Linear growth functions and retarded Green functions of the reference exact-time calculation (``exact_time.ExactTime``).

The public API uses the scale factor ``a`` throughout. LCDM and constant-w models use
analytic solutions (integral or hypergeometric), while CPL w0-wa models, curved
backgrounds and modified gravity integrate the growth equation with SciPy.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad, quad_vec, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.special import hyp2f1


class GreenFunction:
    """Growing/decaying linear modes and their retarded Green functions (reference for exact_time.exact_time, not used in production).

    The numerical-growth path (w0wa, curvature, modified gravity) starts the time integrals at ``a_initial``: their integrands tend to a constant as a -> 0, so
    ~``a_initial`` (6e-6 by default) is missing from each coefficient; pass a smaller ``a_initial`` for a reference.

    ``w`` is kept as a backwards-compatible alias for ``w0``. Dynamical dark
    energy follows ``w(a) = w0 + wa (1-a)``. Set ``quintessence=True`` to use
    the clustering-quintessence factor ``C(a)``.
    """

    _EXACT_TIME_METHODS = frozenset(
        {
            "I1d", "I2d", "I1t", "I2t",
            "mG1d", "mG2d", "mG1t", "mG2t", "G",
            "IU1d", "IU2d", "IU1t", "IU2t",
            "IV11d", "IV12d", "IV21d", "IV22d",
            "IV11t", "IV12t", "IV21t", "IV22t",
            "mU1d", "mU2d", "mU1t", "mU2t",
            "mV11d", "mV12d", "mV21d", "mV22d",
            "mV11t", "mV12t", "mV21t", "mV22t", "Y",
        }
    )

    def __init__(
        self,
        Omega0_m,
        w=None,
        w0=None,
        wa=0.0,
        quintessence=False,
        Omega0_k=0.0,
        vectorize=False,
        a_initial=np.exp(-12.0),
        mg=None,
    ):
        if w is not None and w0 is not None and not np.allclose(w, w0):
            raise ValueError("'w' and 'w0' describe the same parameter and must agree.")

        explicit_w = w is not None or w0 is not None
        self.vectorize = bool(vectorize)
        self.Omega0_m = np.asarray(Omega0_m) if self.vectorize else float(Omega0_m)
        self.Omega0_k = np.asarray(Omega0_k) if self.vectorize else float(Omega0_k)
        self.w0 = -1.0 if w0 is None and w is None else (w0 if w0 is not None else w)
        self.w0 = np.asarray(self.w0) if self.vectorize else float(self.w0)
        self.wa = np.asarray(wa) if self.vectorize else float(wa)
        self.w = self.w0
        self.quintessence = bool(quintessence)
        self.wcdm = bool(explicit_w or np.any(np.asarray(self.wa) != 0.0)) and not self.quintessence
        self.OmegaL_by_Omega_m = (
            1.0 - self.Omega0_m - self.Omega0_k
        ) / self.Omega0_m
        self.epsrel = 1.0e-4
        self.a_initial = float(a_initial)
        self.lower_bound = 0.0

        if np.any(np.asarray(self.Omega0_m) <= 0.0):
            raise ValueError("Omega0_m must be positive.")
        if not 0.0 < self.a_initial < 1.0:
            raise ValueError("a_initial must lie between zero and one.")

        from pybird.exact_time import _check_mg
        _check_mg(mg, self.Omega0_k, self.quintessence)
        self.mg = mg # modified gravity (exact_time.mg_couplings): numerical growth with source 3/2 Omega_m mu
        if mg is not None: self.wcdm = False
        self._numerical_growth = bool(
            np.any(np.asarray(self.wa) != 0.0)
            or np.any(np.asarray(self.Omega0_k) != 0.0)
            or mg is not None
        )
        if self._numerical_growth:
            if self.vectorize or np.ndim(self.Omega0_m) != 0:
                raise ValueError(
                    "Use compute_exact_time for batches of curved or w0-wa cosmologies."
                )
            self.lower_bound = self.a_initial
            self._solve_growth()

    @property
    def is_eds(self):
        """Einstein-de Sitter background (Omega0_m = 1, flat)."""
        return bool(
            np.ndim(self.Omega0_m) == 0
            and self.Omega0_m == 1.0
            and self.Omega0_k == 0.0
        )

    def equation_of_state(self, a):
        """CPL equation of state, ``w(a) = w0 + wa (1-a)``."""
        return self.w0 + self.wa * (1.0 - np.asarray(a))

    def _rho_de(self, a):
        a = np.asarray(a)
        return a ** (-3.0 * (1.0 + self.w0 + self.wa)) * np.exp(
            3.0 * self.wa * (a - 1.0)
        )

    def E2(self, a):
        """Squared physical Hubble rate in units of H0."""
        a = np.asarray(a)
        Omega0_de = 1.0 - self.Omega0_m - self.Omega0_k
        return (
            self.Omega0_m * a**-3
            + self.Omega0_k * a**-2
            + Omega0_de * self._rho_de(a)
        )

    def H(self, a):
        """Conformal Hubble rate in units of H0."""
        return np.asarray(a) * np.sqrt(self.E2(a))

    def Omega_m(self, a):
        """Matter density parameter Omega_m(a)."""
        a = np.asarray(a)
        return self.Omega0_m * a**-3 / self.E2(a)

    def Omega_de(self, a):
        """Dark-energy density parameter Omega_de(a)."""
        a = np.asarray(a)
        Omega0_de = 1.0 - self.Omega0_m - self.Omega0_k
        return Omega0_de * self._rho_de(a) / self.E2(a)

    def C(self, a):
        """Clustering-quintessence factor C(a) = 1 + (1 + w) Omega_de / Omega_m (1 without quintessence)."""
        if not self.quintessence:
            return np.ones_like(np.asarray(a), dtype=float)
        return 1.0 + (1.0 + self.equation_of_state(a)) * (
            self.Omega_de(a) / self.Omega_m(a)
        )

    def mg_couplings(self, a):
        """MG couplings (mu - 1, mu_2, mu_22) at a (zeros without MG)."""
        if self.mg is None: return 0.0, 0.0, 0.0
        from pybird.exact_time import mg_couplings
        return mg_couplings(np.asarray(a), self.Omega0_m, self.w0, self.wa, self.mg)

    def _dlnHphysical_dlna(self, a):
        a = np.asarray(a)
        Omega_k = self.Omega0_k * a**-2 / self.E2(a)
        return -0.5 * (
            3.0 * self.Omega_m(a)
            + 2.0 * Omega_k
            + 3.0 * (1.0 + self.equation_of_state(a)) * self.Omega_de(a)
        )

    def _dlnC_dlna(self, a):
        if not self.quintessence:
            return np.zeros_like(np.asarray(a), dtype=float)
        w = self.equation_of_state(a)
        wp = -self.wa * np.asarray(a)
        ratio = self.Omega_de(a) / self.Omega_m(a)
        return ratio * (wp - 3.0 * w * (1.0 + w)) / self.C(a)

    def _solve_growth(self):
        x0 = np.log(self.a_initial)
        x = np.linspace(x0, 0.0, 1000)
        a0 = self.a_initial

        def rhs(loga, state):
            a = np.exp(loga)
            friction = 2.0 + self._dlnHphysical_dlna(a) - self._dlnC_dlna(a)
            source = 1.5 * self.Omega_m(a) * self.C(a) * (1.0 + self.mg_couplings(a)[0])
            D, Dx, Dminus, Dminus_x = state
            return (
                Dx,
                -friction * Dx + source * D,
                Dminus_x,
                -friction * Dminus_x + source * Dminus,
            )

        initial = (a0, a0, a0**-1.5, -1.5 * a0**-1.5)
        solution = solve_ivp(
            rhs,
            (x0, 0.0),
            initial,
            t_eval=x,
            rtol=1.0e-9,
            atol=1.0e-11,
        )
        if not solution.success:
            raise RuntimeError(f"Linear growth integration failed: {solution.message}")

        self._D_spline = CubicSpline(x, solution.y[0])
        self._DD_spline = CubicSpline(x, solution.y[1] / np.exp(x))
        self._Dminus_spline = CubicSpline(x, solution.y[2])
        self._DDminus_spline = CubicSpline(x, solution.y[3] / np.exp(x))

    def _check_numerical_domain(self, a):
        values = np.asarray(a)
        if np.any(values < self.a_initial) or np.any(values > 1.0):
            raise ValueError(
                f"Numerical growth is available for {self.a_initial} <= a <= 1."
            )
        return np.log(values)

    def H3(self, a):
        """Integrand C / H^3 (conformal H) of the growing mode."""
        return self.C(a) / self.H(a) ** 3

    def D(self, a):
        """Growing linear mode (its normalisation cancels from the exact-time ratios)."""
        if self._numerical_growth:
            return self._D_spline(self._check_numerical_domain(a))
        if self.wcdm:
            argument = -(np.asarray(a) ** (-3.0 * self.w0)) * self.OmegaL_by_Omega_m
            return np.asarray(a) * hyp2f1(
                (self.w0 - 1.0) / (2.0 * self.w0),
                -1.0 / (3.0 * self.w0),
                1.0 - 5.0 / (6.0 * self.w0),
                argument,
            )
        integrator = quad_vec if self.vectorize else quad
        integral = integrator(self.H3, 0.0, a, epsrel=self.epsrel)[0]
        return 2.5 * self.Omega0_m * integral * self.H(a) / np.asarray(a)

    def DD(self, a):
        """Derivative of the growing mode with respect to the scale factor."""
        if self._numerical_growth:
            return self._DD_spline(self._check_numerical_domain(a))
        if self.wcdm:
            argument = -(np.asarray(a) ** (-3.0 * self.w0)) * self.OmegaL_by_Omega_m
            return hyp2f1(
                (self.w0 - 1.0) / (2.0 * self.w0),
                -1.0 / (3.0 * self.w0),
                1.0 - 5.0 / (6.0 * self.w0),
                argument,
            ) - (
                np.asarray(a) ** (-3.0 * self.w0)
                * self.OmegaL_by_Omega_m
                * (3.0 * (self.w0 - 1.0) / (6.0 * self.w0 - 5.0))
                * hyp2f1(
                    1.5 - 0.5 / self.w0,
                    1.0 - 1.0 / (3.0 * self.w0),
                    2.0 - 5.0 / (6.0 * self.w0),
                    argument,
                )
            )
        return (2.5 - 1.5 * self.D(a) / np.asarray(a)) * self.Omega_m(a) * self.C(a)

    def fplus(self, a):
        """Growth rate of the growing mode, dln D/dln a."""
        return np.asarray(a) * self.DD(a) / self.D(a)

    def Dminus(self, a):
        """Decaying linear mode (a^-3/2 deep in matter domination)."""
        if self._numerical_growth:
            return self._Dminus_spline(self._check_numerical_domain(a))
        if self.wcdm:
            argument = -(np.asarray(a) ** (-3.0 * self.w0)) * self.OmegaL_by_Omega_m
            return np.asarray(a) ** -1.5 * hyp2f1(
                1.0 / (2.0 * self.w0),
                0.5 + 1.0 / (3.0 * self.w0),
                1.0 + 5.0 / (6.0 * self.w0),
                argument,
            )
        return self.H(a) / (np.asarray(a) * np.sqrt(self.Omega0_m))

    def DDminus(self, a):
        """Derivative of the decaying mode with respect to the scale factor."""
        if self._numerical_growth:
            return self._DDminus_spline(self._check_numerical_domain(a))
        if self.wcdm:
            argument = -(np.asarray(a) ** (-3.0 * self.w0)) * self.OmegaL_by_Omega_m
            return (
                (-1.0 + 3.0 * self.w0)
                * hyp2f1(
                    0.5 + 1.0 / (3.0 * self.w0),
                    1.0 / (2.0 * self.w0),
                    1.0 + 5.0 / (6.0 * self.w0),
                    argument,
                )
                - (2.0 + 3.0 * self.w0)
                * hyp2f1(
                    1.5 + 1.0 / (3.0 * self.w0),
                    1.0 / (2.0 * self.w0),
                    1.0 + 5.0 / (6.0 * self.w0),
                    argument,
                )
            ) / (2.0 * np.asarray(a) ** 2.5)
        return -1.5 * self.Omega_m(a) * self.Dminus(a) * self.C(a) / np.asarray(a)

    def fminus(self, a):
        """Logarithmic derivative of the decaying mode, dln Dminus/dln a."""
        return np.asarray(a) * self.DDminus(a) / self.Dminus(a)

    def W(self, a):
        """Wronskian DDminus D - DD Dminus of the two modes."""
        return self.DDminus(a) * self.D(a) - self.DD(a) * self.Dminus(a)

    def G1d(self, a, ai):
        """Retarded Green function from ai to a: density response (d) to a source in the continuity equation (1); G2: Euler equation, t: velocity."""
        return (
            self.DDminus(ai) * self.D(a) - self.DD(ai) * self.Dminus(a)
        ) / (ai * self.W(ai))

    def G2d(self, a, ai):
        return self.fplus(ai) * (
            self.Dminus(a) * self.D(ai) - self.D(a) * self.Dminus(ai)
        ) / (ai * ai * self.W(ai))

    def G1t(self, a, ai):
        return a * (
            self.DDminus(ai) * self.DD(a) - self.DD(ai) * self.DDminus(a)
        ) / (self.fplus(a) * ai * self.W(ai))

    def G2t(self, a, ai):
        return a * self.fplus(ai) * (
            self.DDminus(a) * self.D(ai) - self.DD(a) * self.Dminus(ai)
        ) / (self.fplus(a) * ai * ai * self.W(ai))

    def __getattr__(self, name):
        """Forward legacy nonlinear-integral calls to :class:`ExactTime`."""
        if name in self._EXACT_TIME_METHODS:
            from pybird.exact_time import ExactTime

            engine = self.__dict__.get("_exact_time_engine")
            if engine is None:
                engine = ExactTime(self)
                self.__dict__["_exact_time_engine"] = engine
            return getattr(engine, name)
        raise AttributeError(name)
