"""Exact-time coefficients G1, Y1, G1t, V12t (and f, D) by forward ODEs for their deviations from EdS (traceable, float32-safe); clustering quintessence,
massive neutrinos (source (1 - f_nu) Omega_m) and modified gravity (EFTofDE, nDGP). The Green's-function integrals of arXiv:2005.04805 and 2111.05739 (``ExactTime``) are kept as a NumPy/SciPy reference."""

from __future__ import annotations

from functools import lru_cache

from pybird.module import *
import numpy as np
from scipy.integrate import quad, quad_vec

from pybird.greenfunction import GreenFunction

if is_jax: from jax.lax import scan
else:
    def scan(step, carry, xs):
        for x in zip(*xs): carry, _ = step(carry, x)
        return carry, None


EXACT_TIME_KEYS = ("G1", "Y1", "G1t", "V12t")

### Forward ODE
# State: deviations from EdS of (f, mG1d, mG1t, mG2d, mG2t, mV11d, mV11t, mV12d, mV12t) and of ln D - ln a.
_EDS = (0., 5/7, 3/7, 2/7, 4/7, 1/6, 1/14, 1/21, 1/7)


def cpl_background(a, Omega0_m, w0=-1., wa=0., Omega0_k=0.):
    """Omega_k(a), Omega_de(a), w(a) of a CPL background without radiation; Omega_m(a) = 1 - Omega_k - Omega_de."""
    ek, ed = Omega0_k * a, (1. - Omega0_m - Omega0_k) * a**(-3. * (w0 + wa)) * exp(3. * wa * (a - 1.)) # in units of Omega0_m a^-3
    E2 = Omega0_m + ek + ed
    return ek / E2, ed / E2, w0 + wa * (1. - a)


### Modified gravity (arXiv:1712.02782, 2211.12523)
MG_MODELS = {"eftofde": ("alpha_B0", "alpha_T0", "alpha_V10", "alpha_V20"), "ndgp": ("sqrt_Omega_rc",)}


def mg_couplings(a, Omega0_m, w0, wa, mg):
    """Quasi-static Poisson couplings mu - 1, mu_2, mu_22 (2211.12523 eq. sol_NL1) on a flat CPL background; mg = {'model': ..., parameters}.

    'eftofde': 1712.02782 eqs. (3.11)-(3.26) with alpha_M = 0, alpha_i(a) = alpha_i0 Omega_DE(a) / Omega_DE,0 (2503.04602 normalisation; hi_class
    'propto_omega' with alpha_B^hi = -2 alpha_B). 'ndgp': nu - 1 = 1/(3 beta), mu_2 = -E^2/(2 Omega_rc (3 beta)^3), mu_22 = E^4/(2 Omega_rc^2 (3 beta)^5)
    (arXiv:2211.12523), written in s = sqrt(Omega_rc) so that they are analytic at s = 0. At the corner alpha_i = 0, w = -1 (nu = 0) the couplings are set to 0.
    """
    _, Od, w = cpl_background(a, Omega0_m, w0, wa); Om = 1. - Od
    dlnH = -1.5 * (Om + (1. + w) * Od) # dot H / H^2
    if mg["model"] == "ndgp":
        s = mg.get("sqrt_Omega_rc", 0.); E = sqrt(Omega0_m / a**3 / Om); d = 3. * (s + E * (1. + dlnH / 3.)) # 3 beta s
        r = E / d # O(1): no large powers of E (float32 jvp of E^4/d^5 overflows at a ~ 1e-3)
        return s / d, -0.5 * s * r**2 / d, 0.5 * s * r**4 / d
    Ode0 = 1. - Omega0_m; dlnOd = -3. * (1. + w) - 2. * dlnH # d ln Omega_DE / d ln a
    aB, aT, aV1, aV2 = (mg.get(k, 0.) * Od / Ode0 for k in MG_MODELS["eftofde"]); daB, daV1, daV2 = aB * dlnOd, aV1 * dlnOd, aV2 * dlnOd
    xi = aB * (1. + aT) + aT
    nu = -((1. + aB) * xi + aB * dlnH + daB - 1.5 * (1. + w) * Od) # = -((1 + aB)(xi + dlnH) + daB + 3/2 Om), every term O(Omega_DE) (float32)
    nu_safe = where(nu == 0., 1., nu)
    mu = 1. + aT + xi**2 / nu_safe; mPsi = 1. + xi * aB / nu_safe; mchi = xi / nu_safe
    C3 = -aT - aV2 * (1. + dlnH) + daV2
    C4 = -4. * aB - 3. * aT - (aV1 + aV2) - 3. * aV2 * dlnH + daV1 + daV2
    mu2 = mchi / 4. * (6. * mu * mPsi * aV2 + 3. * mchi * mu * aV1 + 3. * mchi * mPsi * C3 + mchi**2 * C4)
    v = mchi * aV1 + 2. * mPsi * aV2
    mu22 = (5. * mu * mchi**2 * v**2 + 2. * mchi**3 * (3. * mPsi * C3 + mchi * C4) * v
            + (2. * aV2 * mu * (2. * mPsi - 1.) + 2. * aV1 * mchi * mu + (3. * mPsi - 1.) * C3 * mchi + C4 * mchi**2)**2 / nu_safe) / 8.
    return mu - 1., mu2, mu22


def mg_nu(a, Omega0_m, w0, wa, mg):
    """EFTofDE nu(a) = c_s^2 alpha / 2 (1712.02782 eq. 3.12): the stability condition is nu > 0 at every time."""
    _, Od, w = cpl_background(a, Omega0_m, w0, wa); Om = 1. - Od; dlnH = -1.5 * (Om + (1. + w) * Od)
    aB, aT = (mg.get(k, 0.) * Od / (1. - Omega0_m) for k in ("alpha_B0", "alpha_T0"))
    return -((1. + aB) * (aB * (1. + aT) + aT) + aB * dlnH + aB * (-3. * (1. + w) - 2. * dlnH) - 1.5 * (1. + w) * Od)


def mg_nu_min(Omega0_m, w0, wa, mg, n=200):
    """Stability margin: min over a in [1e-3, 1] of nu(a) Omega_DE,0 / Omega_DE(a) (nu, and alpha_i, scale as Omega_DE), >= 0 if stable (0: GR edge at w = -1); 1 for nDGP (normal branch)."""
    if mg["model"] == "ndgp": return 1. + 0. * Omega0_m
    a = 10.**(-3. * (1. - asarray(np.linspace(0., 1., n)))); Od = cpl_background(a, Omega0_m, w0, wa)[1]
    return (mg_nu(a, Omega0_m, w0, wa, mg) * (1. - Omega0_m) / Od).min()


def _check_mg(mg, Omega0_k=0., quintessence=False):
    if mg is None: return
    if mg.get("model") not in MG_MODELS: raise ValueError(f"MG model must be one of {tuple(MG_MODELS)}, got {mg.get('model')!r}.")
    unknown = set(mg) - {"model", *MG_MODELS[mg["model"]]}
    if unknown: raise ValueError(f"Unknown parameters {sorted(unknown)} for MG model {mg['model']!r} (alpha_M is not supported).")
    if quintessence: raise ValueError("Modified gravity cannot be combined with clustering quintessence.")
    try: curved = bool(np.any(np.asarray(Omega0_k) != 0.))
    except Exception: curved = False # traced value: checked when concrete
    if curved: raise ValueError("Modified gravity is implemented on flat backgrounds only.")


def _coefficients(x, p, quintessence, mg=None):
    """Small background combinations at ln a = x: f/C - 1, F - 1/2, S0 - 3/2 (computed as small numbers for float32), and the MG couplings mu - 1, mu_2, mu_22."""
    Omega0_m, w0, wa, Omega0_k, f_nu = p
    a = exp(x); Ok, Od, w = cpl_background(a, Omega0_m, w0, wa, Omega0_k); eps = Ok + Od
    if quintessence:
        r = Od / (1. - eps); dC = (1. + w) * r; dlnC = r * (-wa * a - 3. * w * (1. + w)) / (1. + dC)
    else: dC, dlnC = 0., 0.
    dmu, mu2, mu22 = mg_couplings(a, Omega0_m, w0, wa, mg) if mg is not None else (0., 0., 0.)
    dF = 0.5 * Ok - 1.5 * w * Od - dlnC
    dS0 = 1.5 * ((dC + dmu) * (1. - f_nu) * (1. - eps) - f_nu - eps + f_nu * eps) # S0 = 3/2 (1 - f_nu) Omega_m(a) C(a) mu(a) (C = 1 with MG)
    return dC, dF, dS0, (mu2, mu22, 1.5 * (1. - f_nu) * (1. - eps))


def _linear(n, dvd, dvt, vEd, vEt, df, dSf, sd, st):
    """Deviation of (B - n f) v + s from its EdS value; v = vE + dv, B = [[0, f], [S0/f, f - S0/f]]."""
    return (-n * dvd + dvt - n * df * (vEd + dvd) + df * (vEt + dvt) + sd,
            1.5 * dvd - (0.5 + n) * dvt + dSf * (vEd + dvd) + (df - dSf - n * df) * (vEt + dvt) + st)


def _mg_sources(f, g1d, mg_terms):
    """MG sources of the Euler channel (2211.12523 App. A): mu_2 M_1 at second order, M_1 (mu_2 mG1d + M_2) at third order; M_1 = (3/2 Omega_m)^2 / f, M_2 = mu_22/2 3/2 Omega_m."""
    mu2, mu22, cl = mg_terms; m1 = cl**2 / f
    return mu2 * m1, m1 * (mu2 * (5/7 + g1d) + 0.5 * mu22 * cl)


def _rhs(x, y, p, quintessence, mg=None):
    df, g1d, g1t, g2d, g2t, h11d, h11t, h12d, h12t, _ = y
    dC, dF, dS0, mg_terms = _coefficients(x, p, quintessence, mg)
    f = 1. + df; q = (df - dC) / (1. + dC); dSf = (dS0 - 1.5 * df) / f # q = f/C - 1, dSf = S0/f - 3/2
    s3 = 3/7 * q + (1. + q) * g1t # f mG1t / C - 3/7
    sg, sm = _mg_sources(f, g1d, mg_terms) if mg is not None else (0., 0.)
    E = _EDS
    return (-dF * f - 2.5 * df + dS0 - df**2, # f' = -F f + S0 - f^2
            *_linear(2, g1d, g1t, E[1], E[2], df, dSf, q, sg), *_linear(2, g2d, g2t, E[3], E[4], df, dSf, 0., q - sg),
            *_linear(3, h11d, h11t, E[5], E[6], df, dSf, s3, sm), *_linear(3, h12d, h12t, E[7], E[8], df, dSf, 0., s3 - sm),
            df)


def _fixed_point(x, p, quintessence, mg=None):
    """Quasi-static attractor at x (background frozen): exact deep in matter domination, also with f_nu > 0."""
    dC, dF, dS0, mg_terms = _coefficients(x, p, quintessence, mg)
    b, c = 2.5 + dF, dS0 - dF
    df = 2. * c / (b + sqrt(b**2 + 4. * c)) # root of df^2 + b df - c = 0 near 0
    f = 1. + df; q = (df - dC) / (1. + dC); dSf = (dS0 - 1.5 * df) / f
    def solve(n, vEd, vEt, sd, st): # (B_EdS + dB) dv = -(dB vE + s)
        m00, m01, m10, m11 = -n - n * df, 1. + df, 1.5 + dSf, -0.5 - n + df - dSf - n * df
        r0, r1 = _linear(n, 0., 0., vEd, vEt, df, dSf, sd, st); det = m00 * m11 - m01 * m10
        return -(m11 * r0 - m01 * r1) / det, -(m00 * r1 - m10 * r0) / det
    sg = _mg_sources(f, 0., mg_terms)[0] if mg is not None else 0.
    E = _EDS; g1 = solve(2, E[1], E[2], q, sg); s3 = 3/7 * q + (1. + q) * g1[1]
    sm = _mg_sources(f, g1[0], mg_terms)[1] if mg is not None else 0.
    return (df, *g1, *solve(2, E[3], E[4], 0., q - sg), *solve(3, E[5], E[6], s3, sm), *solve(3, E[7], E[8], 0., s3 - sm), 0. * df)


def exact_time(Omega0_m, z, w0=-1., wa=0., Omega0_k=0., f_nu=0., quintessence=False, mg=None, N=64, a0=1e-3, power=0.5):
    """Exact-time coefficients and linear growth at redshift(s) z by fixed-step RK4 (inputs broadcast; traceable and differentiable).

    Returns G1, Y1, G1t, V12t, f and D (normalised to D(a0) = a0). The source uses the clustering
    density (1 - f_nu) Omega_m(a), the expansion the total matter. N steps uniform in ``a**power`` from a0 to 1/(1+z), started on the
    quasi-static attractor at a0.
    ``mg``: modified gravity, {'model': 'eftofde' | 'ndgp', parameters} (``MG_MODELS``, ``mg_couplings``; flat backgrounds).
    """
    _check_mg(mg, Omega0_k, quintessence)
    if mg is not None: mg = {k: v if k == "model" else asarray(v, dtype=float) for k, v in mg.items()}
    p = tuple(asarray(v, dtype=float) for v in (Omega0_m, w0, wa, Omega0_k, f_nu))
    x0, xt = log(a0) + 0. * p[0], -log(1. + asarray(z, dtype=float))
    u = a0**power + (exp(power * xt) - a0**power) * arange(N + 1).reshape((-1,) + (1,) * np.ndim(xt)) / N
    xs = log(u) / power; xs, hs = xs[:-1], xs[1:] - xs[:-1]
    def step(y, xh):
        x, h = xh
        k1 = _rhs(x, y, p, quintessence, mg)
        k2 = _rhs(x + h / 2, tuple(a + h / 2 * b for a, b in zip(y, k1)), p, quintessence, mg)
        k3 = _rhs(x + h / 2, tuple(a + h / 2 * b for a, b in zip(y, k2)), p, quintessence, mg)
        k4 = _rhs(x + h, tuple(a + h * b for a, b in zip(y, k3)), p, quintessence, mg)
        return tuple(a + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(y, k1, k2, k3, k4)), None
    y0 = tuple(v + 0. * xt for v in _fixed_point(x0, p, quintessence, mg))
    (df, g1d, g1t, g2d, g2t, h11d, h11t, h12d, h12t, dlnD), _ = scan(step, y0, (xs, hs))
    G1 = 1. + g1d + g2d if quintessence else 1. + 0. * df
    Y1 = h11d + h12d - (3/14 * (G1**2 - 1.) if quintessence else 0.)
    return {"G1": G1, "Y1": Y1, "G1t": 3/7 + g1t, "V12t": 1/7 + h12t, "f": 1. + df, "D": exp(xt + dlnD)}


class ExactTime:
    """Reference second- and third-order time integrals (nested SciPy quadratures; exact_time is the production path).

    ``linear`` may be any object exposing ``D``, ``DD``, ``fplus``, ``C`` and
    the four retarded Green functions: in PyBird, a :class:`~pybird.greenfunction.GreenFunction`.
    ``I*`` are the integrands (ai, a), ``m*`` their integrals from the lower bound to a (cached); ``coefficients`` returns those used by ``Bird``.
    """

    def __init__(self, linear, epsrel=None):
        self.linear = linear
        self.epsrel = linear.epsrel if epsrel is None else float(epsrel)
        self.lower_bound = getattr(linear, "lower_bound", 0.0)
        self.vectorize = getattr(linear, "vectorize", False)

    def _integrate(self, integrand, a, epsabs=None):
        kwargs = {"epsrel": self.epsrel}
        if epsabs is not None:
            kwargs["epsabs"] = epsabs
        integrate = quad_vec if self.vectorize else quad
        return integrate(integrand, self.lower_bound, a, args=(a,), **kwargs)[0]

    def _mg(self, ai, sigma=None):
        """MG Euler sources (2211.12523 App. A): mu_2 M_1 (second order) or M_1 (mu_2 mG_sigma^delta +- M_2) (third order, sigma = 1, 2)."""
        g = self.linear; dmu, mu2, mu22 = g.mg_couplings(ai); cl = 1.5 * g.Omega_m(ai); m1 = cl**2 / g.fplus(ai)
        if sigma is None: return mu2 * m1
        return m1 * (mu2 * (self.mG1d if sigma == 1 else self.mG2d)(ai) + (0.5 if sigma == 1 else -0.5) * mu22 * cl)

    def _second_order_integrand(self, ai, a, green, sigma):
        g = self.linear
        if g.mg is None: return g.fplus(ai) * g.D(ai) ** 2 * green(a, ai) / g.D(a) ** 2 / g.C(ai)
        s = self._mg(ai)
        G = g.G1d if green in (g.G1d, g.G2d) else g.G1t # delta or theta Green's functions
        G2 = g.G2d if G == g.G1d else g.G2t
        val = G(a, ai) * g.fplus(ai) + G2(a, ai) * s if sigma == 1 else G2(a, ai) * (g.fplus(ai) - s)
        return val * g.D(ai) ** 2 / g.D(a) ** 2

    def I1d(self, ai, a):
        return self._second_order_integrand(ai, a, self.linear.G1d, 1)

    def I2d(self, ai, a):
        return self._second_order_integrand(ai, a, self.linear.G2d, 2)

    def I1t(self, ai, a):
        return self._second_order_integrand(ai, a, self.linear.G1t, 1)

    def I2t(self, ai, a):
        return self._second_order_integrand(ai, a, self.linear.G2t, 2)

    @lru_cache(maxsize=4096)
    def mG1d(self, a):
        return self._integrate(self.I1d, a)

    @lru_cache(maxsize=4096)
    def mG2d(self, a):
        return self._integrate(self.I2d, a)

    @lru_cache(maxsize=4096)
    def mG1t(self, a):
        return self._integrate(self.I1t, a)

    @lru_cache(maxsize=4096)
    def mG2t(self, a):
        return self._integrate(self.I2t, a)

    def G(self, a):
        """G = mG1d + mG2d (G1 of the Bird coefficients with clustering quintessence)."""
        return self.mG1d(a) + self.mG2d(a)

    def _third_order_integrand(self, ai, a, second_order, green, sigma=None):
        g = self.linear
        base = g.fplus(ai) * second_order(ai) * green(a, ai) * (g.D(ai) / g.D(a)) ** 3 / g.C(ai)
        if g.mg is None: return base
        G2 = g.G2d if green in (g.G1d, g.G2d) else g.G2t # MG term on the Euler channel, + in the G1 integrals, - in the G2 ones
        sign = 1. if green in (g.G1d, g.G1t) else -1.
        return base + sign * G2(a, ai) * self._mg(ai, sigma) * (g.D(ai) / g.D(a)) ** 3

    def IU1d(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG1d, self.linear.G1d, 1)

    def IU2d(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG2d, self.linear.G1d, 2)

    def IU1t(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG1d, self.linear.G1t, 1)

    def IU2t(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG2d, self.linear.G1t, 2)

    def IV11d(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG1t, self.linear.G1d, 1)

    def IV12d(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG1t, self.linear.G2d, 1)

    def IV21d(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG2t, self.linear.G1d, 2)

    def IV22d(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG2t, self.linear.G2d, 2)

    def IV11t(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG1t, self.linear.G1t, 1)

    def IV12t(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG1t, self.linear.G2t, 1)

    def IV21t(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG2t, self.linear.G1t, 2)

    def IV22t(self, ai, a):
        return self._third_order_integrand(ai, a, self.mG2t, self.linear.G2t, 2)

    @lru_cache(maxsize=4096)
    def mU1d(self, a):
        return self._integrate(self.IU1d, a)

    @lru_cache(maxsize=4096)
    def mU2d(self, a):
        return self._integrate(self.IU2d, a)

    @lru_cache(maxsize=4096)
    def mU1t(self, a):
        return self._integrate(self.IU1t, a)

    @lru_cache(maxsize=4096)
    def mU2t(self, a):
        return self._integrate(self.IU2t, a)

    @lru_cache(maxsize=4096)
    def mV11d(self, a):
        return self._integrate(self.IV11d, a)

    @lru_cache(maxsize=4096)
    def mV12d(self, a):
        return self._integrate(self.IV12d, a)

    @lru_cache(maxsize=4096)
    def mV21d(self, a):
        return self._integrate(self.IV21d, a)

    @lru_cache(maxsize=4096)
    def mV22d(self, a):
        return self._integrate(self.IV22d, a)

    @lru_cache(maxsize=4096)
    def mV11t(self, a):
        return self._integrate(self.IV11t, a)

    @lru_cache(maxsize=4096)
    def mV12t(self, a):
        return self._integrate(self.IV12t, a, epsabs=1.49e-5)

    @lru_cache(maxsize=4096)
    def mV21t(self, a):
        return self._integrate(self.IV21t, a)

    @lru_cache(maxsize=4096)
    def mV22t(self, a):
        return self._integrate(self.IV22t, a)

    def Y(self, a):
        """Y = mV11d + mV12d - 3/14 c, with c = G^2 for clustering quintessence, else 1."""
        baseline = -3.0 / 14.0 * self.G(a) ** 2 if self.linear.quintessence else -3.0 / 14.0
        return baseline + self.mV11d(a) + self.mV12d(a)

    def coefficients(self, a):
        """Nonlinear coefficients consumed by ``Bird`` at the scale factor a: {G1, Y1, G1t, V12t} (EdS values for Omega0_m = 1, Omega0_k = 0)."""
        a = float(a)
        if self.linear.is_eds:
            return {"G1": 1.0, "Y1": 0.0, "G1t": 3.0 / 7.0, "V12t": 1.0 / 7.0}
        return {
            "G1": float(self.G(a)) if self.linear.quintessence else 1.0,
            "Y1": float(self.Y(a)),
            "G1t": float(self.mG1t(a)),
            "V12t": float(self.mV12t(a)),
        }


def _background_inputs(cosmology):
    missing = [key for key in ("Omega0_m", "z") if cosmology.get(key) is None]
    if missing: raise ValueError("Exact-time evolution requires " + ", ".join(repr(key) for key in missing) + ".")
    get = lambda key, default: default if cosmology.get(key) is None else cosmology[key]
    return cosmology["Omega0_m"], cosmology["z"], get("w0_fld", -1.), get("wa_fld", 0.), get("Omega0_k", 0.), get("f_nu", 0.)


def compute_exact_time(cosmology, quintessence=False, **kwargs):
    """Exact-time coefficients {G1, Y1, G1t, V12t} from the background keys ``Omega0_m``, ``z`` (required), ``w0_fld``, ``wa_fld``, ``Omega0_k``, ``f_nu``
    (optional; arrays broadcast); kwargs (mg, N, a0, power) go to exact_time."""
    Omega0_m, z, w0, wa, Omega0_k, f_nu = _background_inputs(cosmology)
    out = exact_time(Omega0_m, z, w0, wa, Omega0_k, f_nu, quintessence=quintessence, **kwargs)
    return {key: float(out[key]) if not is_jax and np.ndim(out[key]) == 0 else out[key] for key in EXACT_TIME_KEYS}


def compute_exact_time_green(cosmology, quintessence=False, epsrel=None, mg=None):
    """Reference: the same coefficients from the nested Green's-function integrals (NumPy/SciPy, one background at a time; no f_nu; scalar ``mg`` parameters)."""
    values = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in _background_inputs(cosmology)[:5]))
    shape = values[0].shape; outputs = {key: np.empty(shape, dtype=float) for key in EXACT_TIME_KEYS}
    for index in np.ndindex(shape):
        Omega0_m, z, w0, wa, Omega0_k = (float(v[index]) for v in values)
        linear = GreenFunction(Omega0_m, w0=w0, wa=wa, Omega0_k=Omega0_k, quintessence=quintessence, mg=mg)
        for key, value in ExactTime(linear, epsrel=epsrel).coefficients(1. / (1. + z)).items(): outputs[key][index] = value
    return {key: float(v) if not shape else v for key, v in outputs.items()}
