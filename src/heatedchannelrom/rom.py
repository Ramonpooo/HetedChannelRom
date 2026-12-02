"""
Fast, parameterised implementation of the 3-ODE drift-flux ROM of Note 38.

State vector X = (mu, v, s):
    mu : boiling boundary position (single phase on [0, mu], two phase on [mu, 1])
    v  : inlet velocity v_inlet
    s  : slope of the (linear) quality profile x = s (z - mu)

The equations are those of Note 38 (Sec. 2), with the following corrections
with respect to the first version of the note / code:

    * G24 = rho_in v (h_sat - h_in) - mu K3            (the source integrates to mu K3, not mu^2 K3)
    * G34 = int [ (C0 j + Vgj) d_z alpha - Npch (Nr - C0 alpha) ] dz   (sign of the source term)
    * G44 contains the convective acceleration term int rho_m v_m d_z v_m dz
    * the K6 drift term is a boundary term [alpha/((1-alpha) rho_m)]_{mu}^{1}
    * inlet and exit local losses are added to the pressure balance (Dokhane 2005, eq. 15):
          dP_in = K_in rho_in v^2 ,   dP_ex = K_ex rho_m(1) v_m(1)^2

Everything is nondimensional (Note 38, Appendix A). Time is measured in units of L/v0
where v0 = G/rho_f, i.e. the steady state mass flux is rho_in v = 1.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, computed_field
from scipy.integrate import solve_ivp
from scipy.optimize import OptimizeWarning, brentq, curve_fit

from heatedchannelrom.parameters import Params
from heatedchannelrom.symbolic_functions import DynamicSymbols, PhysicalStateFunctions
from heatedchannelrom.symbols import ParameterSymbols

# ---------------------------------------------------------------------------
# Nondimensional parameters
# ---------------------------------------------------------------------------


class RomParameters(BaseModel):
    """Nondimensional parameters of the ROM, parameterised directly by (N_pch, N_sub).

    Single-phase density: rho(h) = N1 - N2 h. Choose N1 = 1, N2 = 0 for the
    incompressible liquid used by Dokhane et al. (2005).
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    N_pch: float = Field(gt=0.0, description="Phase change (Zuber) number")
    N_sub: float = Field(gt=0.0, description="Subcooling number")

    N_rho: float = Field(default=0.05120, gt=0.0, description="rho_g / rho_f")
    Nr: float = Field(default=1.05397, gt=1.0, description="rho_f / (rho_f - rho_g)")
    Fr: float = Field(default=0.03333, gt=0.0, description="Froude number v0^2/(g L)")
    N_f_1phi: float = Field(default=2.8, ge=0.0, description="f_1phi L / (2 D_h)")
    N_f_2phi: float = Field(default=5.6, ge=0.0, description="f_2phi L / (2 D_h)")
    K_in: float = Field(default=6.0, ge=0.0)
    K_ex: float = Field(default=2.0, ge=0.0)
    C0: float = Field(default=1.0, gt=0.0)
    V_gj: float = Field(default=0.0, ge=0.0)

    N1: float = Field(default=1.0, description="single-phase density fit rho = N1 - N2 h")
    N2: float = Field(default=0.0, description="single-phase density fit rho = N1 - N2 h")
    h_sat: float = Field(default=0.84, description="h_f / dh_fg")

    @computed_field
    @property
    def h_inlet(self) -> float:
        # N_sub = (h_sat - h_in) / (N_rho Nr)
        return self.h_sat - self.N_sub * self.N_rho * self.Nr

    @computed_field
    @property
    def rho_inlet(self) -> float:
        return self.N1 - self.N2 * self.h_inlet

    @computed_field
    @property
    def K1(self) -> float:
        return self.N_f_1phi

    @computed_field
    @property
    def K2(self) -> float:
        return 1.0 / self.Fr

    @computed_field
    @property
    def K3(self) -> float:
        return self.N_rho * self.Nr * self.N_pch

    @computed_field
    @property
    def K4(self) -> float:
        return self.N_f_2phi

    @computed_field
    @property
    def K5(self) -> float:
        return self.K2

    @computed_field
    @property
    def K6(self) -> float:
        return self.N_rho * self.V_gj**2

    @computed_field
    @property
    def exit_quality(self) -> float:
        """Steady-state exit equilibrium quality (HEM)."""
        return self.N_rho * self.Nr * (self.N_pch - self.N_sub)

    @classmethod
    def from_params(cls, params: Params) -> RomParameters:
        """Build from the dimensional-based Params of the project (v0 taken from Params)."""
        return cls(
            N_pch=params.N_pch,
            N_sub=params.N_sub,
            N_rho=params.N_rho,
            Nr=params.Nr,
            Fr=params.Fr,
            N_f_1phi=params.N_f_1phi,
            N_f_2phi=params.N_f_2phi,
            K_in=params.K_in,
            K_ex=params.K_ex,
            C0=params.C0,
            V_gj=params.V_gj,
            N1=params.N1,
            N2=params.N2,
            h_sat=params.h_sat,
        )

    @classmethod
    def water_70bar(cls, **kwargs) -> RomParameters:
        """Note-38 single-phase density fit (water, 70 bar, default PhysicalParameters)."""
        p = Params()  # default PhysicalParameters: 70 bar water properties
        defaults = dict(N_rho=p.N_rho, Nr=p.Nr, N1=p.N1, N2=p.N2, h_sat=p.h_sat)
        defaults.update(kwargs)
        return cls(**defaults)


# Order in which parameter values are passed to the lambdified functions
_PARAM_NAMES = (
    "h_sat",
    "h_inlet",
    "N1",
    "N2",
    "rho_inlet",
    "N_pch",
    "N_rho",
    "Nr",
    "C0",
    "V_gj",
    "K1",
    "K2",
    "K3",
    "K4",
    "K5",
)

_G_NAMES_1 = ("G11", "G12", "G14", "G21", "G24")
_G_NAMES_2 = ("G31", "G32", "G33", "G34", "G41", "G42", "G43", "G44")


@dataclass(frozen=True)
class _CompiledIntegrands:
    phase1: object  # f(z, mu, v, s, *params) -> list of 5 arrays
    phase2: object  # f(z, mu, v, s, *params) -> list of 8 arrays
    boundary: object  # f(z, mu, v, s, *params) -> [alpha, rho_m, v_m]


@lru_cache(maxsize=1)
def _compile() -> _CompiledIntegrands:
    """Derive the integrands symbolically (once) and lambdify them."""
    S = DynamicSymbols.create()
    f = PhysicalStateFunctions.create()
    P = ParameterSymbols(Params).as_dict()
    for extra in ("K1", "K2", "K3", "K4", "K5"):
        P.setdefault(extra, sp.Symbol(extra))

    mu, v, s, z = sp.symbols("mu v s z")
    to_plain = {S.mu: mu, S.vinlet: v, S.s: s}

    def plain(expr):
        return sp.sympify(expr).subs(to_plain)

    h, rho, V = plain(f.h), plain(f.rho), plain(f.v)
    j, alpha, rho_m, v_m = plain(f.j), plain(f.alpha), plain(f.rho_m), plain(f.v_m)
    N1, N2 = P["N1"], P["N2"]

    phase1 = [
        rho * sp.diff(V, mu),  # G11
        rho * sp.diff(V, v),  # G12
        rho * V * sp.diff(V, z) + P["K1"] * rho * V**2 + P["K2"] * rho,  # G14
        sp.diff(h, mu) * (N1 - 2 * N2 * h),  # G21
        P["rho_inlet"] * v * sp.diff(h, z) - P["K3"],  # G24  (integrates to ... - mu K3)
    ]
    phase2 = [
        sp.diff(alpha, mu),  # G31
        sp.diff(alpha, v),  # G32
        sp.diff(alpha, s),  # G33
        (P["C0"] * j + P["V_gj"]) * sp.diff(alpha, z) - P["N_pch"] * (P["Nr"] - P["C0"] * alpha),  # G34
        rho_m * sp.diff(v_m, mu),  # G41
        rho_m * sp.diff(v_m, v),  # G42
        rho_m * sp.diff(v_m, s),  # G43
        rho_m * v_m * sp.diff(v_m, z) + P["K4"] * rho_m * v_m**2 + P["K5"] * rho_m,  # G44 (K6 term added apart)
    ]

    args = (z, mu, v, s, *(P[name] for name in _PARAM_NAMES))
    return _CompiledIntegrands(
        phase1=sp.lambdify(args, phase1, modules="numpy", cse=True),
        phase2=sp.lambdify(args, phase2, modules="numpy", cse=True),
        boundary=sp.lambdify(args, [alpha, rho_m, v_m], modules="numpy", cse=True),
    )


# ---------------------------------------------------------------------------
# The ROM
# ---------------------------------------------------------------------------


class OutOfDomain(RuntimeError):
    """Raised when the state leaves the physical domain (0 < mu < 1)."""


class HeatedChannelROM:
    """Vector field X' = F(X) = H(X)^{-1} B(X) of Note 38 for a given parameter set."""

    def __init__(self, params: RomParameters, delta_p_ext: float | None = None, n_quad: int = 24):
        self.params = params
        self._fun = _compile()
        self._pvals = tuple(getattr(params, name) for name in _PARAM_NAMES)
        self._xi, self._wi = np.polynomial.legendre.leggauss(n_quad)
        self.steady = self.steady_state()
        # External pressure drop: steady pressure drop at the operating point unless imposed
        self.delta_p_ext = self.pressure_drop(self.steady) if delta_p_ext is None else delta_p_ext

    # ---- numerical integrals -------------------------------------------------
    def _integrate(self, fun, a: float, b: float, mu: float, v: float, s: float) -> np.ndarray:
        half = 0.5 * (b - a)
        z = 0.5 * (b + a) + half * self._xi
        values = fun(z, mu, v, s, *self._pvals)
        return np.array([np.sum(np.broadcast_to(val, z.shape) * self._wi) * half for val in values])

    def G(self, X) -> dict[str, float]:
        mu, v, s = X
        g1 = self._integrate(self._fun.phase1, 0.0, mu, mu, v, s)
        g2 = self._integrate(self._fun.phase2, mu, 1.0, mu, v, s)
        G = dict(zip(_G_NAMES_1, g1)) | dict(zip(_G_NAMES_2, g2))
        if self.params.K6 > 0.0:
            a0, r0, _ = self._fun.boundary(mu, mu, v, s, *self._pvals)
            a1, r1, _ = self._fun.boundary(1.0, mu, v, s, *self._pvals)
            G["G44"] += self.params.K6 * (a1 / ((1 - a1) * r1) - a0 / ((1 - a0) * r0))
        return G

    def local_losses(self, X) -> float:
        mu, v, s = X
        _, rho_e, v_e = self._fun.boundary(1.0, mu, v, s, *self._pvals)
        return self.params.K_in * self.params.rho_inlet * v**2 + self.params.K_ex * rho_e * v_e**2

    def pressure_drop(self, X) -> float:
        """Total (frictional + gravitational + acceleration + local) pressure drop at a steady state."""
        G = self.G(X)
        return G["G14"] + G["G44"] + self.local_losses(X)

    # ---- vector field --------------------------------------------------------
    def H_B(self, X):
        G = self.G(X)
        H = np.array(
            [
                [G["G21"], 0.0, 0.0],
                [G["G31"], G["G32"], G["G33"]],
                [G["G11"] + G["G41"], G["G12"] + G["G42"], G["G43"]],
            ]
        )
        B = np.array(
            [
                -G["G24"],
                -G["G34"],
                self.delta_p_ext - G["G14"] - G["G44"] - self.local_losses(X),
            ]
        )
        return H, B

    def F(self, X) -> np.ndarray:
        if not (0.0 < X[0] < 1.0):
            raise OutOfDomain(f"mu = {X[0]:.4f} outside (0, 1)")
        H, B = self.H_B(X)
        return np.linalg.solve(H, B)

    # ---- steady state, linear stability ---------------------------------------
    def steady_state(self, mass_flux: float = 1.0) -> np.ndarray:
        """Steady state with rho_in v = mass_flux (=1: v0 is defined by G = rho_f v0)."""
        p = self.params
        v = mass_flux / p.rho_inlet
        mu = p.N_sub * mass_flux / p.N_pch
        if not (0.0 < mu < 1.0):
            raise OutOfDomain(f"No boiling in the channel at steady state (mu = {mu:.3f})")
        s_hem = p.N_rho * p.Nr * p.N_pch / mass_flux  # exact for HEM (C0 = 1, Vgj = 0)
        if p.C0 == 1.0 and p.V_gj == 0.0:
            return np.array([mu, v, s_hem])

        def g34(s):
            return self._integrate(self._fun.phase2, mu, 1.0, mu, v, s)[3]

        s = brentq(g34, 0.2 * s_hem, 5.0 * s_hem)
        return np.array([mu, v, s])

    def jacobian(self, X=None, rel_step: float = 1e-6) -> np.ndarray:
        X = self.steady if X is None else np.asarray(X, dtype=float)
        J = np.empty((3, 3))
        for k in range(3):
            dx = rel_step * max(abs(X[k]), 1e-3)
            Xp, Xm = X.copy(), X.copy()
            Xp[k] += dx
            Xm[k] -= dx
            J[:, k] = (self.F(Xp) - self.F(Xm)) / (2 * dx)
        return J

    def eigenvalues(self) -> np.ndarray:
        lam = np.linalg.eigvals(self.jacobian())
        return lam[np.argsort(-lam.real)]

    # ---- time integration ------------------------------------------------------
    def simulate(self, t_end: float, perturbation=(0.0, 0.01, 0.0), X0=None, n_out: int = 4000, **kw):
        """Integrate from the steady state with a relative perturbation (dmu, dv, ds)."""
        X0 = self.steady * (1.0 + np.asarray(perturbation)) if X0 is None else np.asarray(X0)

        def rhs(t, X):
            return self.F(X)

        def leaves_domain(t, X):
            return min(X[0] - 0.02, 0.98 - X[0], X[1] - 1e-3)

        leaves_domain.terminal = True
        options = dict(method="DOP853", rtol=1e-8, atol=1e-10, dense_output=False)
        options.update(kw)
        return solve_ivp(
            rhs, (0.0, t_end), X0, t_eval=np.linspace(0.0, t_end, n_out), events=leaves_domain, **options
        )


# ---------------------------------------------------------------------------
# Ruspini (2013, Sec. 6.3.1) damping fit:  f(t) = A exp(-alpha t) sin(beta t + gamma) + B
# ---------------------------------------------------------------------------


def ruspini_fit(t: np.ndarray, y: np.ndarray, alpha0: float = 0.0, beta0: float | None = None):
    """Fit y(t) = A e^{-alpha t} sin(beta t + gamma) + B. Returns (alpha, beta, popt)."""

    def model(t, A, alpha, beta, gamma, B):
        return A * np.exp(-alpha * t) * np.sin(beta * t + gamma) + B

    B0 = y[-len(y) // 4 :].mean() if alpha0 > 0 else y[0]
    if beta0 is None:  # crude frequency guess from zero crossings
        crossings = np.where(np.diff(np.sign(y - y.mean())))[0]
        beta0 = np.pi * max(len(crossings) - 1, 1) / (t[crossings[-1]] - t[crossings[0]]) if len(crossings) > 2 else 1
    A0 = 0.5 * (y.max() - y.min())
    best = None
    for gamma0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                popt, _ = curve_fit(model, t, y, p0=[A0, alpha0, beta0, gamma0, B0], maxfev=20000)
        except RuntimeError:
            continue
        res = np.sum((model(t, *popt) - y) ** 2)
        if best is None or res < best[0]:
            best = (res, popt)
    if best is None:
        return np.nan, np.nan, None
    popt = best[1]
    return popt[1], abs(popt[2]), popt


def simulate_and_fit(rom: HeatedChannelROM, n_periods: float = 6.0, perturbation=(0.0, 0.01, 0.0)) -> dict:
    """Ruspini-style numerical stability measure for one operating point.

    The inlet velocity is integrated from a perturbed steady state; the fast, non-oscillating
    transient is skipped and v_in(t) is fitted over ~n_periods oscillation periods.
    """
    lam = rom.eigenvalues()
    lam_osc = next((lam_k for lam_k in lam if lam_k.imag > 1e-8), lam[0])
    fast = min(abs(lam_k.real) for lam_k in lam if lam_k is not lam_osc and lam_k.imag >= 0) if len(lam) > 2 else 1.0
    period = 2 * np.pi / lam_osc.imag if lam_osc.imag > 0 else 10.0
    t_skip = min(3.0 / max(fast, 1e-3), 0.5 * period)
    t_end = t_skip + n_periods * period
    sol = rom.simulate(t_end, perturbation=perturbation, n_out=3000)
    window = sol.t >= t_skip
    t, y = sol.t[window], sol.y[1][window]
    alpha, beta, popt = ruspini_fit(t - t_skip, y, alpha0=-lam_osc.real, beta0=max(lam_osc.imag, 1e-3))
    return dict(
        alpha_fit=alpha,
        beta_fit=beta,
        alpha_lin=-lam[0].real,
        beta_lin=lam_osc.imag,
        left_domain=sol.status == 1,
        t=sol.t,
        y=sol.y,
        popt=popt,
        t_skip=t_skip,
    )
