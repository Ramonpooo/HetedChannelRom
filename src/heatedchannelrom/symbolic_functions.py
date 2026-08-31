from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from heatedchannelrom.parameters import Params
from heatedchannelrom.symbols import ParameterSymbols


@dataclass(frozen=True)
class DynamicSymbols:
    """Symbolic variables and already-applied dynamic functions."""

    t: sp.Symbol
    z: sp.Symbol

    a: sp.Expr
    s: sp.Expr
    vinlet: sp.Expr
    mu: sp.Expr

    @classmethod
    def create(cls) -> DynamicSymbols:
        t, z = sp.symbols("t z")

        return cls(
            t=t,
            z=z,
            a=sp.Function("s")(t),
            s=sp.Function("s")(t),
            vinlet=sp.Function("vinlet")(t),
            mu=sp.Function("mu")(t),
        )


@dataclass(frozen=True)
class PhysicalStateFunctions:
    """Symbolic physical state functions of the heated-channel ROM.

    Contains:
    h(t, z): enthalpy
    j(t, z): volumetric flux
    x(t, z): equilibrium quality
    alpha(t, z): void fraction
    rho_m(t, z): mixture density
    v_m(t, z): mixture velocity
    """

    h: sp.Expr
    rho: sp.Expr
    v: sp.Expr
    x: sp.Expr
    j: sp.Expr
    alpha: sp.Expr
    rho_m: sp.Expr
    v_m: sp.Expr

    @classmethod
    def create(cls) -> PhysicalStateFunctions:
        S = DynamicSymbols.create()
        P = ParameterSymbols(Params)

        h = (P.h_sat - P.h_inlet) * S.z / S.mu + P.h_inlet

        rho = P.N1 - P.N2 * h

        v = P.rho_inlet * S.vinlet / rho

        x = S.s * (S.z - S.mu)

        j = P.rho_inlet * S.vinlet + P.N_pch * (S.z - S.mu)

        alpha = j / (P.C0 * j + P.V_gj) * x * P.Nr / (x + P.N_rho * P.Nr)

        rho_m = 1 - alpha / P.Nr

        v_m = j + (P.V_gj + (P.C0 - 1) * j) * (1 - 1 / rho_m)

        return cls(
            h=h,
            rho=rho,
            v=v,
            x=x,
            j=j,
            alpha=alpha,
            rho_m=rho_m,
            v_m=v_m,
        )
