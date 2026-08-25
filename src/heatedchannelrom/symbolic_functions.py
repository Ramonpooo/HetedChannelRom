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

    a1: sp.Expr
    a2: sp.Expr
    s1: sp.Expr
    s2: sp.Expr
    vinlet: sp.Expr
    mu: sp.Expr
    N_pch_1phi: sp.Expr
    N_pch_2phi: sp.Expr

    @classmethod
    def create(cls) -> DynamicSymbols:
        t, z = sp.symbols("t z")

        return cls(
            t=t,
            z=z,
            a1=sp.Function("a1")(t),
            a2=sp.Function("a2")(t),
            s1=sp.Function("s1")(t),
            s2=sp.Function("s2")(t),
            vinlet=sp.Function("vinlet")(t),
            mu=sp.Function("mu")(t),
            N_pch_1phi=sp.Function("N_pch_1phi")(t),
            N_pch_2phi=sp.Function("N_pch_2phi")(t),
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
    j: sp.Expr
    x: sp.Expr
    alpha: sp.Expr
    G: sp.Expr
    rho_m: sp.Expr
    v_m: sp.Expr

    @classmethod
    def create(cls) -> PhysicalStateFunctions:
        S = DynamicSymbols.create()
        P = ParameterSymbols(Params)

        h = P.h_inlet + S.a1 * S.z + S.a2 * S.z**2

        x = P.N_rho * P.Nr * (S.s1 * (S.z - S.mu) + S.s2 * (S.z - S.mu) ** 2)

        j = S.vinlet + S.N_pch_2phi * (S.z - S.mu)

        alpha_homo = (x * P.Nr) / (x + P.N_rho * P.Nr)  # Formula after (11)
        alpha_corr = (x * P.Nr) / ((x + P.N_rho * P.Nr) * (P.C0 * j + P.V_gj))

        alpha = (1 / P.C0) * (alpha_homo - P.V_gj * alpha_corr)

        G = (j * P.N_rho * P.Nr) / (x + P.N_rho * P.Nr)

        rho_m = 1 - alpha / P.Nr

        v_m = j + (P.V_gj + (P.C0 - 1) * j) * (1 - 1 / rho_m)

        return cls(
            h=h,
            x=x,
            j=j,
            G=G,
            alpha=alpha,
            rho_m=rho_m,
            v_m=v_m,
        )
