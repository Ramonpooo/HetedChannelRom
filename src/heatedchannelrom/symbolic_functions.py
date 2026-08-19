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

    @classmethod
    def create(cls) -> "DynamicSymbols":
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
        )


@dataclass(frozen=True)
class physical_state_functions:
    """This clas contains the symbolic functions representing the physical state of
    the system, namely, h(t,z) the enthalpy [], The volumetric Flow j(t,z),x(t,z) the equilibrium quality
    alpha(t,z) the void fraction rho_m(t,z) the mass density of the mixture[], v_m(t,z) the velocity
    of the mixture
    """

    h: sp.Expr
    x: sp.Expr
    alpha: sp.Expr
    rho_m: sp.Expr
    v_m: sp.Expr

    @classmethod
    def create(cls) -> "physical_state_functions":
        S = DynamicSymbols.create()
        P = ParameterSymbols(Params)
        return cls(
            h=P.h_inlet + S.a1 * S.z + S.a2 * S.z**2,
            x=P.N_rho * P.Nr * (S.s1 * (S.z - S.mu) + S.s2 * (S.z - S.mu) ** 2),
            alpha=S.z,
            rho_m=S.z,
            v_m=S.z,
        )
