from dataclasses import dataclass

import sympy as sp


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
