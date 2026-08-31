import sympy as sp

from heatedchannelrom.parameters import Params
from heatedchannelrom.symbolic_functions import DynamicSymbols, PhysicalStateFunctions
from heatedchannelrom.symbols import ParameterSymbols


def test_physical_state_symbolic():
    f = PhysicalStateFunctions.create()
    assert isinstance(f.h, sp.Expr)


def test_alpha_decomposition():
    p = ParameterSymbols(Params)  # Problem physical constants
    s = DynamicSymbols.create()
    f = PhysicalStateFunctions.create()

    x = f.x
    j = f.j
    Nr = p.Nr
    N_rho = p.N_rho
    C0 = p.C0
    V_gj = p.V_gj

    alpha_article = (x * j * Nr) / ((x + N_rho * Nr) * (C0 * j + V_gj))
    alpha_decomposed = f.alpha

    assert sp.simplify(alpha_article - alpha_decomposed) == 0


def test_partial_derivatives():
    p = ParameterSymbols(Params)
    s = DynamicSymbols.create()
    f = PhysicalStateFunctions.create()
    v = f.v
    h = f.h
    V_ds = sp.diff(v, s.s)
    H_ds = sp.diff(h, s.s)
    assert sp.simplify(V_ds) == 0 & sp.simplify(H_ds) == 0
