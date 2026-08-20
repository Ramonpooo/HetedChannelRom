import sympy as sp

from heatedchannelrom.symbolic_functions import PhysicalStateFunctions, DynamicSymbols
from heatedchannelrom.symbols import ParameterSymbols
from heatedchannelrom.parameters import Params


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

    alpha_articel = (x * j * Nr) / ((x + N_rho * Nr) * (C0 * j + V_gj))
    alpha_decomposed = f.alpha

    assert sp.simplify(alpha_articel - alpha_decomposed) == 0
