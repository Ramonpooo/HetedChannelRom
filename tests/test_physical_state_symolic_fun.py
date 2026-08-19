import sympy as sp

from heatedchannelrom.symbolic_functions import PhysicalStateFunctions


def test_physical_state_symbolic():
    f = PhysicalStateFunctions.create()
    assert isinstance(f.h, sp.Expr)
