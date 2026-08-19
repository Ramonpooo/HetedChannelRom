import sympy as sp

from heatedchannelrom.symbolic_functions import physical_state_functions


def test_physical_state_symbolic():
    f = physical_state_functions.create()
    assert isinstance(f.h, sp.Expr)
