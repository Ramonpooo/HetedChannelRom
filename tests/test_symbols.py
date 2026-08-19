import sympy as sp

from heatedchannelrom.parameters import Params
from heatedchannelrom.symbols import ParameterSymbols


def test_parameter_symbols():
    P = ParameterSymbols(Params)

    assert isinstance(P.C0, sp.Symbol)
    assert isinstance(P.Fr, sp.Symbol)
