from heatedchannelrom.parameters import Params
from heatedchannelrom.symbolic_functions import DynamicSymbols, PhysicalStateFunctions
from heatedchannelrom.symbols import ParameterSymbols

p = ParameterSymbols(Params) # Problem physical constants
s = DynamicSymbols.create()
f = PhysicalStateFunctions.create()


