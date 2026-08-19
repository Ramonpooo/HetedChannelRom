from heatedchannelrom.parameters import Params
from heatedchannelrom.symbolic_functions import DynamicSymbols, Physical_state_functions
from heatedchannelrom.symbols import ParameterSymbols

p = ParameterSymbols(Params) # Problem physical constants
s = DynamicSymbols.create()
f = Physical_state_functions.create()

