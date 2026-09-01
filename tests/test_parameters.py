from heatedchannelrom.parameters import Params
from heatedchannelrom.physical_parameters import PhysicalParameters

default = Params()

print(default.model_dump())


def test_default_params():
    default_adimentional_parameters = Params()
    default_physical_parameters = PhysicalParameters()
    N_rho = default_adimentional_parameters.N_rho
    assert N_rho == default_physical_parameters.rho_g / default_physical_parameters.rho_f
