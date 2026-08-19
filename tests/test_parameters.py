from heatedchannelrom.parameters import Params

default = Params()

print(default.model_dump())


def test_default_params():
    default_test_parameters = Params()
    N_rho = default_test_parameters.N_rho
    assert N_rho == 0.05120
