import pytest
from heatedchannelrom.physical_parameters import PhysicalParameters
from heatedchannelrom.parameters import Params


def test_default_Physical_parameters():
    default_physical = PhysicalParameters()
    adimentional_parameters = Params()
    assert adimentional_parameters.N_rho == default_physical.rho_g / default_physical.rho_f


def test_default_physical_parameters_2():
    default_physical = PhysicalParameters()
    adimensional_parameters = Params()

    # Dimensional derived quantities.
    expected_delta_rho = default_physical.rho_f - default_physical.rho_g
    expected_delta_h_fg = default_physical.h_g - default_physical.h_f

    assert default_physical.delta_rho == pytest.approx(expected_delta_rho)
    assert default_physical.delta_h_fg == pytest.approx(expected_delta_h_fg)

    # Density parameters.
    assert adimensional_parameters.N_rho == pytest.approx(default_physical.rho_g / default_physical.rho_f)

    assert adimensional_parameters.Nr == pytest.approx(default_physical.rho_f / expected_delta_rho)

    # Internal consistency between N_rho and Nr.
    assert adimensional_parameters.Nr == pytest.approx(1.0 / (1.0 - adimensional_parameters.N_rho))

    # Drift-flux distribution parameter.
    assert adimensional_parameters.C0 == pytest.approx(default_physical.C0)

    # Property-fit coefficients.
    assert adimensional_parameters.N1 == pytest.approx(default_physical.N1_dimensional / default_physical.rho_f)

    assert adimensional_parameters.N2 == pytest.approx(
        default_physical.N2_dimensional * expected_delta_h_fg / default_physical.rho_f
    )

    # Saturation enthalpy.
    assert adimensional_parameters.h_sat == pytest.approx(default_physical.h_f / expected_delta_h_fg)

    # Local-loss coefficients are already nondimensional.
    assert adimensional_parameters.K_in == pytest.approx(default_physical.K_in)

    assert adimensional_parameters.K_ex == pytest.approx(default_physical.K_ex)

    # Quantities that cannot be calculated without v_0 or other
    # optional physical inputs must remain undefined.
    assert adimensional_parameters.Fr is None
    assert adimensional_parameters.V_gj is None
    assert adimensional_parameters.N_pch is None
    assert adimensional_parameters.h_inlet is None
    assert adimensional_parameters.rho_inlet is None
    assert adimensional_parameters.delta_p_ext is None


def test_personalised_physical_parameters():
    personalised_physical_parameters = PhysicalParameters(L_ch=10.0, v_0=10.0, h_inlet=1000000, q_wall=10000)
    nondimentional = Params(dimensional=personalised_physical_parameters)
    q = personalised_physical_parameters.q_wall
    Delta_rho = personalised_physical_parameters.delta_rho
    D_h = personalised_physical_parameters.D_h
    Delta_h_fg = personalised_physical_parameters.delta_h_fg
    L = personalised_physical_parameters.L_ch
    v0 = personalised_physical_parameters.v_0
    rho_g = personalised_physical_parameters.rho_g
    rho_f = personalised_physical_parameters.rho_f
    expected_Npch = (4.0 * q * Delta_rho * L) / (Delta_h_fg * v0 * rho_g * rho_f * D_h)
    assert nondimentional.N_pch == pytest.approx(expected_Npch)
