from heatedchannelrom.field_function_creator import F_creator
from heatedchannelrom.specific_physical_parameters_settings import (
    heated_channel_3a,
    heated_channel_3b,
    heated_channel_3c,
    heated_channel_3d,
    heated_channel_3e,
    heated_channel_3f,
)
from heatedchannelrom.parameters import Params

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Physical parameters for situation (a)

physical_params_3a = heated_channel_3a

# Calculatting initial state

adimentional_params = Params(dimensional=physical_params_3a)

N_sub = adimentional_params.N_sub
N_pch = adimentional_params.N_pch
N_rho = adimentional_params.N_rho
Nr = adimentional_params.Nr

rho_inlet = adimentional_params.rho_inlet

N_sub_expected = 4.0
N_pch_expected = 6.6941

Delta_P_ext = adimentional_params.delta_p_ext

print(f"N_sub is {N_sub} ans should be {N_sub_expected}")
print(f"N_pch is {N_pch} ans should be {N_pch_expected}")
print(f"DeltaP_ext is {Delta_P_ext}")
# Setting initial conditions

v_start = 1.0
v_pert = v_start + 0.001

mu_init = N_sub * rho_inlet * v_start / N_pch

s_init = N_rho * Nr * N_pch / (rho_inlet * v_start)

# Vector feild

Fa = F_creator(physical_params_3a)


# Adaptación de F al formato requerido por solve_ivp
def ode_system(t, state):
    x, y, z = state
    return Fa(x, y, z)


# Condición inicial previamente calculada
initial_state = np.array(
    [
        mu_init,  # x(0)
        v_pert,  # y(0)
        s_init,  # z(0)
    ]
)


# Intervalo temporal
t_start = 0.0
t_end = 1.0

t_eval = np.linspace(t_start, t_end, 2000)


# Integración de las EDO
solution = solve_ivp(
    fun=ode_system,
    t_span=(t_start, t_end),
    y0=initial_state,
    t_eval=t_eval,
    method="RK45",
)


# Segunda componente de la trayectoria
time = solution.t
second_component = solution.y[1]


# Gráfica de y(t)
plt.plot(time, second_component)

plt.xlabel("Time")
plt.ylabel("v_inlet(t)")
plt.title("Evolution of inlet velocity")
plt.grid(True)

plt.show()
