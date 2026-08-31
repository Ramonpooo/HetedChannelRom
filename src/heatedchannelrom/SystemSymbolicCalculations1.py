### Imports ###
import sympy as sp
import numpy as np
from scipy import integrate

from heatedchannelrom.parameters import Params
from heatedchannelrom.symbolic_functions import DynamicSymbols, PhysicalStateFunctions
from heatedchannelrom.symbols import ParameterSymbols

### 0. Defining symolic objects from the problem's deinition clases

p = ParameterSymbols(Params)  # Problem physical constants
S = DynamicSymbols.create()  # Dynamical system unknowns (functions of time) X(t)= (a1(t),a2(t),s1(t)s1(t),vinlet(t))
f = PhysicalStateFunctions.create()  # Physical two variable functions ,denssity enthalpy etc..

# Defining time space symbolic variables

t = S.t
z = S.z

# Symbolic parameters:

N_rho = p.N_rho
Nr = p.Nr
C0 = p.C0
V_gj = p.V_gj

# Symbolic dynamic variables

mu = S.mu
vinlet = S.vinlet
s = S.s

dmu_dt = sp.diff(mu, t)
ds_dt = sp.diff(s, t)
dvinlet_dt = sp.diff(vinlet, t)

# Symbolic functions

h = f.h
rho = f.rho
v = f.v
x = f.x
j = f.j
alpha = f.alpha
rho_m = f.rho_m
v_m = f.v_m

# Partials V

D1V = sp.diff(v, mu)
D2V = sp.diff(v, vinlet)
D3V = sp.diff(v, s)
D4V = sp.diff(v, z)


# Partials R

D1R = sp.diff(rho, mu)
D2R = sp.diff(rho, vinlet)
D3R = sp.diff(rho, s)
D4R = sp.diff(rho, z)

# Partials H

D1H = sp.diff(h, mu)
D2H = sp.diff(h, vinlet)
D3H = sp.diff(h, s)
D4H = sp.diff(h, z)

# Partials A

D1A = sp.diff(alpha, mu)
D2A = sp.diff(alpha, vinlet)
D3A = sp.diff(alpha, s)
D4A = sp.diff(alpha, z)

# Partials Rm

D1Rm = sp.diff(rho_m, mu)
D2Rm = sp.diff(rho_m, vinlet)
D3Rm = sp.diff(rho_m, s)
D4Rm = sp.diff(rho_m, z)

# Partials Vm

D1Vm = sp.diff(v_m, mu)
D2Vm = sp.diff(v_m, vinlet)
D3Vm = sp.diff(v_m, s)
D4Vm = sp.diff(v_m, z)

print(D1Rm.free_symbols)
print(D1Rm.atoms(sp.Function))

### Probando lambdfy

numerical_params = Params()

G41_pre = rho_m * D1Vm

# Substitution of numerical parameters

substitutions = {
    symbol: getattr(numerical_params, symbol.name)
    for symbol in G41_pre.free_symbols
    if hasattr(numerical_params, symbol.name)
}

G_sub = G41_pre.subs(substitutions)

arguments = (z, mu, vinlet, s)

G_num = sp.lambdify(arguments, G_sub, modules="numpy")

value = G_num(
    0.8,  # z
    0.4,  # mu(t)
    1.2,  # vinlet(t)
    0.7,  # s(t)
)

print(value)


# Integratting G numerically
def G_41_numeric(mu, v, s):
    def G_41_z(z):
        return G_num(z, mu, v, s)

    x = np.linspace(0.4, 1.0, 1000)
    y = G_41_z(x)
    trap_result = integrate.trapezoid(y, x)
    return trap_result


print(G_41_numeric(0.4, 1.2, 0.7))
