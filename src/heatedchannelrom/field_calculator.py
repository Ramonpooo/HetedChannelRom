### Imports ###
import sympy as sp
import numpy as np
from scipy import integrate

from heatedchannelrom.parameters import Params
from heatedchannelrom.symbolic_functions import DynamicSymbols, PhysicalStateFunctions
from heatedchannelrom.symbols import ParameterSymbols
from heatedchannelrom.physical_parameters import PhysicalParameters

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

# Adimentional sytem constants

K1 = p.K1
K2 = p.K2
K3 = p.K3
K4 = p.K4
K5 = p.K5
K6 = p.K6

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

physical_parameters = PhysicalParameters(L_ch=1000.0, v_0=10.0, h_inlet=1000000.0, q_wall=10000, rho_inlet=1000.0)
numerical_params = Params(dimensional=physical_parameters)
arguments = (z, mu, vinlet, s)

# Integrands in phase 1: z in [0, mu]
phase1_integrands = {
    "G11": rho * D1V,
    "G12": rho * D2V,
    "G13": 0.0,
    "G14": rho * v * D4V + K1 * rho * v**2 + K2 * rho,
    "G21": D1H * (p.N1 - 2 * p.N2 * h),
}

# Integrands in phase 2: z in [mu, 1]
phase2_integrands = {
    "G31": D1A,
    "G32": D2A,
    "G33": D3A,
    "G41": rho_m * D1Vm,
    "G42": rho_m * D2Vm,
    "G43": rho_m * D3Vm,
}


def make_G(expr, phase):
    expr = sp.sympify(expr)
    # Replace physical parameters by numerical values
    substitutions = {
        symbol: getattr(numerical_params, symbol.name)
        for symbol in expr.free_symbols
        if hasattr(numerical_params, symbol.name)
    }

    bad = {k: v for k, v in substitutions.items() if v is None}
    print("bad substitutions =", bad)

    expr = expr.subs(substitutions)
    integrand = sp.lambdify(arguments, expr, "numpy")

    # Return the callable integral Gij(mu, v, s)
    def G(mu_value, v_value, s_value):
        a, b = (0.0, mu_value) if phase == 1 else (mu_value, 1.0)

        return integrate.quad(
            lambda z_value: integrand(
                z_value,
                mu_value,
                v_value,
                s_value,
            ),
            a,
            b,
        )[0]

    return G


G_numeric = {}

for name, expr in phase1_integrands.items():
    G_numeric[name] = make_G(expr, phase=1)

for name, expr in phase2_integrands.items():
    G_numeric[name] = make_G(expr, phase=2)

G11 = G_numeric["G11"]
G12 = G_numeric["G12"]
G21 = G_numeric["G21"]

G31 = G_numeric["G31"]
G32 = G_numeric["G32"]
G33 = G_numeric["G33"]

G41 = G_numeric["G41"]
G42 = G_numeric["G42"]
G43 = G_numeric["G43"]

print(G41(0.4, 1.2, 0.7))
