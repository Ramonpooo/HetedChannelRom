### Imports ###
import numpy as np
import sympy as sp

from heatedchannelrom.parameters import Params
from heatedchannelrom.symbolic_functions import DynamicSymbols, PhysicalStateFunctions
from heatedchannelrom.symbols import ParameterSymbols

### 0. Defining symolic objects from the problem's deinition clases

p = ParameterSymbols(Params)  # Problem physical constants
s = DynamicSymbols.create()  # Dynamical system unknowns (functions of time) X(t)= (a1(t),a2(t),s1(t)s1(t),vinlet(t))
f = PhysicalStateFunctions.create()  # Physical two variable functions ,denssity enthalpy etc..

# Defining time space symbolic variables

t = s.t
z = s.z

# Symbolic parameters:

N_rho = p.N_rho
Nr = p.Nr
C0 = p.C0
V_gj = p.V_gj

# Symbolic dynamic variables

a1 = s.a1
a2 = s.a2
s1 = s.s1
s2 = s.s2
vinlet = s.vinlet

da1_dt = sp.diff(a1, s.t)
da2_dt = sp.diff(a2, s.t)
ds1_dt = sp.diff(s1, s.t)
ds2_dt = sp.diff(s2, s.t)
dvinlet_dt = sp.diff(vinlet, s.t)

mu = s.mu
N_pch_1phi = s.N_pch_1phi
N_pch_2phi = s.N_pch_2phi

dmu_dt = sp.diff(mu, s.t)
dnpch_dt = sp.diff(N_pch_2phi, s.t)

# Symbolic functions

h = f.h
alpha = f.alpha
j = f.j

### 1.Defining basic governing equations ###

eq1 = sp.diff(h, t) + vinlet * sp.diff(h, z) - N_rho * Nr * N_pch_1phi  # Conservation of energy in the 1 phase
eq2 = sp.diff(alpha, t) + (C0 * j + V_gj) * sp.diff(alpha, z)

# First will verfy if the eq2 term is a polynomial of degrée one on the variables s1', s2', mu', vinlet'm Npch'

D_s1, D_s2, D_mu, D_v, D_npch = sp.symbols("D_s1 D_s2 D_mu D_v D_npch")  # Replacing functions by simbols to manipulate

derivative_substitutions = {
    ds1_dt: D_s1,
    ds2_dt: D_s2,
    dmu_dt: D_mu,
    dvinlet_dt: D_v,
    dnpch_dt: D_npch,
}


eq2_aux = eq2.xreplace(derivative_substitutions)
eq2_aux = sp.expand(eq2_aux)

derivative_variables = [
    D_s1,
    D_s2,
    D_mu,
    D_v,
    D_npch,
]

variable_names = ", ".join(str(variable) for variable in derivative_variables)


polynomial_derivatives = sp.Poly(
    eq2_aux,
    derivative_variables,
    domain="EX",
)

print(f"The polinomial on the variables({variable_names}) is of degree:{polynomial_derivatives.total_degree()}")

for variable in derivative_variables:
    print(
        f"Degree in {variable}:",
        polynomial_derivatives.degree(variable),
    )

# printing selected coeficients

selected_variable = D_s1
coef_s1_eq2_w1 = polynomial_derivatives.coeff_monomial(selected_variable)

print(f"\nCoefficient of {selected_variable}:")
sp.pprint(coef_s1_eq2_w1)

### 2. Symbolic integration ###

# Energy balance equation in the 1phase

Int11 = sp.integrate(eq1, (z, 0, mu))  # Integrating eq1 against constant function 1 (weighted residual procedure)
Int12 = sp.integrate(z * eq1, (z, 0, mu))  # Integrating eq1 against constant function z (weighted residual procedure)

# Drift flux equations in the 2phase

Int21 = sp.Integral(eq2, (z, mu, 1))
Int22 = sp.Integral(z * eq2, (z, mu, 1))

# Verifing the structure of the integrand (linearity with respect to a1', a2', mu', vinlet'm Npch'


### Finfing the dinamic variables derivative X'(t) int terms of X(t)  ###

dX1 = sp.solve(
    [
        sp.Eq(Int11, 0),
        sp.Eq(Int12, 0),
    ],
    [
        da1_dt,
        da2_dt,
    ],
    dict=True,
    simplify=True,
)
