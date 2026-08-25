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

eq2 = sp.diff(alpha, t) + (C0 * j + V_gj) * sp.diff(alpha, z) - N_pch_2phi * (Nr - C0 * alpha)

### 2. First will verfy if the eq2 term is a polynomial of degrée one on the variables s1', s2', mu', vinlet'm Npch'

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


### 3. Wheited residuals and solving s1' and s2' in terms of the rest of the variables


coefficient_D_s1 = polynomial_derivatives.coeff_monomial(D_s1)
coefficient_D_s2 = polynomial_derivatives.coeff_monomial(D_s2)
coefficient_D_mu = polynomial_derivatives.coeff_monomial(D_mu)
coefficient_D_v = polynomial_derivatives.coeff_monomial(D_v)
coefficient_D_npch = polynomial_derivatives.coeff_monomial(D_npch)

independent_term = polynomial_derivatives.coeff_monomial(1)

A11 = sp.Integral(
    coefficient_D_s1,
    (z, mu, 1),
)

A12 = sp.Integral(
    coefficient_D_s2,
    (z, mu, 1),
)

A21 = sp.Integral(
    z * coefficient_D_s1,
    (z, mu, 1),
)

A22 = sp.Integral(
    z * coefficient_D_s2,
    (z, mu, 1),
)

A = sp.Matrix(
    [
        [A11, A12],
        [A21, A22],
    ]
)

B1 = (
    sp.Integral(coefficient_D_mu, (z, mu, 1)) * dmu_dt
    + sp.Integral(coefficient_D_v, (z, mu, 1)) * dvinlet_dt
    + sp.Integral(coefficient_D_npch, (z, mu, 1)) * dnpch_dt
    + sp.Integral(independent_term, (z, mu, 1))
)

B2 = (
    sp.Integral(z * coefficient_D_mu, (z, mu, 1)) * dmu_dt
    + sp.Integral(z * coefficient_D_v, (z, mu, 1)) * dvinlet_dt
    + sp.Integral(z * coefficient_D_npch, (z, mu, 1)) * dnpch_dt
    + sp.Integral(z * independent_term, (z, mu, 1))
)

B = sp.Matrix([B1, B2])

det_A = A11 * A22 - A12 * A21

ds1_expr = (A12 * B[1] - A22 * B[0]) / det_A

ds2_expr = (A21 * B[0] - A11 * B[1]) / det_A
