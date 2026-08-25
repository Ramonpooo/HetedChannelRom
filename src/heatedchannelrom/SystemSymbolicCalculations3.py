### Imports ###
import sympy as sp
from sympy.solvers.solveset import NonlinearError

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
Fr = p.Fr
Nf_1phi = p.Nf_1phi
Nf_2phi = p.Nf_2phi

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
rho_m = f.rho_m
v_m = f.v_m

### 1.Defining basic governing equations ###

m1 = dvinlet_dt + 1 / Fr + Nf_1phi * vinlet**2
m2 = rho_m * (1 / Fr + sp.diff(v_m, s.t) + v_m * sp.diff(v_m, s.z) + Nf_2phi * v_m**2) + N_rho * sp.diff(
    alpha / (1 - alpha) * (V_gj + (C0 - 1) * j) / rho_m, s.z
)


D_s1, D_s2, D_mu, D_v, D_npch = sp.symbols("D_s1 D_s2 D_mu D_v D_npch")  # Replacing functions by simbols to manipulate

derivative_substitutions = {
    ds1_dt: D_s1,
    ds2_dt: D_s2,
    dmu_dt: D_mu,
    dvinlet_dt: D_v,
    dnpch_dt: D_npch,
}


derivative_variables = [
    D_s1,
    D_s2,
    D_mu,
    D_v,
    D_npch,
]

eq_m2_aux = m2.xreplace(derivative_substitutions)


try:
    M_m2, b_m2 = sp.linear_eq_to_matrix(
        [eq_m2_aux],
        derivative_variables,
    )

except NonlinearError as exc:
    print("m2 no es lineal respecto a las derivadas temporales.")
    print(exc)

else:
    print("m2 es lineal respecto a las derivadas temporales.")
    print("M_m2 =")
    sp.pprint(M_m2)

    print("\nb_m2 =")
    sp.pprint(b_m2)

    # Verificación exacta sin expandir globalmente
    D = sp.Matrix(derivative_variables)
    reconstructed = (M_m2 * D - b_m2)[0]

    difference = sp.factor_terms(reconstructed - eq_m2_aux)

    print("\nReconstrucción correcta:", difference == 0)
