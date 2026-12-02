### Imports ###
import time

import numpy as np
import sympy as sp
from scipy import integrate

from heatedchannelrom.parameters import Params
from heatedchannelrom.physical_parameters import PhysicalParameters
from heatedchannelrom.symbolic_functions import (
    DynamicSymbols,
    PhysicalStateFunctions,
)
from heatedchannelrom.symbols import ParameterSymbols


def F_creator(physical_parameters):
    ### 0. Defining symbolic objects from the problem's definition classes

    p = ParameterSymbols(Params)  # Problem physical constants
    S = DynamicSymbols.create()
    # Dynamical system unknowns:
    # X(t) = (mu(t), vinlet(t), s(t))

    f = PhysicalStateFunctions.create()
    # Physical functions: density, enthalpy, velocity, etc.

    # Defining time-space symbolic variables

    z = S.z

    # Symbolic constants (parameters)
    N_rho = p.N_rho
    Nr = p.Nr
    N_pch = p.N_pch
    C0 = p.C0
    V_gj = p.V_gj
    rho_inlet = p.rho_inlet

    # Adimensional system constants
    K1 = p.K1
    K2 = p.K2
    K4 = p.K4
    K5 = p.K5
    K6 = p.K6

    # Symbolic dynamic variables
    mu = S.mu
    vinlet = S.vinlet
    s = S.s

    # Symbolic functions
    h = f.h
    rho = f.rho
    v = f.v
    j = f.j
    alpha = f.alpha
    rho_m = f.rho_m
    v_m = f.v_m

    # Partials V
    D1V = sp.diff(v, mu)
    D2V = sp.diff(v, vinlet)
    D4V = sp.diff(v, z)

    # Partials H
    D1H = sp.diff(h, mu)
    D4H = sp.diff(h, z)

    # Partials A
    D1A = sp.diff(alpha, mu)
    D2A = sp.diff(alpha, vinlet)
    D3A = sp.diff(alpha, s)
    D4A = sp.diff(alpha, z)

    # Partials Vm
    D1Vm = sp.diff(v_m, mu)
    D2Vm = sp.diff(v_m, vinlet)
    D3Vm = sp.diff(v_m, s)

    ### Testing lambdify

    # Creating adimensional parameters from physical parameter object

    numerical_params = Params(dimensional=physical_parameters)
    arguments = (z, mu, vinlet, s)

    # Defining Delta p ext from numerical parameters
    Delta_p_ext = numerical_params.delta_p_ext

    # Integrands in phase 1: z in [0, mu]
    phase1_integrands = {
        "G11": rho * D1V,
        "G12": rho * D2V,
        "G13": 0.0,
        "G14": rho * v * D4V + K1 * rho * v**2 + K2 * rho,
        "G21": D1H * (p.N1 - 2 * p.N2 * h),
        "G22": 0.0,
        "G23": 0.0,
        "G24": rho_inlet * vinlet * D4H - N_rho * Nr * N_pch,  # integrates to ... - mu*K3 (was mu^2*K3)
    }

    # Integrands in phase 2: z in [mu, 1]
    phase2_integrands = {
        "G31": D1A,
        "G32": D2A,
        "G33": D3A,
        "G34": ((C0 * j + V_gj) * D4A - N_pch * (Nr - C0 * alpha)),  # source term moved to LHS: minus sign
        "G41": rho_m * D1Vm,
        "G42": rho_m * D2Vm,
        "G43": rho_m * D3Vm,
        "G44": (rho_m * v_m * sp.diff(v_m, z) + K4 * rho_m * v_m**2 + K5 * rho_m),  # + acceleration term;
        # K6 term is a boundary term [alpha/((1-alpha) rho_m)]_mu^1 (zero for HEM, V_gj = 0), added in B
    }

    t1 = time.time()

    def make_G(expr, phase):
        expr = sp.sympify(expr)

        # Replace physical parameters by numerical values
        substitutions = {
            symbol: getattr(numerical_params, symbol.name)
            for symbol in expr.free_symbols
            if hasattr(numerical_params, symbol.name)
        }

        # Avoid silently substituting None
        bad_substitutions = {symbol: value for symbol, value in substitutions.items() if value is None}

        if bad_substitutions:
            names = ", ".join(str(symbol) for symbol in bad_substitutions)
            raise ValueError(f"Numerical value is None for: {names}")

        expr = expr.subs(substitutions)

        # Symbols contained in the lambdify arguments.
        # For example, mu(t), vinlet(t), and s(t) contain the symbol t.
        argument_symbols = set().union(*(argument.free_symbols for argument in arguments))

        # Verify that no unknown symbolic parameters remain
        remaining_symbols = expr.free_symbols.difference(argument_symbols)

        if remaining_symbols:
            names = ", ".join(sorted(str(symbol) for symbol in remaining_symbols))
            raise ValueError(f"The following symbols have no numerical value: {names}")

        integrand = sp.lambdify(
            arguments,
            expr,
            modules="numpy",
        )

        # Return the callable integral Gij(mu, vinlet, s)
        def G(mu_value, v_value, s_value):
            if phase == 1:
                a, b = 0.0, mu_value
            elif phase == 2:
                a, b = mu_value, 1.0
            else:
                raise ValueError(f"Invalid phase: {phase}. Expected 1 or 2.")

            def numerical_integrand(z_value):
                value = integrand(
                    z_value,
                    mu_value,
                    v_value,
                    s_value,
                )

                return float(np.asarray(value).squeeze())

            result, _ = integrate.quad(
                numerical_integrand,
                a,
                b,
            )

            return result

        return G

    G_numeric = {}

    for name, expr in phase1_integrands.items():
        G_numeric[name] = make_G(expr, phase=1)

    for name, expr in phase2_integrands.items():
        G_numeric[name] = make_G(expr, phase=2)

    G11 = G_numeric["G11"]
    G12 = G_numeric["G12"]
    G14 = G_numeric["G14"]

    G21 = G_numeric["G21"]
    G24 = G_numeric["G24"]

    G31 = G_numeric["G31"]
    G32 = G_numeric["G32"]
    G33 = G_numeric["G33"]
    G34 = G_numeric["G34"]

    G41 = G_numeric["G41"]
    G42 = G_numeric["G42"]
    G43 = G_numeric["G43"]
    G44 = G_numeric["G44"]

    def H(x, y, z):
        return np.array(
            [
                [
                    G21(x, y, z),
                    0.0,
                    0.0,
                ],
                [
                    G31(x, y, z),
                    G32(x, y, z),
                    G33(x, y, z),
                ],
                [
                    G11(x, y, z) + G41(x, y, z),
                    G12(x, y, z) + G42(x, y, z),
                    G43(x, y, z),
                ],
            ],
            dtype=float,
        )

    # Exit / boundary quantities and local losses (Dokhane 2005, eq. 15)
    param_values = {name: getattr(numerical_params, name) for name in ("K_in", "K_ex", "K6", "rho_inlet")}
    subs_boundary = {
        symbol: getattr(numerical_params, symbol.name)
        for symbol in set().union(alpha.free_symbols, rho_m.free_symbols, v_m.free_symbols)
        if hasattr(numerical_params, symbol.name)
    }
    boundary_values = sp.lambdify(
        arguments, [sp.sympify(e).subs(subs_boundary) for e in (alpha, rho_m, v_m)], modules="numpy"
    )

    def extra_pressure_terms(x, y, z):
        a1, r1, v1 = boundary_values(1.0, x, y, z)
        a0, r0, _ = boundary_values(x, x, y, z)
        local = param_values["K_in"] * param_values["rho_inlet"] * y**2 + param_values["K_ex"] * r1 * v1**2
        drift = 0.0
        if param_values["K6"]:
            drift = param_values["K6"] * (a1 / ((1 - a1) * r1) - a0 / ((1 - a0) * r0))
        return local + drift

    def B(x, y, z):
        return np.array(
            [
                -G24(x, y, z),
                -G34(x, y, z),
                Delta_p_ext - G14(x, y, z) - G44(x, y, z) - extra_pressure_terms(x, y, z),
            ],
            dtype=float,
        )

    def F(x, y, z):
        H_value = H(x, y, z)
        B_value = B(x, y, z)

        try:
            return np.linalg.solve(H_value, B_value)
        except np.linalg.LinAlgError as error:
            condition_number = np.linalg.cond(H_value)
            raise np.linalg.LinAlgError(
                "The matrix H is singular or numerically ill-conditioned "
                f"at mu={x}, vinlet={y}, s={z}. "
                f"Condition number: {condition_number:.3e}"
            ) from error

    print(f"Numerical creator function created in {time.time() - t1:.3f} s")

    return F
