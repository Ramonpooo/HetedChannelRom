"""Symbolic derivation of the heated-channel reduced-order model."""

from __future__ import annotations

from time import perf_counter

import sympy as sp

from heatedchannelrom.parameters import Params
from heatedchannelrom.symbolic_functions import (
    DynamicSymbols,
    PhysicalStateFunctions,
)
from heatedchannelrom.symbols import ParameterSymbols


def print_elapsed_time(label: str, start_time: float) -> None:
    """Print elapsed calculation time."""

    elapsed_time = perf_counter() - start_time
    print(f"{label}: {elapsed_time:.3f} s")


def assert_linear_expression(
    expression: sp.Expr,
    variables: list[sp.Symbol],
    label: str,
) -> None:
    """Verify that an expression is linear in selected variables."""

    for variable_1 in variables:
        for variable_2 in variables:
            second_derivative = sp.diff(
                expression,
                variable_1,
                variable_2,
            )

            if second_derivative != 0:
                raise ValueError(f"{label} is nonlinear in {variable_1} and {variable_2}.")

    variable_names = ", ".join(map(str, variables))

    print(f"Verified: {label} is linear with respect to ({variable_names}).")


def extract_linear_coefficients(
    expression: sp.Expr,
    variables: list[sp.Symbol],
) -> tuple[dict[sp.Symbol, sp.Expr], sp.Expr]:
    """Extract linear coefficients and the independent term."""

    coefficients = {variable: sp.diff(expression, variable) for variable in variables}

    zero_substitutions = {variable: sp.Integer(0) for variable in variables}

    independent_term = expression.subs(
        zero_substitutions,
        simultaneous=True,
    )

    return coefficients, independent_term


def main() -> None:
    """Run the symbolic derivation."""

    print("\nCreating symbolic objects...")

    start_time = perf_counter()

    # These must be the unique symbolic containers used everywhere.
    p = ParameterSymbols(Params)
    s = DynamicSymbols.create()

    # PhysicalStateFunctions.create() should receive the same objects.
    f = PhysicalStateFunctions.create(s, p)

    print_elapsed_time("Symbolic object creation", start_time)

    # Independent variables.
    t = s.t
    z = s.z

    # Constant symbolic parameters.
    N_rho = p.N_rho
    Nr = p.Nr
    C0 = p.C0
    V_gj = p.V_gj
    Fr = p.Fr
    Nf_1phi = p.Nf_1phi
    Nf_2phi = p.Nf_2phi

    # Verify the exact names in Params.
    K_inlet = p.K_inlet
    K_exit = p.K_exit
    delta_p_ext = p.delta_p_ext

    # Dynamic variables.
    a1 = s.a1
    a2 = s.a2
    s1 = s.s1
    s2 = s.s2
    vinlet = s.vinlet
    mu = s.mu

    N_pch_1phi = s.N_pch_1phi
    N_pch_2phi = s.N_pch_2phi

    # Time derivatives.
    da1_dt = sp.diff(a1, t)
    da2_dt = sp.diff(a2, t)
    ds1_dt = sp.diff(s1, t)
    ds2_dt = sp.diff(s2, t)
    dmu_dt = sp.diff(mu, t)
    dvinlet_dt = sp.diff(vinlet, t)
    dnpch_dt = sp.diff(N_pch_2phi, t)

    # Physical expressions.
    h = f.h
    alpha = f.alpha
    j = f.j
    rho_m = f.rho_m
    v_m = f.v_m

    # ------------------------------------------------------------------
    # 1. Single-phase energy equation
    # ------------------------------------------------------------------

    print("\nBuilding single-phase energy equation...")

    energy_residual_1phi = sp.diff(h, t) + vinlet * sp.diff(h, z) - N_rho * Nr * N_pch_1phi

    # Weighted residual with weight 1.
    Int11 = sp.integrate(
        energy_residual_1phi,
        (z, 0, mu),
    )

    # Weighted residual with weight z.
    Int12 = sp.integrate(
        z * energy_residual_1phi,
        (z, 0, mu),
    )

    energy_solution = sp.solve(
        [
            sp.Eq(Int11, 0),
            sp.Eq(Int12, 0),
        ],
        [
            da1_dt,
            da2_dt,
        ],
        dict=True,
        simplify=False,
    )

    if not energy_solution:
        raise RuntimeError("The single-phase energy equations could not be solved.")

    da1_expr = energy_solution[0][da1_dt]
    da2_expr = energy_solution[0][da2_dt]

    print("\nSingle-phase ODEs:")

    sp.pprint(
        sp.Eq(
            da1_dt,
            sp.factor(da1_expr),
        )
    )

    print()

    sp.pprint(
        sp.Eq(
            da2_dt,
            sp.factor(da2_expr),
        )
    )

    # Verify that both weighted residuals vanish.
    assert (
        sp.simplify(
            Int11.subs(
                {
                    da1_dt: da1_expr,
                    da2_dt: da2_expr,
                },
                simultaneous=True,
            )
        )
        == 0
    )

    assert (
        sp.simplify(
            Int12.subs(
                {
                    da1_dt: da1_expr,
                    da2_dt: da2_expr,
                },
                simultaneous=True,
            )
        )
        == 0
    )

    # ------------------------------------------------------------------
    # 2. Void propagation equation
    # ------------------------------------------------------------------

    print("\nBuilding two-phase void propagation equation...")

    start_time = perf_counter()

    void_residual = sp.diff(alpha, t) + (C0 * j + V_gj) * sp.diff(alpha, z) - N_pch_2phi * (Nr - C0 * alpha)

    print_elapsed_time("Void residual construction", start_time)

    # Algebraic variables replacing the time derivatives.
    D_s1, D_s2, D_mu, D_v, D_npch = sp.symbols("D_s1 D_s2 D_mu D_v D_npch")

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

    void_residual_aux = void_residual.xreplace(derivative_substitutions)

    assert_linear_expression(
        void_residual_aux,
        derivative_variables,
        "void propagation residual",
    )

    void_coefficients, void_independent = extract_linear_coefficients(
        void_residual_aux,
        derivative_variables,
    )

    # Coefficients for the weighted residual using weight 1.
    A11 = sp.Integral(
        void_coefficients[D_s1],
        (z, mu, 1),
    )

    A12 = sp.Integral(
        void_coefficients[D_s2],
        (z, mu, 1),
    )

    B1 = (
        sp.Integral(
            void_coefficients[D_mu],
            (z, mu, 1),
        )
        * dmu_dt
        + sp.Integral(
            void_coefficients[D_v],
            (z, mu, 1),
        )
        * dvinlet_dt
        + sp.Integral(
            void_coefficients[D_npch],
            (z, mu, 1),
        )
        * dnpch_dt
        + sp.Integral(
            void_independent,
            (z, mu, 1),
        )
    )

    # Coefficients for the weighted residual using weight z.
    A21 = sp.Integral(
        z * void_coefficients[D_s1],
        (z, mu, 1),
    )

    A22 = sp.Integral(
        z * void_coefficients[D_s2],
        (z, mu, 1),
    )

    B2 = (
        sp.Integral(
            z * void_coefficients[D_mu],
            (z, mu, 1),
        )
        * dmu_dt
        + sp.Integral(
            z * void_coefficients[D_v],
            (z, mu, 1),
        )
        * dvinlet_dt
        + sp.Integral(
            z * void_coefficients[D_npch],
            (z, mu, 1),
        )
        * dnpch_dt
        + sp.Integral(
            z * void_independent,
            (z, mu, 1),
        )
    )

    # Solve the two weighted residual equations with Cramer's rule.
    det_A = A11 * A22 - A12 * A21

    ds1_expr = (A12 * B2 - A22 * B1) / det_A

    ds2_expr = (A21 * B1 - A11 * B2) / det_A

    print("\nObtained formal expressions for ds1/dt and ds2/dt. The spatial integrals remain unevaluated.")

    # Extract their linear dependence on the remaining derivatives.
    ds1_coefficient_mu = sp.diff(ds1_expr, dmu_dt)
    ds1_coefficient_v = sp.diff(ds1_expr, dvinlet_dt)
    ds1_coefficient_npch = sp.diff(ds1_expr, dnpch_dt)

    ds1_independent = ds1_expr.subs(
        {
            dmu_dt: 0,
            dvinlet_dt: 0,
            dnpch_dt: 0,
        },
        simultaneous=True,
    )

    ds2_coefficient_mu = sp.diff(ds2_expr, dmu_dt)
    ds2_coefficient_v = sp.diff(ds2_expr, dvinlet_dt)
    ds2_coefficient_npch = sp.diff(ds2_expr, dnpch_dt)

    ds2_independent = ds2_expr.subs(
        {
            dmu_dt: 0,
            dvinlet_dt: 0,
            dnpch_dt: 0,
        },
        simultaneous=True,
    )

    print("\nStructure of the two-phase ODEs:")

    ff1, ff2, ff3, ff4 = sp.symbols("ff1 ff2 ff3 ff4")
    ff6, ff7, ff8, ff9 = sp.symbols("ff6 ff7 ff8 ff9")

    sp.pprint(
        sp.Eq(
            ds1_dt,
            ff1 * dmu_dt + ff2 * dvinlet_dt + ff3 * dnpch_dt + ff4,
        )
    )

    print()

    sp.pprint(
        sp.Eq(
            ds2_dt,
            ff6 * dmu_dt + ff7 * dvinlet_dt + ff8 * dnpch_dt + ff9,
        )
    )

    # ------------------------------------------------------------------
    # 3. Momentum equations
    # ------------------------------------------------------------------

    print("\nBuilding momentum balance...")

    start_time = perf_counter()

    # Single-phase local momentum balance.
    momentum_1phi = dvinlet_dt + 1 / Fr + Nf_1phi * vinlet**2

    # Integrated single-phase pressure drop.
    delta_p_1phi = mu * momentum_1phi

    # Two-phase local momentum balance.
    momentum_2phi = rho_m * (1 / Fr + sp.diff(v_m, t) + v_m * sp.diff(v_m, z) + Nf_2phi * v_m**2) + N_rho * sp.diff(
        alpha / (1 - alpha) * (V_gj + (C0 - 1) * j) / rho_m,
        z,
    )

    print_elapsed_time(
        "Two-phase momentum residual construction",
        start_time,
    )

    # Replace time derivatives by temporary algebraic variables.
    momentum_2phi_aux = momentum_2phi.xreplace(derivative_substitutions)

    assert_linear_expression(
        momentum_2phi_aux,
        derivative_variables,
        "two-phase momentum residual",
    )

    momentum_coefficients, momentum_independent = extract_linear_coefficients(
        momentum_2phi_aux,
        derivative_variables,
    )

    # Keep the spatial integrations unevaluated.
    M_s1 = sp.Integral(
        momentum_coefficients[D_s1],
        (z, mu, 1),
    )

    M_s2 = sp.Integral(
        momentum_coefficients[D_s2],
        (z, mu, 1),
    )

    M_mu = sp.Integral(
        momentum_coefficients[D_mu],
        (z, mu, 1),
    )

    M_v = sp.Integral(
        momentum_coefficients[D_v],
        (z, mu, 1),
    )

    M_npch = sp.Integral(
        momentum_coefficients[D_npch],
        (z, mu, 1),
    )

    M_0 = sp.Integral(
        momentum_independent,
        (z, mu, 1),
    )

    delta_p_2phi = M_s1 * ds1_dt + M_s2 * ds2_dt + M_mu * dmu_dt + M_v * dvinlet_dt + M_npch * dnpch_dt + M_0

    # ------------------------------------------------------------------
    # 4. Inlet and exit local pressure losses
    # ------------------------------------------------------------------

    # These expressions assume the conventional kinetic-pressure-loss
    # normalization K*rho*v**2/2. Verify this convention against your
    # precise dimensional pressure normalization.

    delta_p_inlet = K_inlet * vinlet**2 / 2

    rho_m_exit = rho_m.subs(
        z,
        sp.Integer(1),
    )

    v_m_exit = v_m.subs(
        z,
        sp.Integer(1),
    )

    delta_p_exit = K_exit * rho_m_exit * v_m_exit**2 / 2

    # ------------------------------------------------------------------
    # 5. Total pressure-drop equation
    # ------------------------------------------------------------------

    total_momentum_residual = delta_p_1phi + delta_p_2phi + delta_p_inlet + delta_p_exit - delta_p_ext

    # Replace ds1/dt and ds2/dt by the expressions obtained previously.
    momentum_reduced = total_momentum_residual.subs(
        {
            ds1_dt: ds1_expr,
            ds2_dt: ds2_expr,
        },
        simultaneous=True,
    )

    if momentum_reduced.has(ds1_dt):
        raise RuntimeError("ds1/dt remains in the reduced momentum equation.")

    if momentum_reduced.has(ds2_dt):
        raise RuntimeError("ds2/dt remains in the reduced momentum equation.")

    print("\nSuccessfully eliminated ds1/dt and ds2/dt from the momentum equation.")

    # ------------------------------------------------------------------
    # 6. Identification of Eq. (16)
    # ------------------------------------------------------------------

    coefficient_dvinlet = sp.diff(
        momentum_reduced,
        dvinlet_dt,
    )

    coefficient_dmu = sp.diff(
        momentum_reduced,
        dmu_dt,
    )

    coefficient_dnpch = sp.diff(
        momentum_reduced,
        dnpch_dt,
    )

    momentum_independent = momentum_reduced.subs(
        {
            dvinlet_dt: 0,
            dmu_dt: 0,
            dnpch_dt: 0,
        },
        simultaneous=True,
    )

    # Article notation:
    #
    # dvinlet/dt =
    #     (ff11*dmu/dt + ff12*dNpch/dt + ff13) / ff14

    ff11_expr = -coefficient_dmu
    ff12_expr = -coefficient_dnpch
    ff13_expr = -momentum_independent
    ff14_expr = coefficient_dvinlet

    dvinlet_expr = (ff11_expr * dmu_dt + ff12_expr * dnpch_dt + ff13_expr) / ff14_expr

    print("\nEquation (16) obtained symbolically.")

    ff11_symbol, ff12_symbol, ff13_symbol, ff14_symbol = sp.symbols("ff11 ff12 ff13 ff14")

    equation_16_structure = sp.Eq(
        dvinlet_dt,
        (ff11_symbol * dmu_dt + ff12_symbol * dnpch_dt + ff13_symbol) / ff14_symbol,
    )

    print("\nEquation (16) structure:")

    sp.pprint(equation_16_structure)

    print("\nOperation counts:")

    print(
        "ff11:",
        sp.count_ops(ff11_expr),
    )

    print(
        "ff12:",
        sp.count_ops(ff12_expr),
    )

    print(
        "ff13:",
        sp.count_ops(ff13_expr),
    )

    print(
        "ff14:",
        sp.count_ops(ff14_expr),
    )

    # Do not print the complete expressions unless truly necessary.
    # They contain multiple unevaluated integrals.

    print("\nSymbolic derivation completed successfully.")


if __name__ == "__main__":
    main()
