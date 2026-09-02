from __future__ import annotations

from math import isclose
from typing import Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)


class PhysicalParameters(BaseModel):
    """
    Dimensional description of the physical problem.

    All quantities use SI units:

    - length: m
    - velocity: m/s
    - density: kg/m^3
    - specific enthalpy: J/kg
    - heat flux: W/m^2
    - gravity: m/s^2
    - pressure difference: Pa
    """

    model_config = ConfigDict(
        validate_assignment=True,
        extra="forbid",
    )

    # ---------------------------------------------------------------
    # Channel geometry
    # ---------------------------------------------------------------

    L_ch: float = Field(
        default=3.5,
        gt=0.0,
        description="Heated channel length [m].",
    )

    D_h: float = Field(
        default=0.0525,
        gt=0.0,
        description="Hydraulic diameter [m].",
    )

    flow_area: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Channel flow area [m^2].",
    )

    heated_perimeter: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Heated perimeter [m].",
    )

    # ---------------------------------------------------------------
    # Saturated fluid properties
    # ---------------------------------------------------------------

    rho_f: float = Field(
        default=739.72,
        gt=0.0,
        description="Saturated liquid density [kg/m^3].",
    )

    rho_g: float = Field(
        default=36.52,
        gt=0.0,
        description="Saturated gas density [kg/m^3].",
    )

    h_f: float = Field(
        default=1267.7e3,
        description="Saturated liquid enthalpy [J/kg].",
    )

    h_g: float = Field(
        default=2772.62e3,
        description="Saturated gas enthalpy [J/kg].",
    )

    # ---------------------------------------------------------------
    # Reference scales
    # ---------------------------------------------------------------

    v_0: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Reference velocity [m/s].",
    )

    gravity: float = Field(
        default=9.81,
        gt=0.0,
        description="Gravitational acceleration [m/s^2].",
    )

    # ---------------------------------------------------------------
    # Inlet conditions
    # ---------------------------------------------------------------

    h_inlet: Optional[float] = Field(
        default=None,
        description="Dimensional inlet enthalpy [J/kg].",
    )

    rho_inlet: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Dimensional inlet density [kg/m^3].",
    )

    # ---------------------------------------------------------------
    # Heating and external pressure loss
    # ---------------------------------------------------------------

    q_wall: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Applied wall heat flux [W/m^2].",
    )

    delta_p_ext: Optional[float] = Field(
        default=10000.0,
        ge=0.0,
        description="External pressure difference [Pa].",
    )

    # ---------------------------------------------------------------
    # Friction and local-loss parameters
    # ---------------------------------------------------------------

    N_f_1phi: float = Field(
        default=1.8667,
        ge=0.0,
        description="One-phase friction number [-].",
    )

    N_f_2phi: float = Field(
        default=2.08256,
        ge=0.0,
        description="Two-phase friction number [-].",
    )

    K_in: float = Field(
        default=1.0,
        ge=0.0,
        description="Inlet local-loss coefficient [-].",
    )

    K_ex: float = Field(
        default=1.0,
        ge=0.0,
        description="Exit local-loss coefficient [-].",
    )

    # ---------------------------------------------------------------
    # Property-fit coefficients at 70 bar
    # ---------------------------------------------------------------

    N1_dimensional: float = Field(
        default=1082.836,
        description="Dimensional property-fit coefficient N1 [kg/m^3].",
    )

    N2_dimensional: float = Field(
        default=0.259e-3,
        description="Dimensional property-fit coefficient N2 [kg^2/(m^3 J)].",
    )

    R_squared: float = Field(
        default=0.99,
        ge=0.0,
        le=1.0,
        description="Coefficient of determination of the property fit [-].",
    )

    # ---------------------------------------------------------------
    # Drift-flux model
    # ---------------------------------------------------------------

    C0: float = Field(
        default=1.0,
        gt=0.0,
        description="Void distribution parameter [-].",
    )

    V_gj_dimensional: float = Field(
        default=0.0,
        ge=0.0,
        description="Dimensional drift velocity [m/s].",
    )

    @model_validator(mode="after")
    def validate_physical_state(self) -> "PhysicalParameters":
        if self.rho_f <= self.rho_g:
            raise ValueError("rho_f must be greater than rho_g so that delta_rho is positive.")

        if self.h_g <= self.h_f:
            raise ValueError("h_g must be greater than h_f so that delta_h_fg is positive.")

        if (self.flow_area is None) != (self.heated_perimeter is None):
            raise ValueError("flow_area and heated_perimeter must either both be specified or both be omitted.")

        if self.flow_area is not None and self.heated_perimeter is not None:
            calculated_D_h = 4.0 * self.flow_area / self.heated_perimeter

            if not isclose(
                calculated_D_h,
                self.D_h,
                rel_tol=1.0e-5,
            ):
                raise ValueError(
                    "Inconsistent geometry: D_h must satisfy "
                    "D_h = 4 * flow_area / heated_perimeter. "
                    f"Provided D_h={self.D_h}, "
                    f"calculated D_h={calculated_D_h}."
                )

        return self

    # ---------------------------------------------------------------
    # Derived dimensional properties
    # ---------------------------------------------------------------

    @computed_field
    @property
    def delta_rho(self) -> float:
        """Density difference [kg/m^3]."""
        return self.rho_f - self.rho_g

    @computed_field
    @property
    def delta_h_fg(self) -> float:
        """Latent enthalpy difference [J/kg]."""
        return self.h_g - self.h_f

    @computed_field
    @property
    def perimeter_to_area_ratio(self) -> float:
        """
        Return the heated-perimeter-to-flow-area ratio [1/m].

        If flow_area and heated_perimeter are unavailable, the hydraulic
        diameter relation is used.
        """
        if self.flow_area is not None:
            return self.heated_perimeter / self.flow_area

        return 4.0 / self.D_h
