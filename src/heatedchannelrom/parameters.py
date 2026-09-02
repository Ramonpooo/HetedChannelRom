######################################
# Name of the script: parameters.py
# Description: Settings and derived parameters for the Dokhane-Hennig-Chawla-Rizwan-uddin
#              reduced order model of two-phase flow in a vertical heated channel.
#
# Notes:
#   - This file is intentionally explicit and verbose.
#   - The dimensional block is useful for traceability and later extensions.
#   - The dimensionless block follows the ROM notation used in the article.
#   - The drift-flux model reduces to the homogeneous equilibrium model when C0 = 1 and Vgj = 0.
######################################

######## 0. Importing packages ########

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, computed_field

from heatedchannelrom.physical_parameters import PhysicalParameters


class Params(BaseModel):
    """
    Nondimensional parameters used by the reduced-order model.

    Params contains one dimensional physical problem. If no dimensional
    problem is supplied, the default physical problem is created
    automatically.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        extra="forbid",
    )

    dimensional: PhysicalParameters = Field(
        default_factory=PhysicalParameters,
        description="Dimensional physical problem used by the ROM.",
    )

    # ---------------------------------------------------------------
    # Density parameters
    # ---------------------------------------------------------------

    @computed_field
    @property
    def N_rho(self) -> float:
        """Gas-to-liquid density ratio [-]."""
        return self.dimensional.rho_g / self.dimensional.rho_f

    @computed_field
    @property
    def Nr(self) -> float:
        """Liquid-to-density-difference ratio [-]."""
        return self.dimensional.rho_f / self.dimensional.delta_rho

    # ---------------------------------------------------------------
    # Drift-flux parameters
    # ---------------------------------------------------------------

    @computed_field
    @property
    def C0(self) -> float:
        """Void distribution parameter [-]."""
        return self.dimensional.C0

    @computed_field
    @property
    def V_gj(self) -> Optional[float]:
        """Nondimensional drift velocity [-]."""
        if self.dimensional.v_0 is None:
            return None

        return self.dimensional.V_gj_dimensional / self.dimensional.v_0

    # ---------------------------------------------------------------
    # Reference-flow parameter
    # ---------------------------------------------------------------

    @computed_field
    @property
    def Fr(self) -> Optional[float]:
        """Froude number [-]."""
        if self.dimensional.v_0 is None:
            return None

        return self.dimensional.v_0**2 / (self.dimensional.gravity * self.dimensional.L_ch)

    # ---------------------------------------------------------------
    # Heating parameter
    # ---------------------------------------------------------------

    @computed_field
    @property
    def N_pch(self) -> Optional[float]:
        """Phase-change number [-]."""
        if self.dimensional.q_wall is None or self.dimensional.v_0 is None:
            return None

        return (
            self.dimensional.q_wall
            * self.dimensional.delta_rho
            * self.dimensional.perimeter_to_area_ratio
            * self.dimensional.L_ch
            / (self.dimensional.delta_h_fg * self.dimensional.v_0 * self.dimensional.rho_g * self.dimensional.rho_f)
        )

    @computed_field
    @property
    def N_sub(self) -> Optional[float]:
        """Subcooling number [-]."""
        return (
            (self.dimensional.h_f - self.dimensional.h_inlet)
            * (self.dimensional.rho_f - self.dimensional.rho_g)
            / ((self.dimensional.h_g - self.dimensional.h_f) * self.dimensional.rho_g)
        )

    # ---------------------------------------------------------------
    # Property-fit coefficients
    # ---------------------------------------------------------------

    @computed_field
    @property
    def N1(self) -> float:
        """First nondimensional property-fit coefficient [-]."""
        return self.dimensional.N1_dimensional / self.dimensional.rho_f

    @computed_field
    @property
    def N2(self) -> float:
        """Second nondimensional property-fit coefficient [-]."""
        return self.dimensional.N2_dimensional * self.dimensional.delta_h_fg / self.dimensional.rho_f

    # ---------------------------------------------------------------
    # Thermodynamic conditions
    # ---------------------------------------------------------------

    @computed_field
    @property
    def h_sat(self) -> float:
        """Nondimensional saturation enthalpy [-]."""
        return self.dimensional.h_f / self.dimensional.delta_h_fg

    @computed_field
    @property
    def h_inlet(self) -> Optional[float]:
        """Nondimensional inlet enthalpy [-]."""
        if self.dimensional.h_inlet is None:
            return None

        return self.dimensional.h_inlet / self.dimensional.delta_h_fg

    @computed_field
    @property
    def rho_inlet(self) -> Optional[float]:
        """Nondimensional inlet density [-]."""
        if self.dimensional.rho_inlet is None:
            return None

        return self.dimensional.rho_inlet / self.dimensional.rho_f

    # ---------------------------------------------------------------
    # Friction and local losses
    # ---------------------------------------------------------------

    @computed_field
    @property
    def N_f_1phi(self) -> float:
        """One-phase friction number [-]."""
        return self.dimensional.N_f_1phi

    @computed_field
    @property
    def N_f_2phi(self) -> float:
        """Two-phase friction number [-]."""
        return self.dimensional.N_f_2phi

    @computed_field
    @property
    def K_in(self) -> float:
        """Inlet local-loss coefficient [-]."""
        return self.dimensional.K_in

    @computed_field
    @property
    def K_ex(self) -> float:
        """Exit local-loss coefficient [-]."""
        return self.dimensional.K_ex

    # ---------------------------------------------------------------
    # External pressure difference
    # ---------------------------------------------------------------

    @computed_field
    @property
    def delta_p_ext(self) -> Optional[float]:
        """Nondimensional external pressure difference [-]."""
        if self.dimensional.delta_p_ext is None or self.dimensional.v_0 is None:
            return None

        return self.dimensional.delta_p_ext / (self.dimensional.rho_f * self.dimensional.v_0**2)

    # ---------------------------------------------------------------
    # K coeficients of the non-dimentional model
    # ---------------------------------------------------------------
    @computed_field
    @property
    def K1(self) -> float:
        """K1 coefficient [-]."""
        return self.dimensional.N_f_1phi

    @computed_field
    @property
    def K2(self) -> float:
        """K2 coefficient [-]."""
        return self.dimensional.L_ch * self.dimensional.gravity / self.dimensional.v_0**2

    @computed_field
    @property
    def K3(self) -> float:
        """K3 coefficient [-]."""
        return self.N_rho * self.Nr * self.N_pch

    @computed_field
    @property
    def K4(self) -> float:
        """K4 coefficient [-]."""
        return self.dimensional.N_f_2phi

    @computed_field
    @property
    def K5(self) -> float:
        """K5 coefficient [-]."""
        return self.K2

    @computed_field
    @property
    def K6(self) -> float:
        """K6 coefficient [-]."""
        return (self.dimensional.rho_g * self.dimensional.V_gj_dimensional**2) / (
            self.dimensional.rho_f * self.dimensional.v_0**2
        )
