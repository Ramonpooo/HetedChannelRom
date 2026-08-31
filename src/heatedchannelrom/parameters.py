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

from pydantic import BaseModel, Field


class Params(BaseModel):
    N_rho: float = Field(
        default=0.05120,
        ge=0,
        description=" Ratio between gas density and delta fluid-gas density[-]",
    )
    Nr: float = Field(
        default=1.05397,
        ge=0.0,
        description="Ratio between liquid density and delta fluid-gas density[-]",
    )
    C0: float = Field(default=1.00, description="radially void distribution parameter[-]")
    Fr: float = Field(default=0.03333, description="Froude number[-]")
    N_pch: float = Field(default=10.0, description="One-phase change number reference value[-]")
    N1: float = Field(default=1.0, description="Constant N1")
    N2: float = Field(default=1.0, description="Constant N2")
    V_gj: float = Field(default=5.6, description="Void drift velocity[-]")
    h_sat: float = Field(default=2.0, description="Saturation enthalpy [J/Kg]")
    h_inlet: float = Field(default=1.0, description="Enthalpy at the entry of the channel [J/Kg]")
    rho_inlet: float = Field(default=1.0, description="Denssity at the entry of the channel [J/Kg]")
    """
    Warning h_inlet is not acurate and has to be claculated later if is going to throuth an instance of the class used as a value
    """
