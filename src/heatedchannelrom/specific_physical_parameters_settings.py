from heatedchannelrom.physical_parameters import PhysicalParameters

# Figure 3(a): Point A
# N_pch = 6.6941, N_sub = 4.0, dimensionless delta_p_ext = 41.7602

heated_channel_3a = PhysicalParameters(
    L_ch=3.5,
    D_h=0.0525,
    rho_f=739.72,
    rho_g=36.52,
    h_f=1_267_700.0,
    h_g=2_772_620.0,
    v_0=1.0,
    gravity=9.81,
    h_inlet=955_073.843,
    rho_inlet=835.471875,
    q_wall=1_451_296.491,
    delta_p_ext=30_890.855,
    N_f_1phi=1.8667,
    N_f_2phi=2.08256,
    K_in=1.0,
    K_ex=1.0,
    N1_dimensional=1082.836,
    N2_dimensional=0.000259,
    R_squared=0.99,
    C0=1.0,
    V_gj_dimensional=0.0,
)

# Figure 3(b): Point B
# N_pch = 6.7411, N_sub = 4.0, dimensionless delta_p_ext = 41.7602

heated_channel_3b = PhysicalParameters(
    L_ch=3.5,
    D_h=0.0525,
    rho_f=739.72,
    rho_g=36.52,
    h_f=1_267_700.0,
    h_g=2_772_620.0,
    v_0=1.0,
    gravity=9.81,
    h_inlet=955_073.843,
    rho_inlet=835.471875,
    q_wall=1_461_486.201,
    delta_p_ext=30_890.855,
    N_f_1phi=1.8667,
    N_f_2phi=2.08256,
    K_in=1.0,
    K_ex=1.0,
    N1_dimensional=1082.836,
    N2_dimensional=0.000259,
    R_squared=0.99,
    C0=1.0,
    V_gj_dimensional=0.0,
)

# Figure 3(c): Point C
# N_pch = 7.0411, N_sub = 4.0, dimensionless delta_p_ext = 41.7602

heated_channel_3c = PhysicalParameters(
    L_ch=3.5,
    D_h=0.0525,
    rho_f=739.72,
    rho_g=36.52,
    h_f=1_267_700.0,
    h_g=2_772_620.0,
    v_0=1.0,
    gravity=9.81,
    h_inlet=955_073.843,
    rho_inlet=835.471875,
    q_wall=1_526_526.900,
    delta_p_ext=30_890.855,
    N_f_1phi=1.8667,
    N_f_2phi=2.08256,
    K_in=1.0,
    K_ex=1.0,
    N1_dimensional=1082.836,
    N2_dimensional=0.000259,
    R_squared=0.99,
    C0=1.0,
    V_gj_dimensional=0.0,
)

# Figures 3(d) and 3(e): Point D
# N_pch = 11.0265, N_sub = 0.6, dimensionless delta_p_ext = 46.4706

heated_channel_3d = PhysicalParameters(
    L_ch=3.5,
    D_h=0.0525,
    rho_f=739.72,
    rho_g=36.52,
    h_f=1_267_700.0,
    h_g=2_772_620.0,
    v_0=1.0,
    gravity=9.81,
    h_inlet=1_220_806.076,
    rho_inlet=766.647226,
    q_wall=2_390_570.914,
    delta_p_ext=34_375.232,
    N_f_1phi=1.8667,
    N_f_2phi=2.08256,
    K_in=1.0,
    K_ex=1.0,
    N1_dimensional=1082.836,
    N2_dimensional=0.000259,
    R_squared=0.99,
    C0=1.0,
    V_gj_dimensional=0.0,
)

# Physical settings are identical for Figures 3(d) and 3(e).
heated_channel_3e = heated_channel_3d.model_copy(deep=True)

# Figure 3(f): Point E
# N_pch = 11.1065, N_sub = 0.6, dimensionless delta_p_ext = 46.4706

heated_channel_3f = PhysicalParameters(
    L_ch=3.5,
    D_h=0.0525,
    rho_f=739.72,
    rho_g=36.52,
    h_f=1_267_700.0,
    h_g=2_772_620.0,
    v_0=1.0,
    gravity=9.81,
    h_inlet=1_220_806.076,
    rho_inlet=766.647226,
    q_wall=2_407_915.101,
    delta_p_ext=34_375.232,
    N_f_1phi=1.8667,
    N_f_2phi=2.08256,
    K_in=1.0,
    K_ex=1.0,
    N1_dimensional=1082.836,
    N2_dimensional=0.000259,
    R_squared=0.99,
    C0=1.0,
    V_gj_dimensional=0.0,
)