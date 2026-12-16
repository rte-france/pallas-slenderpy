"""Private file to store constants."""

# Gravitational acceleration, in m.s**-2
_GRAVITY = 9.81


"""
Aerodynamic coefficients for the leeward cable.


From the Wu et al. (2018) paper: Annex A of the note (equations A.1 and A.2 with the
coefficients listed page 35). The fit is valid for y/d in [4, 20] and
|z/d| <= 5; outside that envelope the leeward cable is treated as an isolated
cylinder. Closer arrangements (|y/d| < 4) are not supported here.

Price coefficients are based on Price (1975) as formulated in Snegovskiy's thesis,
covering closer sub-conductor arrangements than the Wu et al. fit.

Diana coefficients use the polynomial fit of Diana (1972), valid within
|z/d| < 3 for drag (split at |y/d| = 25) and |z/d| < 3.66 for lift (split at
y/d = 26.6), defaulting to isolated-cylinder values (cd = 1.2, cl = 0) outside.

"""



"""
Wu
"""

# Wu 2018 fit coefficients (Annex A of the note, p. 35).
_WU_CD_A = 1.2
_WU_CD_a = 0.27
_WU_CD_b = 0.0272
_WU_CD_c = -8.6745
_WU_CL_A = -0.75
_WU_CL_a = 0.4
_WU_CL_b = 0.6
_WU_CL_c = 0.1

# Validity envelope of the Wu fit (note section 4.12.1 and Annex A).
_WU_Y_MIN = 4.0
_WU_Y_MAX = 20.0
_WU_Z_MAX = 5.0





"""
Price
"""

# Parameters from Annex A (page 150) of [Snegovskiy2010] to compute
# leeward drag coefficient from cable position relative to windward cable.
_b01 = 2.323294982163092e-1
_b02 = 2.844681316572165e-2
_b03 = -3.831362667418982e-4

_b21 = 7.264297381642306e-1
_b22 = -7.129965014332403e-2
_b23 = 2.002378704380350e-3

_b41 = -1.628227576498350e-1
_b42 = 1.950084905957192e-2
_b43 = -5.952414931982878e-4

_b61 = 1.536080273957189e-2
_b62 = -1.930079534172798e-3
_b63 = 5.979023476687854e-5

_b81 = -6.428424055644690e-4
_b82 = 7.929895962013830e-5
_b83 = -2.403369109975760e-6

_b101 = 9.761759132226317e-6
_b102 = -1.116095087816932e-6
_b103 = 3.173009934540457e-8

# Parameters from Annex A (page 151) of [Snegovskiy2010] to compute
# leeward lift coefficient from cable position relative to windward cable.
_q11 = -9.366116523539152e-1
_q12 = 9.453571110216909e-2
_q13 = -2.571093910023341e-3

_q31 = 3.622073725080496e-1
_q32 = -4.049373525837849e-2
_q33 = 1.147815561818735e-3

_q51 = -4.904551885931337e-2
_q52 = 5.781434477530589e-3
_q53 = -1.684462803797870e-4

_q71 = 2.815451239687794e-3
_q72 = -3.411751082960935e-4
_q73 = 1.009254549253525e-5

_q91 = -5.853126807000320e-5
_q92 = 7.187070581552582e-6
_q93 = -2.140673043868416e-7



"""
Diana
"""
# Diana (1972) wake aerodynamic coefficients
# Drag
_DIANA_CD_0 = 1.2
_DIANA_CD_K1 = 1.605e-2
_DIANA_CD_K2 = 0.5056e-2
_DIANA_CD_XI0 = 1.215
_DIANA_CD_XI1 = -7.2e-2
_DIANA_CD_XI2 = 1.44e-3
_DIANA_CD_ETA0 = 74.0
_DIANA_CD_ETA2 = -0.712
_DIANA_CD_ETA3 = -10.5
_DIANA_CD_ETA4 = 2.66
_DIANA_CD_ETA_MAX = 3.0
_DIANA_CD_XI_SPLIT = 25.0

# Lift
_DIANA_CL_XI0 = -1.78
_DIANA_CL_XI1 = 0.127
_DIANA_CL_XI2 = -2.38e-3
_DIANA_CL_K2 = -0.08
_DIANA_CL_ETA2 = 0.928
_DIANA_CL_ETA3 = -0.827
_DIANA_CL_ETA4 = 0.244
_DIANA_CL_ETA5 = -0.0239
_DIANA_CL_ETA_MAX = 3.66
_DIANA_CL_XI_SPLIT = 26.6