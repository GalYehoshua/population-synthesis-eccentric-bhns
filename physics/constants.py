"""Physical constants in MSE code units: au, yr, Msun (G = 4 pi^2)."""

import numpy as np

G = 4.0 * np.pi**2
C_LIGHT = 63239.72638679138  # au / yr
R_SUN = 0.004649130343817401  # au
KM = 1.0 / 1.495978707e8  # au
KM_PER_S = 0.210862  # au / yr

# SSE stellar types (Hurley et al. 2000)
NS_TYPE = 13
BH_TYPE = 14
COMPACT_TYPES = (10, 11, 12, 13, 14)
