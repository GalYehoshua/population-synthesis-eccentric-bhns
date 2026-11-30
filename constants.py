"""Workflow defaults and model support limits.

Masses are in Msun, periods in days, lengths in au, angles in radians,
evolution times in years, and wall times in seconds. DEFAULT_* values are
fallbacks overridden by existing JSON fields. Support limits describe the
implemented models, not tunable selection cuts. Physical constants live in
physics/constants.py; published fit coefficients stay with their equations.
"""

import math


# Fixed support of the stellar-evolution and companion models.
SSE_MASS_MIN = 0.1
SSE_MASS_MAX = 100.0
SSE_METALLICITY_MIN = 0.0001
SSE_METALLICITY_MAX = 0.03
EMPIRICAL_MASS_MIN = 8.0
EMPIRICAL_MASS_MAX = 100.0
EMPIRICAL_LOG_PERIOD_MIN = 1.0
EMPIRICAL_LOG_PERIOD_MAX = 8.0
EMPIRICAL_Q_MIN = 0.1
MOEMULTS_MASS_MIN = 0.8
MOEMULTS_MASS_MAX = 100.0
MOEMULTS_LOG_PERIOD_MIN = 0.2  # Native support; select higher periods with sampling.limits.
MOEMULTS_PERIOD_MAX_DAYS = 1.0e8
MOEMULTS_Q_MIN = 0.1
MOEMULTS_Q_MIN_UPPER_EXCLUSIVE = 0.3

# Shared sampling defaults; per-run overrides belong in the workflow JSON.
DEFAULT_METALLICITY = 0.03
DEFAULT_PRIMARY_MASS_MIN = 20
DEFAULT_PRIMARY_MASS_MAX = 40
DEFAULT_PRIMARY_POWER_LAW_SLOPE = -2.3
DEFAULT_LOG_PERIOD_MIN = 1.0
DEFAULT_LOG_PERIOD_MAX = 8.0
DEFAULT_MOEMULTS_PERIOD_MAX_DAYS = 1.0e8
DEFAULT_MOEMULTS_Q_MIN = 0.1
DEFAULT_INNER_INCLINATION = 0.001
DEFAULT_BH_SPIN_MAX = 0.99
DEFAULT_MAX_ATTEMPTS = 10_000
COMPANION_PERIOD_MAX_ATTEMPTS = 10_000

# Calibrated phase-space proposal, distinct from the broad population defaults.
EXPLORATION_METALLICITIES = (0.001, 0.01, 0.02, 0.03)
DEFAULT_PHASE_SPACE_M1 = (21.6, 22.0)
DEFAULT_PHASE_SPACE_M2 = (10.5, 11.5)
DEFAULT_PHASE_SPACE_M3 = (9.0, 10.0)
DEFAULT_PHASE_SPACE_A_IN = (5.0, 50.0)
DEFAULT_PHASE_SPACE_A_RATIO = (10.0, 30.0)
DEFAULT_PHASE_SPACE_E_IN = (0.0, 0.1)
DEFAULT_PHASE_SPACE_E_OUT = (0.0, 0.6)
DEFAULT_PHASE_SPACE_I_OUT = (0.7, 2.4)

# Evolution and outcome-classification defaults.
DEFAULT_NS_RADIUS_KM = 12.0
DEFAULT_ZLK_WINDOW = (math.radians(40.0), math.radians(140.0))
DEFAULT_OCTUPOLE_THRESHOLD = 0.01
DEFAULT_CIRCULAR_MERGER_E_MAX = 0.1
DEFAULT_END_TIME_YR = 1.0e10
DEFAULT_N_STEPS = 2000
DEFAULT_T_FIRST_YR = 1.0e4
DEFAULT_NS_MODEL = 0
DEFAULT_ECSNE_MODEL = 0
DEFAULT_KICK_DISTRIBUTION = 1
DEFAULT_KICK_SIGMA_NS_KM_S = 265.0
DEFAULT_KICK_SIGMA_BH_KM_S = 50.0
DEFAULT_VERBOSE_FLAG = 0
DEFAULT_WALL_TIME_MAX_S = 1.8e4
DEFAULT_COMPACT_COLLISION_RADIUS_FACTOR = 1.0
