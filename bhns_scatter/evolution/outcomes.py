from enum import Enum


class Outcome(str, Enum):
    # Failures before the BH-NS + tertiary configuration exists
    DISRUPTED = "disrupted"  # an orbit became unbound (SN kick / mass loss)
    EARLY_MERGER = "early_merger"  # stars merged before both compact objects formed
    WRONG_REMNANTS = "wrong_remnants"  # inner pair is not BH + NS
    BHNS_ECCENTRIC = "bhns_eccentric"  # bound inner BH+NS above the configured checkpoint threshold
    # Compact triple formed
    ZLK_INACTIVE = "zlk_inactive"  # analytic filter: ZLK cannot drive the inner binary
    BHNS_DISRUPTION = "bhns_tidal_disruption"  # target: NS disrupted outside the BH
    BHNS_PLUNGE = "bhns_plunge"  # BH-NS merger, NS swallowed whole
    OTHER_MERGER = "other_merger"  # e.g. tertiary collides with an inner component
    MERGER_UNRESOLVED = "merger_unresolved"  # collision information is insufficient
    SURVIVED = "survived"  # reached end time
    # Technical
    WALL_TIME = "wall_time"
    ERROR = "error"


UNRESOLVED_OUTCOMES = frozenset({Outcome.WALL_TIME, Outcome.ERROR, Outcome.MERGER_UNRESOLVED})
