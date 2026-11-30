"""MSE physics/run options used by the Python-API backend."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from bhns_scatter import constants as c
from bhns_scatter.mse_interface.runtime import MSERuntime


@dataclass(frozen=True)
class MSESettings:
    end_time: float = c.DEFAULT_END_TIME_YR
    n_steps: int = c.DEFAULT_N_STEPS  # Python-side checkpoints, log-spaced from t_first to end_time
    t_first: float = c.DEFAULT_T_FIRST_YR
    NS_model: int = c.DEFAULT_NS_MODEL  # 0: SSE, 1: Ye+19
    ECSNe_model: int = c.DEFAULT_ECSNE_MODEL
    # 1: Maxwellian (separate NS/BH sigma), 2: BH momentum-conserving,
    # 3: Fryer+12 fallback-scaled, 4: Giacobbo & Mapelli 20 (see MSE src/SNe.cpp)
    kick_distribution: int = c.DEFAULT_KICK_DISTRIBUTION
    kick_sigma_NS_km_s: float = c.DEFAULT_KICK_SIGMA_NS_KM_S
    kick_sigma_BH_km_s: float = c.DEFAULT_KICK_SIGMA_BH_KM_S
    include_flybys: bool = False
    verbose_flag: int = c.DEFAULT_VERBOSE_FLAG
    wall_time_max_s: float = c.DEFAULT_WALL_TIME_MAX_S
    compact_collision_radius_factor: float = c.DEFAULT_COMPACT_COLLISION_RADIUS_FACTOR
    runtime: MSERuntime | None = None

    def __post_init__(self):
        if self.kick_distribution not in (0, 1, 2, 3, 4, 5):
            raise ValueError(f"Unknown MSE kick_distribution {self.kick_distribution}")

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.runtime is None:
            del data["runtime"]
        return data

    @classmethod
    def from_dict(cls, d: dict) -> "MSESettings":
        d = dict(d)
        if d.get("runtime") is not None:
            d["runtime"] = MSERuntime(**d["runtime"])
        return cls(**d)
