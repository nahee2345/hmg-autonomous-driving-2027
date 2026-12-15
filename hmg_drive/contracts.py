from dataclasses import dataclass
from enum import Enum
import math

class Signal(Enum):
    NOT_APPLICABLE = 'not_applicable'
    UNKNOWN = 'unknown'
    RED = 'red'
    YELLOW = 'yellow'
    GREEN = 'green'

@dataclass(frozen=True)
class RoadState:
    # SI units; distances are nonnegative, measured along the intended route.
    speed_mps: float
    speed_limit_mps: float
    lane_error_m: float = 0.0
    heading_error_rad: float = 0.0
    curvature_inv_m: float = 0.0
    signal: Signal = Signal.NOT_APPLICABLE
    stop_line_m: float | None = None
    lead_gap_m: float | None = None  # bumper-to-bumper on current path
    lead_speed_mps: float | None = None
    crossing_conflict_m: float | None = None
    destination_m: float | None = None
    perception_age_s: float = 0.0
    route_valid: bool = True

    def validate(self):
        for name in ('speed_mps', 'speed_limit_mps', 'perception_age_s'):
            if getattr(self, name) is None:
                raise ValueError(name)
        if type(self.route_valid) is not bool:
            raise ValueError('route_valid')
        for name in ('speed_mps','speed_limit_mps','perception_age_s','stop_line_m','lead_gap_m','lead_speed_mps','crossing_conflict_m','destination_m'):
            value = getattr(self,name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(name)
        for name in ('lane_error_m','heading_error_rad','curvature_inv_m'):
            if not math.isfinite(getattr(self,name)):
                raise ValueError(name)
        if not isinstance(self.signal, Signal):
            raise ValueError('signal')
        if (self.lead_gap_m is None) != (self.lead_speed_mps is None):
            raise ValueError('incomplete lead observation')

@dataclass(frozen=True)
class Command:
    target_speed_mps: float
    acceleration_mps2: float
    steering_rad: float
    reason: str
