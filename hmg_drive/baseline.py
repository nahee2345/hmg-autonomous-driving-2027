"""Offline rule-based expert prototype, not an E2E model or a real vehicle controller."""
from dataclasses import dataclass
import math
from .contracts import Command, RoadState, Signal

@dataclass(frozen=True)
class Config:
    wheelbase_m: float = 2.8
    steering_limit_rad: float = 0.5
    comfortable_brake_mps2: float = 2.5
    max_brake_mps2: float = 6.0
    max_accel_mps2: float = 1.8
    lateral_accel_mps2: float = 2.0
    time_gap_s: float = 1.8
    clearance_m: float = 3.0
    latency_s: float = 0.3
    stale_s: float = 0.25

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError('configuration must be positive and finite')
        if self.max_brake_mps2 < self.comfortable_brake_mps2:
            raise ValueError('max brake must exceed comfortable brake')

class Baseline:
    def __init__(self, config: Config = Config()):
        self.cfg = config

    def stop(self, reason: str) -> Command:
        return Command(0., -self.cfg.max_brake_mps2, 0., reason)

    def step(self, s: RoadState) -> Command:
        c = self.cfg
        try:
            s.validate()
        except (ValueError, TypeError):
            return self.stop('invalid_input')
        if not s.route_valid or s.perception_age_s > c.stale_s:
            return self.stop('unavailable_input')
        v = s.speed_mps
        target = s.speed_limit_mps
        reason = 'speed_limit'
        emergency = False
        def limit(speed, why):
            nonlocal target, reason
            if speed < target:
                target, reason = speed, why
        def stop_for(distance, why):
            nonlocal emergency
            available = max(0., distance - c.clearance_m - v*c.latency_s)
            limit(math.sqrt(2*c.comfortable_brake_mps2*available), why)
            if v*v/(2*c.max_brake_mps2) >= available and v > 0:
                emergency = True
        if abs(s.curvature_inv_m) > 1e-6:
            limit(math.sqrt(c.lateral_accel_mps2/abs(s.curvature_inv_m)), 'curve')
        if s.signal in (Signal.RED, Signal.YELLOW, Signal.UNKNOWN):
            if s.stop_line_m is None:
                return self.stop('unknown_stop_line')
            stop_for(s.stop_line_m, 'signal')
        if s.crossing_conflict_m is not None:
            stop_for(s.crossing_conflict_m, 'crossing')
        if s.destination_m is not None:
            stop_for(s.destination_m, 'destination')
        if s.lead_gap_m is not None:
            desired = c.clearance_m + c.time_gap_s*v
            limit(max(0., s.lead_speed_mps + (s.lead_gap_m-desired)/c.time_gap_s), 'following')
            relative_braking = max(0., (v*v-s.lead_speed_mps**2)/(2*c.max_brake_mps2))
            if s.lead_gap_m <= c.clearance_m + v*c.latency_s + relative_braking:
                emergency = True
        steer = math.atan(c.wheelbase_m*s.curvature_inv_m) - s.heading_error_rad - math.atan2(0.8*s.lane_error_m, max(v,1.0))
        steer = max(-c.steering_limit_rad,min(c.steering_limit_rad,steer))
        if emergency:
            return Command(0., -c.max_brake_mps2, steer, 'emergency_brake')
        accel = max(-c.comfortable_brake_mps2,min(c.max_accel_mps2,target-v))
        return Command(target,accel,steer,reason)
