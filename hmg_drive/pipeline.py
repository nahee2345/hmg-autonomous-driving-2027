"""Integration boundary for the synthetic expert. No raw sensor perception here."""
from dataclasses import dataclass, replace
from typing import Protocol
import math
from .baseline import Baseline
from .contracts import RoadState, Command
from .sensors import Snapshot, nonnegative

@dataclass(frozen=True)
class Observation:
    tick: int
    stamp_s: float
    road: RoadState

class Perception(Protocol):
    def __call__(self, snapshot: Snapshot) -> Observation: ...

class ExpertPipeline:
    """Fail closed on input faults. A fresh successful observation is needed to resume."""
    def __init__(self,perceive:Perception,planner=None):
        self.perceive=perceive
        self.planner=planner if planner is not None else Baseline()
        self.reset()

    def reset(self):
        self.last=None

    def step(self,s:Snapshot)->Command:
        if type(s.tick) is not int or s.tick<0 or not nonnegative(s.stamp_s):
            return self.planner.stop('invalid_snapshot')
        if self.last and (s.tick<=self.last[0] or s.stamp_s<=self.last[1]):
            return self.planner.stop('replayed_snapshot')
        self.last=(s.tick,s.stamp_s)
        if not s.healthy or not nonnegative(s.required_age_s):
            return self.planner.stop('sensor_unavailable')
        try:
            obs=self.perceive(s)
            if not isinstance(obs,Observation) or type(obs.tick) is not int or obs.tick!=s.tick or not nonnegative(obs.stamp_s) or not math.isclose(obs.stamp_s,s.stamp_s,rel_tol=0.,abs_tol=1e-9):
                return self.planner.stop('observation_mismatch')
            if not isinstance(obs.road,RoadState):
                return self.planner.stop('invalid_observation')
            obs.road.validate()
            road=replace(obs.road,perception_age_s=max(obs.road.perception_age_s,s.required_age_s))
            cmd=self.planner.step(road)
            if not all(math.isfinite(v) for v in (cmd.target_speed_mps,cmd.acceleration_mps2,cmd.steering_rad)):
                return self.planner.stop('invalid_command')
            return cmd
        except Exception:
            # Do not emit an old command when the perception or planner fails.
            return self.planner.stop('pipeline_error')
