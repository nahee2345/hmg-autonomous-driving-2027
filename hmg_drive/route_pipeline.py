"""Synthetic integration of snapshot, localization, road observation and route control."""
from dataclasses import dataclass,replace
import math
from .contracts import RoadState,Command
from .localization import Localizer,Estimate
from .path_following import RouteFollower,Match
from .pipeline import Observation
from .sensors import Snapshot,nonnegative

@dataclass(frozen=True)
class Decision:
    tick:int
    stamp_s:float
    expires_s:float
    command:Command
    estimate:Estimate|None
    match:Match|None
    ready:bool

class RoutePipeline:
    def __init__(self,follower:RouteFollower,perceive,localizer=None,recovery_ticks=3,period_s=.05):
        if type(recovery_ticks) is not int or recovery_ticks<1 or not nonnegative(period_s) or not 0<period_s<=.1:
            raise ValueError('pipeline config')
        self.follower=follower
        self.perceive=perceive
        self.localizer=localizer or Localizer()
        self.recovery_ticks=recovery_ticks
        self.period=period_s
        self.reset()
    def reset(self):
        self.localizer.reset()
        self.follower.reset()
        self.last=None
        self.good=0
    def step(self,s:Snapshot)->Decision:
        def stop(reason,est=None,match=None,clear=True):
            if clear: self.good=0
            return Decision(s.tick,s.stamp_s,s.stamp_s+self.period,self.follower.planner.stop(reason),est,match,False)
        if type(s.tick) is not int or s.tick<0 or not nonnegative(s.stamp_s):
            raise ValueError('invalid clock')
        if self.last is not None and (s.tick<=self.last[0] or s.stamp_s<=self.last[1]):
            return stop('replayed_snapshot')
        self.last=(s.tick,s.stamp_s)
        try:
            est=self.localizer.update(s)
            if not s.healthy or not est.valid:
                return stop('localization_unavailable',est)
            obs=self.perceive(s)
            if not isinstance(obs,Observation) or obs.tick!=s.tick or not math.isclose(obs.stamp_s,s.stamp_s,abs_tol=1e-9,rel_tol=0.) or not isinstance(obs.road,RoadState):
                return stop('observation_mismatch',est)
            obs.road.validate()
            if not nonnegative(s.required_age_s):
                return stop('invalid_snapshot_age',est)
            if abs(obs.road.speed_mps-est.pose.speed_mps)>.5:
                return stop('speed_mismatch',est)
            road=replace(obs.road,perception_age_s=max(obs.road.perception_age_s,s.required_age_s))
            cmd,match=self.follower.step(est.pose,self.period,road)
            if not match.valid or not road.route_valid or road.perception_age_s>self.follower.planner.cfg.stale_s:
                return stop('route_or_road_unavailable',est,match)
            cfg=self.follower.planner.cfg
            if not all(math.isfinite(v) for v in (cmd.target_speed_mps,cmd.acceleration_mps2,cmd.steering_rad)) or not 0<=cmd.target_speed_mps or not -cfg.max_brake_mps2<=cmd.acceleration_mps2<=cfg.max_accel_mps2 or abs(cmd.steering_rad)>cfg.steering_limit_rad:
                return stop('invalid_command',est,match)
            self.good+=1
            if self.good<self.recovery_ticks:
                return stop('recovery_hold',est,match,clear=False)
            return Decision(s.tick,s.stamp_s,s.stamp_s+self.period,cmd,est,match,True)
        except Exception:
            return stop('pipeline_error')
    def command_at(self,d:Decision,now:float)->Command:
        """Reject expired/future/superseded output. Adapter must call each tick."""
        if not nonnegative(now) or not d.stamp_s<=now<d.expires_s or self.last!=(d.tick,d.stamp_s):
            return self.follower.planner.stop('command_expired')
        return d.command
