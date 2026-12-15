"""Synthetic planar GNSS/IMU/ego-speed fusion, not a calibrated EKF.
GNSS is already in local map XY at the rear axle; IMU is aligned to ego.
No geodetic conversion, lever arm, roll/pitch, or raw CARLA decoder here.
"""
from dataclasses import dataclass
import math
from .vehicle_2d import Pose,wrap_angle
from .sensors import Snapshot,nonnegative

@dataclass(frozen=True)
class GnssFix:
    x_m: float
    y_m: float
    sigma_m: float
    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.x_m,self.y_m,self.sigma_m)) or self.sigma_m<=0:
            raise ValueError('invalid GNSS fix')

@dataclass(frozen=True)
class ImuReading:
    yaw_rate_rad_s: float
    heading_rad: float
    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.yaw_rate_rad_s,self.heading_rad)):
            raise ValueError('invalid IMU')

@dataclass(frozen=True)
class EgoSpeed:
    speed_mps: float
    def __post_init__(self):
        if not nonnegative(self.speed_mps):
            raise ValueError('invalid speed')

@dataclass(frozen=True)
class Estimate:
    pose: Pose | None
    valid: bool
    reason: str
    gnss_age_s: float | None
    position_bound_m: float | None

class Localizer:
    """Complementary filter with bounded dead reckoning and explicit loss.
    Fresh IMU and ego speed are mandatory. GNSS can be intermittent.
    Loss beyond max_gap_s requires explicit episode/relocalization reset.
    Position bound is a heuristic quality indicator, not covariance.
    """
    def __init__(self,gnss='gnss',imu='imu',ego='ego',max_gap_s=.25,max_gnss_age_s=1.,
                 max_sigma_m=.5,innovation_m=1.5,position_gain=.35,heading_gain=.15):
        if len({gnss,imu,ego})!=3 or not all(isinstance(n,str) and n for n in (gnss,imu,ego)):
            raise ValueError('sensor names')
        if not all(nonnegative(v) and v>0 for v in (max_gap_s,max_gnss_age_s,max_sigma_m,innovation_m,position_gain,heading_gain)) or position_gain>1 or heading_gain>1:
            raise ValueError('localizer config')
        self.names=(gnss,imu,ego)
        self.max_gap=max_gap_s
        self.max_age=max_gnss_age_s
        self.max_sigma=max_sigma_m
        self.innovation=innovation_m
        self.pg=position_gain
        self.hg=heading_gain
        self.reset()
    def reset(self):
        self.pose=None
        self.stamp=None
        self.last_tick=None
        self.last_fix=None
        self.last_sigma=None
        self.latched=False
    def result(self,now,valid,reason):
        age=None if self.last_fix is None else max(0.,now-self.last_fix)
        bound=None if age is None else self.last_sigma+.5*age
        return Estimate(self.pose,valid,reason,age,bound)
    def update(self,s:Snapshot)->Estimate:
        now=s.stamp_s
        if not nonnegative(now) or type(s.tick) is not int or s.tick<0:
            raise ValueError('invalid snapshot time')
        if self.last_tick is not None and s.tick<=self.last_tick:
            return self.result(now,False,'replay')
        self.last_tick=s.tick
        if self.latched:
            return self.result(now,False,'relocalization_required')
        if self.stamp is not None and (now<=self.stamp or now-self.stamp>self.max_gap+1e-9):
            self.latched=True
            return self.result(now,False,'clock_gap')
        if not s.healthy:
            return self.result(now,False,'sensor_unavailable')
        by_name={p.name:p for p in s.packets}
        if len(by_name)!=len(s.packets):
            return self.result(now,False,'duplicate_sensor')
        def fresh(name,kind,frame):
            p=by_name.get(name)
            return p.payload if p and p.tick==s.tick and abs(p.stamp_s-now)<=1e-9 and p.frame_id==frame and isinstance(p.payload,kind) else None
        fix=fresh(self.names[0],GnssFix,'map')
        imu=fresh(self.names[1],ImuReading,'ego')
        ego=fresh(self.names[2],EgoSpeed,'ego')
        if imu is None or ego is None:
            return self.result(now,False,'missing_current_motion')
        good_fix=fix is not None and fix.sigma_m<=self.max_sigma
        if self.pose is None:
            if not good_fix:
                return self.result(now,False,'initial_fix_required')
            self.pose=Pose(fix.x_m,fix.y_m,wrap_angle(imu.heading_rad),ego.speed_mps)
            self.stamp=now
            self.last_fix=now
            self.last_sigma=fix.sigma_m
            return self.result(now,True,'initialized')
        dt=now-self.stamp
        prev=self.pose
        predicted=wrap_angle(prev.yaw_rad+imu.yaw_rate_rad_s*dt)
        heading_error=wrap_angle(imu.heading_rad-predicted)
        if abs(heading_error)>.5:
            return self.result(now,False,'heading_inconsistent')
        yaw=wrap_angle(predicted+self.hg*heading_error)
        mid=prev.yaw_rad+wrap_angle(yaw-prev.yaw_rad)*.5
        distance=(prev.speed_mps+ego.speed_mps)*.5*dt
        x=prev.x_m+distance*math.cos(mid)
        y=prev.y_m+distance*math.sin(mid)
        reason='dead_reckoning'
        if good_fix:
            if math.hypot(fix.x_m-x,fix.y_m-y)<=self.innovation:
                x+=self.pg*(fix.x_m-x)
                y+=self.pg*(fix.y_m-y)
                self.last_fix=now
                self.last_sigma=fix.sigma_m
                reason='fused'
            else:
                reason='gnss_rejected'
        self.pose=Pose(x,y,yaw,ego.speed_mps)
        self.stamp=now
        if now-self.last_fix>self.max_age+1e-9:
            return self.result(now,False,'gnss_timeout')
        return self.result(now,True,reason)
