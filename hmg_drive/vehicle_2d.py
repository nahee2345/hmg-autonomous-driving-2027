"""Synthetic rear-axle bicycle model, XY right handed, positive yaw/steer left.
No tire slip, steering actuator, collision geometry or real vehicle claim.
"""
from dataclasses import dataclass
import math
from .baseline import Config
from .contracts import Command

def wrap_angle(angle):
    return math.atan2(math.sin(angle),math.cos(angle))

@dataclass(frozen=True)
class Pose:
    x_m: float
    y_m: float
    yaw_rad: float
    speed_mps: float

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.x_m,self.y_m,self.yaw_rad,self.speed_mps)) or self.speed_mps<0:
            raise ValueError('invalid pose')

def advance(pose:Pose,cmd:Command,dt:float,cfg:Config=Config())->Pose:
    if not math.isfinite(dt) or not 0<dt<=.1:
        raise ValueError('invalid timestep')
    if not all(math.isfinite(v) for v in (cmd.acceleration_mps2,cmd.steering_rad,cmd.target_speed_mps)) or cmd.target_speed_mps<0:
        raise ValueError('invalid command')
    if not -cfg.max_brake_mps2<=cmd.acceleration_mps2<=cfg.max_accel_mps2 or abs(cmd.steering_rad)>cfg.steering_limit_rad:
        raise ValueError('command outside model limits')
    a=cmd.acceleration_mps2
    motion_dt=min(dt,pose.speed_mps/-a) if a<0 else dt
    distance=pose.speed_mps*motion_dt+.5*a*motion_dt**2
    curvature=math.tan(cmd.steering_rad)/cfg.wheelbase_m
    dyaw=distance*curvature
    if abs(curvature)<1e-10:
        dx=distance*math.cos(pose.yaw_rad)
        dy=distance*math.sin(pose.yaw_rad)
    else:
        dx=(math.sin(pose.yaw_rad+dyaw)-math.sin(pose.yaw_rad))/curvature
        dy=(math.cos(pose.yaw_rad)-math.cos(pose.yaw_rad+dyaw))/curvature
    return Pose(pose.x_m+dx,pose.y_m+dy,wrap_angle(pose.yaw_rad+dyaw),max(0.,pose.speed_mps+a*dt))
