"""Ordered route projection, bounded progress and baseline control connection."""
from dataclasses import dataclass, replace
import math
from .routing import Edge
from .vehicle_2d import Pose, wrap_angle
from .contracts import RoadState, Command
from .baseline import Baseline

@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    a: tuple[float,float]
    b: tuple[float,float]
    heading: float
    speed_limit: float
    edge_id: str

@dataclass(frozen=True)
class Match:
    progress_m: float
    lateral_m: float
    heading_error_rad: float
    distance_m: float
    curvature_inv_m: float
    speed_limit_mps: float
    valid: bool

class RoutePath:
    def __init__(self,route:tuple[Edge,...]):
        if not route:
            raise ValueError('empty route')
        if any(a.target!=b.source or math.dist(a.points[-1],b.points[0])>1e-6 for a,b in zip(route,route[1:])):
            raise ValueError('disconnected route')
        segments=[]
        s=0.
        ends=[]
        for edge in route:
            for a,b in zip(edge.points,edge.points[1:]):
                length=math.dist(a,b)
                segments.append(Segment(s,s+length,a,b,math.atan2(b[1]-a[1],b[0]-a[0]),edge.speed_mps,edge.id))
                s+=length
            ends.append(s)
        self.segments=tuple(segments)
        self.length_m=s
        self.edge_end_m=tuple(ends)

    def at(self,s):
        if not math.isfinite(s):
            raise ValueError('invalid progress')
        s=max(0.,min(self.length_m,s))
        return next((seg for seg in self.segments if seg.end_s>s),self.segments[-1])

    def curvature(self,s):
        lo=max(0.,s-2.)
        hi=min(self.length_m,s+2.)
        return wrap_angle(self.at(hi).heading-self.at(lo).heading)/max(hi-lo,1e-6)

    def project(self,pose:Pose,lower:float,upper:float,max_offset_m=1.5,max_heading_rad=1.0):
        if not all(math.isfinite(x) for x in (lower,upper,max_offset_m,max_heading_rad)) or not 0<=lower<=upper<=self.length_m or max_offset_m<=0 or not 0<max_heading_rad<=math.pi:
            raise ValueError('invalid projection window')
        candidates=[]
        for seg in self.segments:
            lo=max(lower,seg.start_s)
            hi=min(upper,seg.end_s)
            if lo>hi:
                continue
            ux,uy=math.cos(seg.heading),math.sin(seg.heading)
            px,py=pose.x_m-seg.a[0],pose.y_m-seg.a[1]
            along=max(lo-seg.start_s,min(hi-seg.start_s,px*ux+py*uy))
            dx,dy=px-along*ux,py-along*uy
            error=wrap_angle(pose.yaw_rad-seg.heading)
            distance=math.hypot(dx,dy)
            candidates.append((distance,abs(error),seg.start_s+along,dx*(-uy)+dy*ux,error,seg.speed_limit))
        distance,_,s,lateral,error,limit=min(candidates)
        return Match(s,lateral,error,distance,self.curvature(s),limit,distance<=max_offset_m and abs(error)<=max_heading_rad)

class RouteFollower:
    """No global relocalization: invalid route match must be handled by a higher layer."""
    def __init__(self,path:RoutePath,planner=None):
        self.path=path
        self.planner=planner or Baseline()
        self.reset()

    def reset(self):
        self.progress_m=0.
        self.previous_pose=None

    def step(self,pose:Pose,dt:float,road:RoadState|None=None)->tuple[Command,Match]:
        if not math.isfinite(dt) or not 0<dt<=.1:
            raise ValueError('invalid timestep')
        # Limit progress to local neighborhood, not arbitrary nearest branch.
        motion=0. if self.previous_pose is None else math.hypot(pose.x_m-self.previous_pose.x_m,pose.y_m-self.previous_pose.y_m)
        upper=min(self.path.length_m,self.progress_m+(5. if self.previous_pose is None else max(1.,pose.speed_mps*dt+1.)))
        lower=max(0.,self.progress_m-1.)
        m=self.path.project(pose,lower,upper)
        if self.previous_pose is not None and motion>max(2.,pose.speed_mps*dt+1.5):
            m=replace(m,valid=False)
        if not m.valid:
            return self.planner.stop('route_match_invalid'),m
        self.progress_m=max(self.progress_m,m.progress_m)
        self.previous_pose=pose
        # Anticipate lower speed limits and curves in the next 40 m.
        cfg=self.planner.cfg
        limit=m.speed_limit_mps
        for d in range(0,41,2):
            s=min(self.path.length_m,self.progress_m+d)
            k=abs(self.path.curvature(s))
            ahead=min(self.path.at(s).speed_limit,math.sqrt(cfg.lateral_accel_mps2/max(k,1e-9)))
            limit=min(limit,math.sqrt(ahead*ahead+2*cfg.comfortable_brake_mps2*max(0.,d-pose.speed_mps*cfg.latency_s)))
        if road is None:
            road=RoadState(pose.speed_mps,limit)
        else:
            try:
                road.validate()
            except (ValueError,TypeError):
                return self.planner.stop('invalid_input'),m
            limit=min(limit,road.speed_limit_mps)
        destination=self.path.length_m-self.progress_m
        if road.destination_m is not None:
            destination=min(destination,road.destination_m)
        state=replace(road,speed_mps=pose.speed_mps,speed_limit_mps=limit,
            lane_error_m=m.lateral_m,heading_error_rad=m.heading_error_rad,
            curvature_inv_m=m.curvature_inv_m,destination_m=destination,
            route_valid=road.route_valid and m.valid)
        return self.planner.step(state),m
