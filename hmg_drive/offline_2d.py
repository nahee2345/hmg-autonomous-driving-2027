"""Basic deterministic synthetic 2D route regression, not CARLA evidence."""
from dataclasses import dataclass
import argparse
import json
import math
from .routing import Edge,LaneGraph
from .path_following import RoutePath,RouteFollower
from .vehicle_2d import Pose,advance

@dataclass(frozen=True)
class Case:
    name:str
    turn:int=0
    offset:float=0.
    yaw_error:float=0.
    initial_speed:float=4.
    limit:float=7.
    duration:float=45.

CASES=(Case('straight'),Case('straight_offset',offset=.5,yaw_error=.05),
       Case('left_curve',turn=1,offset=.3),Case('right_curve',turn=-1,offset=-.3),
       Case('highway_straight',initial_speed=15.,limit=20.,duration=45.))

def build_route(case):
    if case.turn not in (-1,0,1):
        raise ValueError('turn')
    if case.turn:
        radius=30.
        a=Edge('approach','start','via',((0.,0.),(30.,0.)),case.limit)
        arc=tuple((30.+radius*math.sin(i*math.pi/180),
                   case.turn*radius*(1-math.cos(i*math.pi/180))) for i in range(91))
        b=Edge('curve','via','exit',arc,case.limit)
        c=Edge('exit','exit','goal',(arc[-1],(arc[-1][0],arc[-1][1]+case.turn*60.)),case.limit)
        return LaneGraph([a,b,c]).route('start','goal',via=('via','exit'))
    length=400. if case.limit>10. else 120.
    a=Edge('first','start','via',((0.,0.),(length/2,0.)),case.limit)
    b=Edge('second','via','goal',((length/2,0.),(length,0.)),case.limit)
    return LaneGraph([a,b]).route('start','goal',via=('via',))

def run(case,dt=.05):
    path=RoutePath(build_route(case))
    follower=RouteFollower(path)
    pose=Pose(0.,case.offset,case.yaw_error,case.initial_speed)
    max_offset=0.
    invalid=0
    errors=[]
    max_speed=pose.speed_mps
    checkpoints=set()
    trace=[]
    for k in range(math.ceil(case.duration/dt)):
        cmd,m=follower.step(pose,dt)
        max_offset=max(max_offset,m.distance_m)
        errors.append(m.distance_m*m.distance_m)
        invalid+=int(not m.valid)
        for i,s in enumerate(path.edge_end_m[:-1]):
            if follower.progress_m>=s:
                checkpoints.add(i)
        if k%10==0:
            trace.append([round(k*dt,3),round(pose.x_m,5),round(pose.y_m,5),round(pose.speed_mps,5),round(follower.progress_m,5)])
        pose=advance(pose,cmd,dt,follower.planner.cfg)
        max_speed=max(max_speed,pose.speed_mps)
    end=path.segments[-1]
    overshoot=(pose.x_m-end.b[0])*math.cos(end.heading)+(pose.y_m-end.b[1])*math.sin(end.heading)
    distance_to_goal=math.hypot(pose.x_m-end.b[0],pose.y_m-end.b[1])
    complete=(distance_to_goal<=5. and pose.speed_mps<=.2 and overshoot<=.1 and len(checkpoints)==len(path.edge_end_m)-1 and path.length_m-follower.progress_m<=5.)
    passed=complete and invalid==0 and max_offset<=1.0 and max_speed<=max(case.limit,case.initial_speed)+1e-6
    return dict(name=case.name,passed=passed,completed=complete,invalid_matches=invalid,
        max_center_error_m=max_offset,rms_center_error_m=math.sqrt(sum(errors)/len(errors)),
        final_speed_mps=pose.speed_mps,goal_distance_m=distance_to_goal,overshoot_m=overshoot,
        waypoints_passed=len(checkpoints),waypoints_total=len(path.edge_end_m)-1,max_speed_mps=max_speed,trace=trace)

def evaluate():
    results=[run(case) for case in CASES]
    return dict(evidence='synthetic_2d_kinematic_only',scenario_count=len(results),passed=sum(r['passed'] for r in results),results=results)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output')
    args=p.parse_args()
    report=evaluate()
    print(json.dumps({**report,'results':[{k:v for k,v in r.items() if k!='trace'} for r in report['results']]},indent=2,allow_nan=False))
    if args.output:
        with open(args.output,'w',encoding='utf-8') as f:
            json.dump(report,f,indent=2,allow_nan=False)
    return int(report['passed']!=report['scenario_count'])

if __name__=='__main__':
    raise SystemExit(main())
