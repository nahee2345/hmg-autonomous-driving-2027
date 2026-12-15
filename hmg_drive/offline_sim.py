"""Deterministic 1-D synthetic closed loop; no sensors, lateral physics or CARLA."""
from dataclasses import dataclass, asdict
import argparse
import json
import math
from .baseline import Baseline
from .contracts import RoadState, Signal

@dataclass(frozen=True)
class Scenario:
    name: str
    initial_speed: float = 8.
    speed_limit: float = 12.
    duration_s: float = 30.
    destination_m: float = 100.
    stop_line_m: float | None = None
    green_at_s: float | None = None
    obstacle_m: float | None = None
    obstacle_clears_s: float | None = None
    stale_at_s: float | None = None

def run(s: Scenario, dt: float = .05) -> dict:
    if not math.isfinite(dt) or dt <= 0 or dt > .1:
        raise ValueError("dt must be in (0,0.1]")
    if any(not math.isfinite(v) or v < 0 for v in (s.initial_speed,s.speed_limit,s.duration_s,s.destination_m)):
        raise ValueError("invalid scenario")
    for v in (s.stop_line_m,s.green_at_s,s.obstacle_m,s.obstacle_clears_s,s.stale_at_s):
        if v is not None and (not math.isfinite(v) or v < 0):
            raise ValueError("invalid event")
    planner = Baseline()
    x,v = 0.,s.initial_speed
    red_violation = collision = destination_overshoot = False
    min_obstacle_gap = None
    max_speed = v
    emergency_steps = 0
    for k in range(math.ceil(s.duration_s/dt)):
        t = k*dt
        red = s.stop_line_m is not None and (s.green_at_s is None or t < s.green_at_s)
        obstacle = s.obstacle_m is not None and (s.obstacle_clears_s is None or t < s.obstacle_clears_s)
        stale = s.stale_at_s is not None and t >= s.stale_at_s
        state = RoadState(v,s.speed_limit,signal=Signal.RED if red else Signal.NOT_APPLICABLE,
            stop_line_m=max(0.,s.stop_line_m-x) if red else None,
            lead_gap_m=max(0.,s.obstacle_m-x) if obstacle else None,
            lead_speed_mps=0. if obstacle else None,
            destination_m=max(0.,s.destination_m-x),
            perception_age_s=1. if stale else 0.)
        cmd = planner.step(state)
        emergency_steps += int(cmd.reason == 'emergency_brake')
        h = min(dt,s.duration_s-t)
        new_v = max(0.,v+cmd.acceleration_mps2*h)
        # Integrate acceleration, accounting for stopping mid-step.
        motion_t = min(h, v/-cmd.acceleration_mps2) if cmd.acceleration_mps2 < 0 else h
        new_x = x+v*motion_t+.5*cmd.acceleration_mps2*motion_t**2
        if red and new_x >= s.stop_line_m:
            red_violation = True
        if obstacle:
            gap = s.obstacle_m-new_x
            min_obstacle_gap = gap if min_obstacle_gap is None else min(gap,min_obstacle_gap)
            collision |= gap <= 0.
        destination_overshoot |= new_x > s.destination_m
        x,v = new_x,new_v
        max_speed = max(max_speed,v)
    return dict(name=s.name,final_x_m=x,final_speed_mps=v,completed=0 <= s.destination_m-x <= 5 and v <= .2,
        collision=collision,red_violation=red_violation,destination_overshoot=destination_overshoot,
        min_obstacle_gap_m=min_obstacle_gap,max_speed_mps=max_speed,emergency_steps=emergency_steps)

CASES = (
    (Scenario('clear_route'),True),
    (Scenario('red_hold',stop_line_m=40.),False),
    (Scenario('red_then_green',stop_line_m=40.,green_at_s=12.,duration_s=40.),True),
    (Scenario('static_obstacle',obstacle_m=45.),False),
    (Scenario('obstacle_clears',obstacle_m=45.,obstacle_clears_s=12.,duration_s=40.),True),
    (Scenario('sensor_stale',stale_at_s=2.),False),
    (Scenario('highway',initial_speed=20.,speed_limit=25.,destination_m=400.,duration_s=45.),True),
)

def evaluate():
    results = []
    for s, expected_complete in CASES:
        result = run(s)
        result['expected_complete'] = expected_complete
        result['passed'] = (not any(result[k] for k in ('collision','red_violation','destination_overshoot'))
            and result['completed'] == expected_complete and result['final_speed_mps'] <= .2
            and result['max_speed_mps'] <= max(s.initial_speed,s.speed_limit)+1e-6)
        results.append(result)
    return {'evidence':'synthetic_1d_only','scenario_count':len(results),'passed':sum(r['passed'] for r in results),'results':results}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output')
    args = p.parse_args()
    report = evaluate()
    content = json.dumps(report,indent=2,allow_nan=False)
    print(content)
    if args.output:
        with open(args.output,'w',encoding='utf-8') as f:
            f.write(content+'\n')
    return int(report['passed'] != report['scenario_count'])

if __name__ == '__main__':
    raise SystemExit(main())
