"""Simulator-independent, bounded sensor transport. Payload decoding is separate."""
from dataclasses import dataclass
from enum import Enum
import math

class SensorKind(Enum):
    RGB = 'rgb'
    LIDAR = 'lidar'
    GNSS = 'gnss'
    IMU = 'imu'
    EGO = 'ego'
    RADAR = 'radar'

def nonnegative(v):
    return type(v) in (int,float) and math.isfinite(v) and v >= 0

@dataclass(frozen=True)
class SensorSpec:
    name: str
    kind: SensorKind
    frame_id: str
    max_age_s: float
    required: bool = True

    def __post_init__(self):
        if not self.name or not self.frame_id or not isinstance(self.kind,SensorKind):
            raise ValueError('invalid sensor identity')
        if not nonnegative(self.max_age_s) or self.max_age_s == 0 or type(self.required) is not bool:
            raise ValueError('invalid sensor policy')

@dataclass(frozen=True)
class Packet:
    name: str
    frame_id: str
    tick: int
    stamp_s: float
    payload: object

    def __post_init__(self):
        if not self.name or not self.frame_id or type(self.tick) is not int or self.tick < 0 or not nonnegative(self.stamp_s):
            raise ValueError('invalid packet metadata')
        if self.payload is None:
            raise ValueError('missing payload')

@dataclass(frozen=True)
class Snapshot:
    tick: int
    stamp_s: float
    packets: tuple[Packet,...]
    faults: tuple[str,...]
    required_age_s: float

    @property
    def healthy(self):
        return not self.faults

class Synchronizer:
    """Single-threaded collector; callbacks must serialize or queue externally."""
    def __init__(self,specs,max_skew_s=.10,capacity=32):
        specs=tuple(specs)
        self.specs={s.name:s for s in specs}
        if len(self.specs)!=len(specs) or not any(s.required for s in specs):
            raise ValueError('duplicate sensor or no required sensor')
        if not nonnegative(max_skew_s) or type(capacity) is not int or capacity<1:
            raise ValueError('invalid synchronization config')
        self.max_skew_s=max_skew_s
        self.capacity=capacity
        self.reset()

    def reset(self):
        self.buffers={name:[] for name in self.specs}
        self.last_snapshot=None

    def ingest(self,p:Packet):
        spec=self.specs.get(p.name)
        if spec is None or p.frame_id!=spec.frame_id:
            raise ValueError('unknown sensor or wrong frame')
        buf=self.buffers[p.name]
        if buf and (p.tick<=buf[-1].tick or p.stamp_s<=buf[-1].stamp_s):
            raise ValueError('duplicate or reversed sensor packet')
        buf.append(p)
        del buf[:-self.capacity]

    def snapshot(self,tick:int,stamp_s:float):
        if type(tick) is not int or tick<0 or not nonnegative(stamp_s):
            raise ValueError('invalid clock')
        if self.last_snapshot and (tick<=self.last_snapshot[0] or stamp_s<=self.last_snapshot[1]):
            raise ValueError('non-monotonic snapshot clock; reset on episode change')
        self.last_snapshot=(tick,stamp_s)
        selected=[]
        required=[]
        faults=[]
        for name,spec in self.specs.items():
            p=next((p for p in reversed(self.buffers[name]) if p.tick<=tick and p.stamp_s<=stamp_s),None)
            if p is None or stamp_s-p.stamp_s>spec.max_age_s+1e-9:
                if spec.required:
                    faults.append(f'{name}:missing_or_stale')
                continue
            selected.append(p)
            if spec.required:
                required.append(p)
        if required and max(p.stamp_s for p in required)-min(p.stamp_s for p in required)>self.max_skew_s+1e-9:
            faults.append('required_sensor_skew')
        age=max((stamp_s-p.stamp_s for p in required),default=0.)
        return Snapshot(tick,stamp_s,tuple(selected),tuple(faults),age)
