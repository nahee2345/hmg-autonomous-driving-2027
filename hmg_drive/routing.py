"""Directed offline lane-graph routing. No CARLA/map dependencies."""
from dataclasses import dataclass
import heapq
import math

Point = tuple[float, float]

@dataclass(frozen=True)
class Edge:
    id: str
    source: str
    target: str
    points: tuple[Point, ...]
    speed_mps: float

    def __post_init__(self):
        if not self.id or not self.source or not self.target or self.source == self.target:
            raise ValueError("invalid edge identity")
        if not math.isfinite(self.speed_mps) or self.speed_mps <= 0:
            raise ValueError("invalid speed")
        if len(self.points) < 2 or any(len(p) != 2 or not all(math.isfinite(x) for x in p) for p in self.points):
            raise ValueError("invalid geometry")
        if any(math.dist(a,b) <= 1e-9 for a,b in zip(self.points,self.points[1:])):
            raise ValueError("zero-length segment")

    @property
    def length_m(self):
        return sum(math.dist(a,b) for a,b in zip(self.points,self.points[1:]))

    def sample(self, distance_m: float) -> tuple[float,float,float]:
        """Return x,y,heading at arclength; clamp at both ends."""
        if not math.isfinite(distance_m):
            raise ValueError("invalid arclength")
        remaining = max(0., min(self.length_m, distance_m))
        for a,b in zip(self.points,self.points[1:]):
            length = math.dist(a,b)
            if remaining <= length + 1e-9:
                t = min(1.,remaining/length)
                return a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]),math.atan2(b[1]-a[1],b[0]-a[0])
            remaining -= length
        raise RuntimeError("invalid geometry")

class NoRoute(ValueError):
    pass

class LaneGraph:
    def __init__(self, edges):
        self.edges = {}
        self.outgoing = {}
        self.nodes = {}
        for edge in edges:
            if edge.id in self.edges:
                raise ValueError("duplicate edge")
            for node, point in ((edge.source,edge.points[0]),(edge.target,edge.points[-1])):
                if node in self.nodes and math.dist(self.nodes[node],point) > 1e-6:
                    raise ValueError("inconsistent node position")
                self.nodes[node] = point
            self.edges[edge.id] = edge
            self.outgoing.setdefault(edge.source,[]).append(edge)
        for edges_at_node in self.outgoing.values():
            edges_at_node.sort(key=lambda edge:edge.id)

    def route(self, start: str, goal: str, via=(), blocked=()) -> tuple[Edge,...]:
        """Travel-time shortest directed path through ordered waypoint nodes."""
        blocked = frozenset(blocked)
        if not blocked <= self.edges.keys():
            raise ValueError("unknown blocked edge")
        checkpoints = (start,*via,goal)
        if any(node not in self.nodes for node in checkpoints):
            raise NoRoute("unknown checkpoint")
        result = []
        for source,target in zip(checkpoints,checkpoints[1:]):
            result.extend(self._leg(source,target,blocked))
        return tuple(result)

    def _leg(self,start,goal,blocked):
        heap = [(0.,(),start)]
        best = {start:(0.,())}
        while heap:
            cost,path,node = heapq.heappop(heap)
            if best.get(node) != (cost,path):
                continue
            if node == goal:
                return tuple(self.edges[e] for e in path)
            for e in self.outgoing.get(node,()):
                if e.id in blocked:
                    continue
                candidate = (cost+e.length_m/e.speed_mps, path+(e.id,))
                if e.target not in best or candidate < best[e.target]:
                    best[e.target] = candidate
                    heapq.heappush(heap,(*candidate,e.target))
        raise NoRoute(f"no route from {start} to {goal}")

def preview(route, distance_m: float, offsets_m) -> tuple[tuple[float,float,float],...]:
    """Sample route ahead in order. Caller tracks route arclength, not nearest junction."""
    route = tuple(route)
    if not route or not math.isfinite(distance_m) or distance_m < 0:
        raise ValueError("invalid route/progress")
    if any(a.target != b.source or math.dist(a.points[-1],b.points[0]) > 1e-6 for a,b in zip(route,route[1:])):
        raise ValueError("disconnected route")
    result = []
    for offset in offsets_m:
        if not math.isfinite(offset) or offset < 0:
            raise ValueError("invalid lookahead")
        remaining = distance_m+offset
        for i, e in enumerate(route):
            if remaining <= e.length_m or i == len(route)-1:
                result.append(e.sample(remaining))
                break
            remaining -= e.length_m
    return tuple(result)
