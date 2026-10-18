"""Online gravity-field learning from publicly visible shot paths."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

CELL_SIZE = 100.0
REGION_SIZE = 200.0
MAX_ACCELERATION = 8.0
MIN_SOURCE_ACCELERATION = 0.08
PLANET_PLAYER_CLEARANCE = 50.0


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class PlanetRegion:
    x: float
    y: float
    supporting_paths: int
    ray_intersections: int
    near_spawn: bool


@dataclass(slots=True)
class AccelerationCell:
    """Mutable running average for noisy path-curvature samples."""

    count: int = 0
    x_total: float = 0.0
    y_total: float = 0.0
    path_ids: set[int] = field(default_factory=set)
    position_x_total: float = 0.0
    position_y_total: float = 0.0
    squared_acceleration_total: float = 0.0

    def add(self, position: Point, acceleration: Point) -> None:
        self.count += 1
        self.x_total += acceleration.x
        self.y_total += acceleration.y
        self.position_x_total += position.x
        self.position_y_total += position.y
        self.squared_acceleration_total += acceleration.x ** 2 + acceleration.y ** 2

    @property
    def position(self) -> Point:
        return Point(self.position_x_total / self.count, self.position_y_total / self.count)

    @property
    def consistency(self) -> float:
        magnitude_squared = (self.x_total / self.count) ** 2 + (self.y_total / self.count) ** 2
        variance = max(0.0, self.squared_acceleration_total / self.count - magnitude_squared)
        return 1.0 / (1.0 + variance / (magnitude_squared + 0.01))


@dataclass(slots=True)
class GravityField:
    """A bounded-resolution local force map learned from completed shots."""

    cells: dict[tuple[int, int], AccelerationCell] = field(default_factory=dict)
    samples: int = 0
    paths_seen: int = 0
    acceleration_cache: dict[tuple[int, int], tuple[float, float, float]] = field(default_factory=dict)

    @property
    def coverage(self) -> int:
        return len(self.cells)

    def observe_path(self, path: tuple[Point, ...]) -> int:
        """Estimate frame-level acceleration using central position differences."""
        before = self.samples
        self.acceleration_cache.clear()
        path_id = self.paths_seen
        self.paths_seen += 1
        for previous, current, following in zip(path[:-3], path[1:-2], path[2:-1]):
            ax = following.x - 2.0 * current.x + previous.x
            ay = following.y - 2.0 * current.y + previous.y
            if math.hypot(ax, ay) > MAX_ACCELERATION:
                continue
            cell = (math.floor(current.x / CELL_SIZE), math.floor(current.y / CELL_SIZE))
            sample = self.cells.setdefault(cell, AccelerationCell())
            sample.add(current, Point(ax, ay))
            sample.path_ids.add(path_id)
            self.samples += 1
        return self.samples - before

    def clear(self) -> None:
        self.cells.clear()
        self.samples = 0
        self.paths_seen = 0
        self.acceleration_cache.clear()

    def planet_regions(self, player_positions: tuple[Point, ...]) -> tuple[PlanetRegion, ...]:
        """Find coarse attractor regions where independent path-curvature rays converge."""
        sources: list[tuple[Point, float, float, set[int]]] = []
        for sample in self.cells.values():
            if len(sample.path_ids) < 2 or sample.consistency < 0.5:
                continue
            ax = sample.x_total / sample.count
            ay = sample.y_total / sample.count
            magnitude = math.hypot(ax, ay)
            if magnitude < MIN_SOURCE_ACCELERATION:
                continue
            center = sample.position
            sources.append((center, ax / magnitude, ay / magnitude, sample.path_ids))

        votes: dict[tuple[int, int], tuple[set[int], int, float, float]] = {}
        for source_index, (point, dx, dy, path_ids) in enumerate(sources):
            for other, ox, oy, other_paths in sources[source_index + 1 :]:
                if len(path_ids | other_paths) < 3:
                    continue
                denominator = dx * oy - dy * ox
                if abs(denominator) < 0.1:
                    continue
                offset_x, offset_y = other.x - point.x, other.y - point.y
                distance = (offset_x * oy - offset_y * ox) / denominator
                other_distance = (offset_x * dy - offset_y * dx) / denominator
                if distance <= 0.0 or other_distance <= 0.0:
                    continue
                x, y = point.x + distance * dx, point.y + distance * dy
                if x < 0.0 or x > 1885.0 or y < 0.0 or y > 1060.0:
                    continue
                if any(
                    math.hypot(x - player.x, y - player.y) <= PLANET_PLAYER_CLEARANCE
                    for player in player_positions
                ):
                    continue
                region = (math.floor(x / REGION_SIZE), math.floor(y / REGION_SIZE))
                supporting_paths, intersections, x_total, y_total = votes.setdefault(region, (set(), 0, 0.0, 0.0))
                supporting_paths.update(path_ids | other_paths)
                votes[region] = supporting_paths, intersections + 1, x_total + x, y_total + y

        regions = [
            PlanetRegion(
                x_total / intersections,
                y_total / intersections,
                len(paths),
                intersections,
                any(
                    math.hypot(x_total / intersections - player.x, y_total / intersections - player.y)
                    <= PLANET_PLAYER_CLEARANCE + CELL_SIZE
                    for player in player_positions
                ),
            )
            for paths, intersections, x_total, y_total in votes.values()
            if len(paths) >= 3 and intersections >= 3
        ]
        regions.sort(key=lambda region: (region.supporting_paths, region.ray_intersections), reverse=True)
        distinct: list[PlanetRegion] = []
        for region in regions:
            if all(math.hypot(region.x - item.x, region.y - item.y) > REGION_SIZE for item in distinct):
                distinct.append(region)
        return tuple(distinct)

    def acceleration_at(self, point: Point) -> tuple[float, float, float]:
        """Memoize the smoothed field on a 20-unit grid while evaluating shot candidates."""
        key = (math.floor(point.x / 20.0), math.floor(point.y / 20.0))
        cached = self.acceleration_cache.get(key)
        if cached is None:
            cached = self._estimate_at(Point((key[0] + 0.5) * 20, (key[1] + 0.5) * 20))
            self.acceleration_cache[key] = cached
        return cached

    def _estimate_at(self, point: Point) -> tuple[float, float, float]:
        """Return smoothed acceleration and a 0..1 confidence estimate."""
        cell_x = math.floor(point.x / CELL_SIZE)
        cell_y = math.floor(point.y / CELL_SIZE)
        weighted_x = weighted_y = total_weight = confidence_weight = 0.0
        for x_index in range(cell_x - 2, cell_x + 3):
            for y_index in range(cell_y - 2, cell_y + 3):
                sample = self.cells.get((x_index, y_index))
                if sample is None:
                    continue
                center_x, center_y = sample.position.x, sample.position.y
                distance_sq = (point.x - center_x) ** 2 + (point.y - center_y) ** 2
                kernel = 1.0 / (1.0 + distance_sq / (CELL_SIZE * CELL_SIZE))
                weight = min(sample.count, 20) * kernel * sample.consistency
                weighted_x += sample.x_total / sample.count * weight
                weighted_y += sample.y_total / sample.count * weight
                total_weight += weight
                confidence_weight += kernel * sample.consistency * min(1.0, sample.count / 3.0)
        if total_weight == 0.0:
            return 0.0, 0.0, 0.0
        confidence = min(1.0, confidence_weight / 2.0)
        return weighted_x / total_weight, weighted_y / total_weight, confidence
