from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from gravity import Point

_DT: Final = 1.0 / 25.0
_MAX_PATH_POINTS: Final = 96
_MAX_TRAJECTORIES: Final = 3
_MAX_FITTED_PLANETS: Final = 4
_MAX_POSITION_ERROR_SQ: Final = 400.0
_BATTLEFIELD_W: Final = math.sqrt(2_000_000.0 * 16.0 / 9.0)
_BATTLEFIELD_H: Final = math.sqrt(2_000_000.0 * 9.0 / 16.0)


@dataclass(frozen=True, slots=True)
class TrajectoryObservation:
    path: tuple[Point, ...]
    angle: float
    speed: float


@dataclass(frozen=True, slots=True)
class PlanetFit:
    x: float
    y: float
    radius: float
    mass: float


@dataclass(frozen=True, slots=True)
class FitResult:
    planets: tuple[PlanetFit, ...]
    initial_loss: float
    final_loss: float
    evaluations: int


def _acceleration(x: float, y: float, planets: tuple[PlanetFit, ...]) -> tuple[float, float]:
    terms = []
    for planet in planets:
        dx, dy = planet.x - x, planet.y - y
        distance_sq = dx * dx + dy * dy
        if distance_sq < 1e-12:
            continue
        distance = math.sqrt(distance_sq)
        factor = planet.mass / (distance_sq * distance)
        terms.append((dx * factor, dy * factor))
    return math.fsum(term[0] for term in terms), math.fsum(term[1] for term in terms)


def _trajectory_loss(observation: TrajectoryObservation, planets: tuple[PlanetFit, ...]) -> float:
    path = observation.path[:_MAX_PATH_POINTS]
    if len(path) < 2:
        return 0.0
    radians = math.radians(observation.angle)
    x, y = path[0].x, path[0].y
    vx = observation.speed * math.cos(radians)
    vy = -observation.speed * math.sin(radians)
    ax, ay = _acceleration(x, y, planets)
    errors: list[float] = []
    for observed in path[1:]:
        collided = False
        for _ in range(25):
            nx = x + vx * _DT + ax * (0.5 * _DT * _DT)
            ny = y + vy * _DT + ay * (0.5 * _DT * _DT)
            nax, nay = _acceleration(nx, ny, planets)
            vx += (ax + nax) * (0.5 * _DT)
            vy += (ay + nay) * (0.5 * _DT)
            x, y, ax, ay = nx, ny, nax, nay
            if any((x - planet.x) ** 2 + (y - planet.y) ** 2 <= planet.radius**2 for planet in planets):
                collided = True
                break
        error = (x - observed.x) ** 2 + (y - observed.y) ** 2
        errors.append(min(error, _MAX_POSITION_ERROR_SQ))
        if collided:
            errors.extend([_MAX_POSITION_ERROR_SQ] * (len(path) - len(errors) - 1))
            break
        if not all(math.isfinite(value) for value in (x, y, vx, vy, ax, ay)):
            return _MAX_POSITION_ERROR_SQ
    return math.fsum(errors) / len(errors) if errors else 0.0


def _model_loss(observations: tuple[TrajectoryObservation, ...], planets: tuple[PlanetFit, ...]) -> float:
    return math.fsum(_trajectory_loss(observation, planets) for observation in observations) / len(observations)


def _variants(planet: PlanetFit) -> tuple[PlanetFit, ...]:
    variants = [planet]
    for dx, dy, radius_delta in (
        (-12.0, 0.0, 0.0), (12.0, 0.0, 0.0),
        (0.0, -12.0, 0.0), (0.0, 12.0, 0.0),
        (-12.0, -4.0, 0.0), (-12.0, 4.0, 0.0),
        (12.0, -4.0, 0.0), (12.0, 4.0, 0.0),
        (-4.0, -12.0, 0.0), (-4.0, 12.0, 0.0),
        (4.0, -12.0, 0.0), (4.0, 12.0, 0.0),
        (0.0, 0.0, -3.0), (0.0, 0.0, 3.0),
    ):
        x = min(_BATTLEFIELD_W, max(0.0, planet.x + dx))
        y = min(_BATTLEFIELD_H, max(0.0, planet.y + dy))
        radius = min(40.0, max(20.0, planet.radius + radius_delta))
        variants.append(PlanetFit(x, y, radius, radius**3 / 10.0))
    return tuple(variants)


def fit_planets_to_trajectories(
    observations: tuple[TrajectoryObservation, ...],
    planets: tuple[PlanetFit, ...],
) -> FitResult:
    selected = tuple(
        observation for observation in observations[-_MAX_TRAJECTORIES:]
        if len(observation.path) >= 2
        and all(math.isfinite(value) for value in (observation.angle, observation.speed))
    )
    if not selected or not planets:
        return FitResult(planets, 0.0, 0.0, 0)
    fitted = list(planets)
    initial_loss = _model_loss(selected, planets)
    evaluations = 1
    for _ in range(2):
        for index, _planet in sorted(enumerate(planets), key=lambda item: item[1].mass, reverse=True)[:_MAX_FITTED_PLANETS]:
            current = fitted[index]
            best = current
            best_loss = _model_loss(selected, tuple(fitted))
            evaluations += 1
            for candidate in _variants(current)[1:]:
                candidate_planets = (*fitted[:index], candidate, *fitted[index + 1:])
                candidate_loss = _model_loss(selected, candidate_planets)
                evaluations += 1
                if candidate_loss < best_loss * 0.995:
                    best = candidate
                    best_loss = candidate_loss
            fitted[index] = best
    result = tuple(fitted)
    return FitResult(result, initial_loss, _model_loss(selected, result), evaluations)
