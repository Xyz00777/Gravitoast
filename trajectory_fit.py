from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from gravity import Point

_DT: Final = 1.0 / 25.0
_MAX_PATH_POINTS: Final = 96
_MAX_TRAINING_TRACES: Final = 4
_LATE_WINDOW_POINTS: Final = 32
_MAX_FITTED_PLANETS: Final = 4
_MAX_POSITION_ERROR_SQ: Final = 400.0
_BATTLEFIELD_W: Final = math.sqrt(2_000_000.0 * 16.0 / 9.0)
_BATTLEFIELD_H: Final = math.sqrt(2_000_000.0 * 9.0 / 16.0)


@dataclass(frozen=True, slots=True)
class TrajectoryObservation:
    path: tuple[Point, ...]
    angle: float
    speed: float
    terminal_sample: bool = False


@dataclass(frozen=True, slots=True)
class FitWindow:
    path: tuple[Point, ...]
    velocity: Point
    focus: Point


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
    terms: list[tuple[float, float]] = []
    for planet in planets:
        dx, dy = planet.x - x, planet.y - y
        distance_sq = dx * dx + dy * dy
        if distance_sq < 1e-12:
            continue
        distance = math.sqrt(distance_sq)
        factor = planet.mass / (distance_sq * distance)
        terms.append((dx * factor, dy * factor))
    return math.fsum(term[0] for term in terms), math.fsum(term[1] for term in terms)


def _fit_window(observation: TrajectoryObservation) -> FitWindow:
    path = observation.path[:-1] if observation.terminal_sample else observation.path
    if len(path) <= _MAX_PATH_POINTS:
        radians = math.radians(observation.angle)
        velocity = Point(observation.speed * math.cos(radians), -observation.speed * math.sin(radians))
        return FitWindow(path, velocity, path[len(path) // 2])

    peak = max(
        range(1, len(path) - 1),
        key=lambda i: math.hypot(
            path[i - 1].x - 2.0 * path[i].x + path[i + 1].x,
            path[i - 1].y - 2.0 * path[i].y + path[i + 1].y,
        ),
    )
    start = min(len(path) - _LATE_WINDOW_POINTS, max(0, peak - _LATE_WINDOW_POINTS // 2))
    if start < 2:
        radians = math.radians(observation.angle)
        velocity = Point(observation.speed * math.cos(radians), -observation.speed * math.sin(radians))
        start = 0
    else:
        before, after = path[start - 1], path[start + 1]
        outer_before, outer_after = path[start - 2], path[start + 2]
        velocity = Point(
            (8 * (after.x - before.x) - (outer_after.x - outer_before.x)) / 12,
            (8 * (after.y - before.y) - (outer_after.y - outer_before.y)) / 12,
        )
    return FitWindow(path[start : start + _LATE_WINDOW_POINTS], velocity, path[peak])


def _window_loss(window: FitWindow, planets: tuple[PlanetFit, ...]) -> float:
    path = window.path
    x, y = path[0].x, path[0].y
    vx, vy = window.velocity.x, window.velocity.y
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


def _model_loss(windows: tuple[FitWindow, ...], planets: tuple[PlanetFit, ...]) -> float:
    return math.fsum(_window_loss(window, planets) for window in windows) / len(windows)


def _variants(planet: PlanetFit, scale: float) -> tuple[PlanetFit, ...]:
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
        radius = min(40.0, max(20.0, planet.radius + radius_delta * scale))
        x = min(_BATTLEFIELD_W - radius, max(radius, planet.x + dx * scale))
        y = min(_BATTLEFIELD_H - radius, max(radius, planet.y + dy * scale))
        variants.append(PlanetFit(x, y, radius, radius**3 / 10.0))
    return tuple(variants)


def fit_planets_to_trajectories(
    observations: tuple[TrajectoryObservation, ...],
    planets: tuple[PlanetFit, ...],
) -> FitResult:
    usable = tuple(
        observation for observation in observations
        if len(observation.path) >= 2 + observation.terminal_sample
        and all(math.isfinite(value) for value in (observation.angle, observation.speed))
    )
    if not usable or not planets or (usable[-1].terminal_sample and len(usable) < 3):
        return FitResult(planets, 0.0, 0.0, 0)
    holdout_count = min(2, len(usable) // 3)
    split = len(usable) - holdout_count
    holdout = tuple(_fit_window(observation) for observation in usable[split:])
    candidates = [_fit_window(observation) for observation in usable[:split]]
    training = [candidates.pop()]
    while candidates and len(training) < _MAX_TRAINING_TRACES:
        index = max(range(len(candidates)), key=lambda i: min(
            math.hypot(candidates[i].focus.x - window.focus.x, candidates[i].focus.y - window.focus.y)
            for window in training
        ))
        training.append(candidates.pop(index))
    selected = tuple(training)
    fitted = list(planets)
    initial_loss = _model_loss(selected, planets)
    evaluations = 1
    for scale in (1.0, 1.0, 0.5):
        for index, _planet in sorted(enumerate(planets), key=lambda item: item[1].mass, reverse=True)[:_MAX_FITTED_PLANETS]:
            current = fitted[index]
            best = current
            best_loss = _model_loss(selected, tuple(fitted))
            evaluations += 1
            for candidate in _variants(current, scale)[1:]:
                candidate_planets = (*fitted[:index], candidate, *fitted[index + 1:])
                candidate_loss = _model_loss(selected, candidate_planets)
                evaluations += 1
                if candidate_loss < best_loss * 0.995:
                    best = candidate
                    best_loss = candidate_loss
            fitted[index] = best
    result = tuple(fitted)
    final_loss = _model_loss(selected, result)
    if holdout and final_loss < initial_loss:
        for window in holdout:
            before, after = _window_loss(window, planets), _window_loss(window, result)
            evaluations += 2
            if after >= before * 0.995:
                return FitResult(planets, initial_loss, initial_loss, evaluations)
    return FitResult(result, initial_loss, final_loss, evaluations)
