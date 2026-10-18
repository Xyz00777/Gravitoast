"""NewtonWars aiming strategies for known and hidden planet layouts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from gravity import GravityField, Point

SHOT_SPEEDS: Final = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)
ENERGY_RESERVE: Final = 1.0
PLAYER_RADIUS: Final = 4.0


@dataclass(frozen=True, slots=True)
class Planet:
    x: float
    y: float
    radius: float
    mass: float


@dataclass(frozen=True, slots=True)
class AimContext:
    origin: Point
    enemies: tuple[Point, ...]
    shot_number: int


@dataclass(frozen=True, slots=True)
class ShotTrajectory:
    context: AimContext
    speed: float
    timestep: float = 1.0


@dataclass(frozen=True, slots=True)
class ShotPlan:
    angle: float
    speed: float
    learned_field: bool


def _direct_target(context: AimContext) -> tuple[Point, float]:
    target = min(context.enemies, key=lambda enemy: math.hypot(enemy.x - context.origin.x, enemy.y - context.origin.y))
    angle = math.degrees(math.atan2(context.origin.y - target.y, target.x - context.origin.x))
    return target, angle


def _available_speeds(energy: float) -> tuple[float, ...]:
    return tuple(speed for speed in SHOT_SPEEDS if speed + ENERGY_RESERVE <= energy)


def _segment_distance(start: Point, end: Point, target: Point) -> float:
    dx, dy = end.x - start.x, end.y - start.y
    length_squared = dx * dx + dy * dy
    fraction = 0.0 if length_squared == 0 else min(1.0, max(0.0, ((target.x - start.x) * dx + (target.y - start.y) * dy) / length_squared))
    return math.hypot(start.x + fraction * dx - target.x, start.y + fraction * dy - target.y)


def _exploration_shot(context: AimContext, speeds: tuple[float, ...]) -> ShotPlan:
    _, direct = _direct_target(context)
    offsets = (0.0, -25.0, 25.0, -60.0, 60.0, 120.0, -120.0)
    return ShotPlan((direct + offsets[context.shot_number % len(offsets)]) % 360.0, min(10.0, speeds[-1]), False)


def _planning_frames(trajectory: ShotTrajectory) -> int:
    target, _ = _direct_target(trajectory.context)
    distance = math.hypot(target.x - trajectory.context.origin.x, target.y - trajectory.context.origin.y)
    return min(600, max(120, math.ceil(3.0 * distance / trajectory.speed + 60)))


def _trajectory_score(trajectory: ShotTrajectory, angle: float, gravity: GravityField) -> tuple[float, float, int]:
    """Score target proximity and observation confidence along an estimated trajectory."""
    context = trajectory.context
    target, _ = _direct_target(context)
    x, y = context.origin.x, context.origin.y
    vx = trajectory.speed * math.cos(math.radians(angle))
    vy = -trajectory.speed * math.sin(math.radians(angle))
    best = math.inf
    confidence_total = 0.0
    for step in range(_planning_frames(trajectory)):
        ax, ay, confidence = gravity.acceleration_at(Point(x, y))
        confidence_total += confidence
        nx = x + vx + 0.5 * ax
        ny = y + vy + 0.5 * ay
        nax, nay, _ = gravity.acceleration_at(Point(nx, ny))
        vx += 0.5 * (ax + nax)
        vy += 0.5 * (ay + nay)
        best = min(best, _segment_distance(Point(x, y), Point(nx, ny), target))
        x, y = nx, ny
        if best <= PLAYER_RADIUS:
            return best, confidence_total / (step + 1), step + 1
        if x < -500 or x > 2385 or y < -500 or y > 1560:
            break
    return best, confidence_total / (step + 1), step + 1


def choose_hidden_shot(context: AimContext, gravity: GravityField, energy: float) -> ShotPlan | None:
    """Choose a confidence-aware angle and affordable speed, or wait for energy."""
    _, direct = _direct_target(context)
    speeds = _available_speeds(energy)
    if not speeds:
        return None
    if gravity.coverage < 12:
        return _exploration_shot(context, speeds)
    candidates = tuple(direct + offset for offset in range(-90, 91, 5))
    choices = tuple(
        (miss + 100.0 * (1.0 - confidence) + speed * 0.1 + steps * 0.005, speed, angle, confidence)
        for speed in speeds
        for angle in candidates
        for miss, confidence, steps in (_trajectory_score(ShotTrajectory(context, speed), angle, gravity),)
    )
    _, speed, angle, confidence = min(choices)
    if confidence < 0.25:
        return _exploration_shot(context, speeds)
    refined = (
        (miss + 100.0 * (1.0 - certainty) + steps * 0.005, candidate)
        for candidate in (angle + offset * 0.5 for offset in range(-10, 11))
        for miss, certainty, steps in (_trajectory_score(ShotTrajectory(context, speed), candidate, gravity),)
    )
    _, angle = min(refined)
    return ShotPlan(angle % 360.0, speed, True)


def _planet_acceleration(point: Point, planets: tuple[Planet, ...]) -> tuple[float, float]:
    ax = ay = 0.0
    for planet in planets:
        dx, dy = planet.x - point.x, planet.y - point.y
        distance_sq = dx * dx + dy * dy
        distance = math.sqrt(distance_sq)
        acceleration = planet.mass / (distance_sq * distance)
        ax += dx * acceleration
        ay += dy * acceleration
    return ax, ay


def _known_trajectory_score(trajectory: ShotTrajectory, angle: float, planets: tuple[Planet, ...]) -> tuple[float, float]:
    context = trajectory.context
    target, _ = _direct_target(context)
    x, y = context.origin.x, context.origin.y
    vx = trajectory.speed * math.cos(math.radians(angle))
    vy = -trajectory.speed * math.sin(math.radians(angle))
    best = math.inf
    dt = trajectory.timestep
    ax, ay = _planet_acceleration(Point(x, y), planets)
    left_source = False
    for step in range(round(_planning_frames(trajectory) / dt)):
        nx, ny = x + vx * dt + 0.5 * ax * dt * dt, y + vy * dt + 0.5 * ay * dt * dt
        if any(math.hypot(planet.x - nx, planet.y - ny) <= planet.radius for planet in planets):
            return math.inf, (step + 1) * dt
        nax, nay = _planet_acceleration(Point(nx, ny), planets)
        vx += 0.5 * (ax + nax) * dt
        vy += 0.5 * (ay + nay) * dt
        ax, ay = nax, nay
        x, y = nx, ny
        source_distance = math.hypot(x - context.origin.x, y - context.origin.y)
        if left_source and source_distance <= PLAYER_RADIUS:
            return math.inf, (step + 1) * dt
        left_source |= source_distance > PLAYER_RADIUS + 1.0
        best = min(best, math.hypot(target.x - x, target.y - y))
        if best <= PLAYER_RADIUS or x < -500 or x > 2385 or y < -500 or y > 1560:
            return best, (step + 1) * dt
    return best, (step + 1) * dt


def choose_informed_shot(context: AimContext, planets: tuple[Planet, ...], energy: float) -> ShotPlan | None:
    speeds = _available_speeds(energy)
    if not speeds:
        return None
    _, direct = _direct_target(context)
    candidates = tuple(direct + offset for offset in range(-75, 76, 5))
    choices = tuple(
        (miss + speed * 0.1 + steps * 0.005, speed, angle)
        for speed in speeds
        for angle in candidates
        for miss, steps in (_known_trajectory_score(ShotTrajectory(context, speed), angle, planets),)
    )
    finalists = sorted(choices)[:3]
    refined = (
        (miss + speed * 0.1 + duration * 0.005, speed, candidate)
        for _, speed, angle in finalists
        for candidate in (angle + offset * 0.5 for offset in range(-5, 6))
        for miss, duration in (_known_trajectory_score(ShotTrajectory(context, speed, 0.04), candidate, planets),)
    )
    _, speed, angle = min(refined)
    return ShotPlan(angle % 360.0, speed, False)
