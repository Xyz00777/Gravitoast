"""Literal, test-only reference for NewtonWars' discrete missile loop."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final


DT: Final = 0.04
STEPS_PER_FRAME: Final = 25
TRACE_CAP: Final = 2000
MAX_LIVE_TICKS: Final = 1998


@dataclass(frozen=True, slots=True)
class Vec:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class Planet:
    center: Vec
    radius: float
    mass: float


@dataclass(frozen=True, slots=True)
class Launch:
    origin: Vec
    angle_degrees: float
    speed: float


@dataclass(frozen=True, slots=True)
class Scene:
    planets: tuple[Planet, ...]
    players: tuple[Vec, ...]
    battlefield: Vec
    margin: float


@dataclass(frozen=True, slots=True)
class MissileState:
    position: Vec
    velocity: Vec
    acceleration: Vec


@dataclass(frozen=True, slots=True)
class Trace:
    points: tuple[Vec, ...]
    terminal: str
    terminal_substep: int


def acceleration(position: Vec, planets: tuple[Planet, ...]) -> Vec:
    ax = 0.0
    ay = 0.0
    for planet in planets:
        dx = planet.center.x - position.x
        dy = planet.center.y - position.y
        distance = math.hypot(dx, dy)
        ax += dx / distance * (planet.mass / (distance * distance))
        ay += dy / distance * (planet.mass / (distance * distance))
    return Vec(ax, ay)


def verlet_step(
    state: MissileState,
    planets: tuple[Planet, ...],
) -> MissileState:
    position, velocity, current_acceleration = state.position, state.velocity, state.acceleration
    next_position = Vec(
        position.x + velocity.x * DT + current_acceleration.x * 0.5 * DT * DT,
        position.y + velocity.y * DT + current_acceleration.y * 0.5 * DT * DT,
    )
    next_acceleration = acceleration(next_position, planets)
    next_velocity = Vec(
        velocity.x + (current_acceleration.x + next_acceleration.x) * 0.5 * DT,
        velocity.y + (current_acceleration.y + next_acceleration.y) * 0.5 * DT,
    )
    return MissileState(next_position, next_velocity, next_acceleration)


def simulate(
    launch: Launch,
    scene: Scene,
    initial_state: MissileState | None = None,
) -> Trace:
    """Return the first terminal event; later same-substep server effects are not modeled."""
    if initial_state is None:
        angle = math.radians(launch.angle_degrees)
        state = MissileState(
            launch.origin,
            Vec(launch.speed * math.cos(angle), -launch.speed * math.sin(angle)),
            acceleration(launch.origin, scene.planets),
        )
    else:
        state = initial_state
    points = [state.position]
    left_source = False
    substep = 0

    for tick in range(1, MAX_LIVE_TICKS + 1):
        for _ in range(STEPS_PER_FRAME):
            substep += 1
            state = verlet_step(state, scene.planets)
            position = state.position
            if any(
                math.hypot(position.x - planet.center.x, position.y - planet.center.y) <= planet.radius
                for planet in scene.planets
            ):
                points.append(position)
                return Trace(tuple(points), "planet", substep)
            for player_index, player in enumerate(scene.players):
                distance = math.hypot(position.x - player.x, position.y - player.y)
                if distance <= 4.0 and left_source:
                    points.append(position)
                    return Trace(tuple(points), "player", substep)
                if distance > 5.0 and player_index == 0:
                    left_source = True
            if (
                position.x < -scene.margin
                or position.x > scene.battlefield.x + scene.margin
                or position.y < -scene.margin
                or position.y > scene.battlefield.y + scene.margin
            ):
                points.append(position)
                return Trace(tuple(points), "bounds", substep)

        points.append(position)
        if len(points) == TRACE_CAP - 1:
            points.append(position)
            return Trace(tuple(points), "trace_cap", tick * STEPS_PER_FRAME)

    raise AssertionError("trace loop must terminate at the configured cap")


def euler_step(position: Vec, velocity: Vec, planets: tuple[Planet, ...]) -> Vec:
    """Intentionally wrong update order used only to validate fixture sensitivity."""
    return Vec(
        position.x + velocity.x * DT,
        position.y + velocity.y * DT,
    )
