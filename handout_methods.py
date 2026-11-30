"""Handout-driven aiming methods and their small immutable inputs."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never

from aim_feedback import AimFeedback
from gravity import GravityField, Point
from strategy import ENERGY_RESERVE, PLAYER_RADIUS, AimContext, Planet, ShotPlan, count_path_slingshots

HANDOUT_MODE_ENV: Final = "NW_HANDOUT_MODE"
REVERSE_TRACE_RADIUS: Final = 12.0
REVERSE_TRACE_MAX_POINTS: Final = 1999
ZERO_DISPLACEMENT: Final = 0.01


class HandoutMode(StrEnum):
    OFF = "off"
    HANDOUT = "handout"
    COMBINED = "combined"


def handout_mode() -> HandoutMode:
    """Read the configured handout mode, defaulting to the unchanged planner."""
    value = os.environ.get(HANDOUT_MODE_ENV, HandoutMode.OFF.value)
    try:
        mode = HandoutMode(value)
    except ValueError:
        return HandoutMode.OFF
    match mode:
        case HandoutMode.OFF:
            return HandoutMode.OFF
        case HandoutMode.HANDOUT:
            return HandoutMode.HANDOUT
        case HandoutMode.COMBINED:
            return HandoutMode.COMBINED
        case unreachable:
            assert_never(unreachable)


def handout_active(mode: HandoutMode, use_planets: bool) -> bool:
    """Return whether handout candidates may affect this planning decision."""
    match mode:
        case HandoutMode.OFF:
            return False
        case HandoutMode.HANDOUT:
            return True
        case HandoutMode.COMBINED:
            return not use_planets
        case unreachable:
            assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class ExternalArc:
    shooter_pid: int
    origin: Point
    angle: float
    speed: float
    path: tuple[Point, ...]
    expires_at: float


@dataclass(frozen=True, slots=True)
class ReverseInput:
    context: AimContext
    arcs: tuple[ExternalArc, ...]
    players: tuple[tuple[int, Point], ...]
    own_id: int | None
    energy: float
    planets: tuple[Planet, ...]


def _distance_to_origin(point: Point, origin: Point) -> float:
    return math.hypot(point.x - origin.x, point.y - origin.y)


def reverse_trace_candidates(data: ReverseInput) -> tuple[ShotPlan, ...]:
    """Reverse eligible observed trajectories passing near the current origin."""
    current_players = dict(data.players)
    plans: list[tuple[float, ShotPlan]] = []
    for arc in data.arcs:
        player_position = current_players.get(arc.shooter_pid)
        if (
            player_position is None
            or arc.shooter_pid == data.own_id
            or not all(math.isfinite(value) for value in (arc.origin.x, arc.origin.y, data.context.origin.x, data.context.origin.y, data.energy))
            or not all(math.isfinite(value) for value in (player_position.x, player_position.y))
            or _distance_to_origin(player_position, arc.origin) > PLAYER_RADIUS
            or len(arc.path) < 5
            or len(arc.path) >= REVERSE_TRACE_MAX_POINTS
            or not all(math.isfinite(value) for value in (arc.angle, arc.speed, arc.expires_at))
            or not all(math.isfinite(value) for point in arc.path for value in (point.x, point.y))
        ):
            continue
        closest_index = min(
            range(1, len(arc.path) - 1),
            key=lambda index: _distance_to_origin(arc.path[index], data.context.origin),
        )
        closest = arc.path[closest_index]
        approach = _distance_to_origin(closest, data.context.origin)
        if approach > REVERSE_TRACE_RADIUS:
            continue
        before, after = arc.path[closest_index - 1], arc.path[closest_index + 1]
        vx = (after.x - before.x) * 0.5
        vy = (after.y - before.y) * 0.5
        reverse_speed = min(50.0, max(0.0, math.hypot(vx, vy)))
        if not all(math.isfinite(value) for value in (vx, vy, reverse_speed)):
            continue
        if reverse_speed + ENERGY_RESERVE > data.energy:
            continue
        reversed_path = tuple(reversed(arc.path[: closest_index + 1]))
        slingshots = count_path_slingshots(reversed_path, data.planets, arc.origin) if data.planets else 0
        if slingshots < data.context.min_slingshots:
            continue
        target = next(
            (point for point in data.context.enemies if _distance_to_origin(point, arc.origin) <= PLAYER_RADIUS),
            None,
        )
        if target is None:
            continue
        plan = ShotPlan(math.degrees(math.atan2(vy, -vx)) % 360.0, reverse_speed, False, target, slingshots)
        if not any(existing == plan for _, existing in plans):
            plans.append((approach, plan))
    return tuple(plan for _, plan in sorted(plans, key=lambda item: (item[0], item[1].speed)))


def drop_acceleration(origin: Point, path: tuple[Point, ...]) -> Point | None:
    """Infer local launch acceleration from the first completed trace step."""
    if len(path) < 2 or not _distance_to_origin(path[0], origin) <= 1.0:
        return None
    acceleration = Point(2.0 * (path[1].x - origin.x), 2.0 * (path[1].y - origin.y))
    if (
        not math.isfinite(acceleration.x)
        or not math.isfinite(acceleration.y)
        or math.hypot(path[1].x - origin.x, path[1].y - origin.y) < ZERO_DISPLACEMENT
    ):
        return None
    return acceleration


def empirical_plan(
    feedback: AimFeedback,
    context: AimContext,
    energy: float,
    obstacles: tuple[tuple[float, float, float], ...],
    gravity: GravityField,
) -> ShotPlan | None:
    """Return AimFeedback's same-origin engagement correction, if one is ready."""
    plan, _wait = feedback.engagement_plan(context, energy, ENERGY_RESERVE, gravity, obstacles)
    return plan
