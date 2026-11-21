"""Local angle correction from measured own-shot misses, never shared between bots."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Final

from gravity import GravityField, Point
from strategy import (
    PLAYER_RADIUS,
    AimContext,
    ShotPlan,
    _single_target_eval,
    count_path_slingshots,
)

PROBE_OFFSETS: Final = (3.0, -3.0, 7.0, -7.0, 14.0, -14.0, 24.0, -24.0, 38.0, -38.0)
ARENA_AREA: Final = 2_000_000.0
ARENA_ASPECT: Final = 16.0 / 9.0
BATTLEFIELD_W: Final = math.sqrt(ARENA_AREA * ARENA_ASPECT)
BATTLEFIELD_H: Final = math.sqrt(ARENA_AREA / ARENA_ASPECT)
ATTEMPT_MEMORY: Final = 16
FEEDBACK_MATCH_RADIUS: Final = 1.6
ANGLE_MATCH_RADIUS: Final = 0.5
SECANT_MAX_STEP: Final = 2.2
ENGAGE_RADIUS: Final = 42.0
"""A measured own-shot miss within this distance locks the bot onto that target and speed."""
ENGAGE_MAX_STALL: Final = 3
"""Consecutive non-improving shots before an engagement is abandoned."""
ENGAGE_MAX_STEP: Final = 3.5
ENGAGE_HISTORY: Final = 10
SPEED_MATCH_TOLERANCE: Final = 0.6


def _angle_delta(angle: float, other: float) -> float:
    return (angle - other + 180.0) % 360.0 - 180.0


@dataclass(frozen=True, slots=True)
class ShotKey:
    origin: Point
    target: Point
    speed: float

    @classmethod
    def for_plan(cls, context: AimContext, plan: ShotPlan) -> ShotKey:
        return cls(context.origin, plan.target, plan.speed)


@dataclass(frozen=True, slots=True)
class ShotOutcome:
    key: ShotKey
    angle: float
    signed_miss: float
    distance: float
    axial_miss: float = 0.0
    shortfall: bool = False
    learned_field: bool = False


def evaluate_miss(key: ShotKey, path: tuple[Point, ...]) -> tuple[tuple[float, float] | None, str]:
    """Measure the lateral miss, or explain why the trace cannot be measured."""
    if len(path) < 3:
        return None, f"trace has only {len(path)} points"
    start_gap = math.hypot(path[0].x - key.origin.x, path[0].y - key.origin.y)
    if start_gap > 1.0:
        return None, f"trace starts {start_gap:.2f} units away from the launch origin"
    dx, dy = key.target.x - key.origin.x, key.target.y - key.origin.y
    distance = math.hypot(dx, dy)
    if distance <= PLAYER_RADIUS:
        return None, "launch target lies within the player radius of the origin"
    ux, uy = dx / distance, dy / distance
    closest = path[0]
    closest_distance = distance
    closest_index = 0
    closest_fraction = 0.0
    closest_sux, closest_suy = ux, uy
    for index, (start, end) in enumerate(pairwise(path), start=1):
        sx, sy = end.x - start.x, end.y - start.y
        length_squared = sx * sx + sy * sy
        fraction = (
            0.0
            if length_squared == 0.0
            else min(1.0, max(0.0, ((key.target.x - start.x) * sx + (key.target.y - start.y) * sy) / length_squared))
        )
        point = Point(start.x + fraction * sx, start.y + fraction * sy)
        miss = math.hypot(point.x - key.target.x, point.y - key.target.y)
        if miss < closest_distance:
            closest, closest_distance = point, miss
            closest_index = index
            closest_fraction = fraction
            if length_squared > 0.0:
                seg_len = math.sqrt(length_squared)
                closest_sux, closest_suy = sx / seg_len, sy / seg_len
    ex, ey = closest.x - key.target.x, closest.y - key.target.y
    axial = ex * ux + ey * uy
    local_axial = ex * closest_sux + ey * closest_suy
    passed_target = closest_index < len(path) - 1 or closest_fraction < 0.98
    shortfall = (not passed_target and len(path) < 1999) or (closest_index >= len(path) - 2 and axial < -PLAYER_RADIUS)
    tolerance = max(32.0, distance * 0.15)
    curved_pass = passed_target and abs(local_axial) <= 25.0 and closest_distance <= 100.0
    if abs(axial) > tolerance and not curved_pass and closest_distance > PLAYER_RADIUS + 2.0:
        where = "trace start" if closest_index == 0 else ("trace end" if closest_index >= len(path) - 2 else "mid-trace")
        return None, (
            f"closest approach {closest_distance:.1f} units, {axial:+.1f} off the target plane "
            f"(tolerance {tolerance:.1f}, nearest point at {where}, {len(path)} points)"
        )
    # Use the local trajectory tangent when it aligns with the forward flight direction so curved
    # trajectories retain their full perpendicular miss magnitude instead of cos(phi) attenuation.
    if closest_sux * ux + closest_suy * uy >= -0.25:
        signed_miss = closest_sux * ey - closest_suy * ex
    else:
        signed_miss = ux * ey - uy * ex
    return (signed_miss, closest_distance), ""


def _miss_geometry(key: ShotKey, path: tuple[Point, ...]) -> tuple[float, bool]:
    if len(path) < 2:
        return 0.0, False
    dx, dy = key.target.x - key.origin.x, key.target.y - key.origin.y
    distance = math.hypot(dx, dy)
    if distance <= PLAYER_RADIUS:
        return 0.0, False
    ux, uy = dx / distance, dy / distance
    best_distance = math.inf
    closest_index = 0
    closest = path[0]
    for index, (start, end) in enumerate(pairwise(path), start=1):
        sx, sy = end.x - start.x, end.y - start.y
        ss = sx * sx + sy * sy
        t = 0.0 if ss == 0.0 else min(1.0, max(0.0, ((key.target.x-start.x)*sx+(key.target.y-start.y)*sy)/ss))
        point = Point(start.x+t*sx, start.y+t*sy)
        d = math.hypot(point.x-key.target.x, point.y-key.target.y)
        if d < best_distance:
            best_distance, closest, closest_index = d, point, index
    axial = (closest.x-key.target.x)*ux + (closest.y-key.target.y)*uy
    passed_target = any((p.x-key.origin.x)*ux+(p.y-key.origin.y)*uy >= distance for p in path)
    shortfall = (not passed_target and len(path) < 1999) or axial < -PLAYER_RADIUS
    if passed_target and closest_index < len(path)-2:
        shortfall = False
    return axial, shortfall


def measure_miss(key: ShotKey, path: tuple[Point, ...]) -> tuple[float, float] | None:
    measured, _ = evaluate_miss(key, path)
    return measured


@dataclass(slots=True)
class AttemptRecord:
    """One fired own-shot aim together with its measured miss, once known."""

    angle: float
    miss: float | None = None


@dataclass(slots=True)
class AimFeedback:
    """Bounded local observations updated only after matching own-shot completion."""

    observations: dict[ShotKey, tuple[ShotOutcome, ...]] = field(default_factory=dict)
    attempts: dict[ShotKey, list[AttemptRecord]] = field(default_factory=dict)
    probe_streak: dict[ShotKey, int] = field(default_factory=dict)
    crashed_angles: dict[Point, list[tuple[float, float]]] = field(default_factory=dict)
    history: dict[ShotKey, list[ShotOutcome]] = field(default_factory=dict)
    best_outcome: dict[ShotKey, ShotOutcome] = field(default_factory=dict)
    engage_stall: dict[ShotKey, int] = field(default_factory=dict)
    recent_shots: deque[tuple[float, float, float, float]] = field(default_factory=lambda: deque(maxlen=16))

    def record_shot(self, origin: Point, angle: float, speed: float) -> None:
        self.recent_shots.append((origin.x, origin.y, angle % 360.0, speed))

    def recent_trajectories(self) -> tuple[tuple[float, float, float, float], ...]:
        return tuple(self.recent_shots)

    def clear(self) -> None:
        self.observations.clear()
        self.attempts.clear()
        self.probe_streak.clear()
        self.crashed_angles.clear()
        self.history.clear()
        self.best_outcome.clear()
        self.engage_stall.clear()

    def clear_recent_shots(self) -> None:
        """Discard launch trajectories when the current round ends."""
        self.recent_shots.clear()

    def discard_position(self, position: Point) -> None:
        def keep(key: ShotKey) -> bool:
            return key.origin != position and key.target != position

        self.observations = {key: value for key, value in self.observations.items() if keep(key)}
        self.attempts = {key: value for key, value in self.attempts.items() if keep(key)}
        self.probe_streak = {key: value for key, value in self.probe_streak.items() if keep(key)}
        self.history = {key: value for key, value in self.history.items() if keep(key)}
        self.best_outcome = {key: value for key, value in self.best_outcome.items() if keep(key)}
        self.engage_stall = {key: value for key, value in self.engage_stall.items() if keep(key)}
        self.crashed_angles.pop(position, None)

    def crashed_for_origin(self, origin: Point) -> tuple[tuple[float, float], ...]:
        return tuple(self.crashed_angles.get(origin, ()))

    def observe(
        self,
        attempt: tuple[AimContext, ShotPlan],
        path: tuple[Point, ...],
        planets: tuple[object, ...] = (),
    ) -> ShotOutcome | None:
        context, plan = attempt
        key = ShotKey.for_plan(context, plan)
        measured = measure_miss(key, path)
        if (measured is None or measured[1] > ENGAGE_RADIUS) and 3 <= len(path) < 1999:
            end = path[-1]
            if (
                math.hypot(path[0].x - key.origin.x, path[0].y - key.origin.y) <= 1.0
                and 0.0 <= end.x <= BATTLEFIELD_W
                and 0.0 <= end.y <= BATTLEFIELD_H
                and all(math.hypot(end.x - p.x, end.y - p.y) > 12.0 for p in (key.origin, key.target, *context.enemies))
                and (measured is not None or all(math.hypot(p.x - key.target.x, p.y - key.target.y) > ENGAGE_RADIUS for p in path))
            ):
                bucket = self.crashed_angles.setdefault(key.origin, [])
                bucket.append((plan.speed, plan.angle))
                del bucket[:-48]
        if measured is None:
            if key in self.best_outcome:
                self.engage_stall[key] = self.engage_stall.get(key, 0) + 1
            return None
        if context.min_slingshots > 0:
            actual_slingshots = count_path_slingshots(path, planets, key.target) if planets else 0
            if plan.slingshots < context.min_slingshots and actual_slingshots < context.min_slingshots:
                if key in self.best_outcome:
                    self.engage_stall[key] = self.engage_stall.get(key, 0) + 1
                return None
        signed_miss, distance = measured
        axial_miss, shortfall = _miss_geometry(key, path)
        shortfall_limit = 24.0 if context.min_slingshots > 0 else 16.0
        if shortfall and distance > shortfall_limit and 3 <= len(path) < 1999:
            end = path[-1]
            if (
                math.hypot(path[0].x - key.origin.x, path[0].y - key.origin.y) <= 1.0
                and 0.0 <= end.x <= BATTLEFIELD_W
                and 0.0 <= end.y <= BATTLEFIELD_H
                and all(math.hypot(end.x - p.x, end.y - p.y) > 12.0 for p in (key.origin, key.target, *context.enemies))
            ):
                bucket = self.crashed_angles.setdefault(key.origin, [])
                if (plan.speed, plan.angle) not in bucket[-4:]:
                    bucket.append((plan.speed, plan.angle))
                    del bucket[:-48]
        outcome = ShotOutcome(key, plan.angle, signed_miss, distance, axial_miss, shortfall, plan.learned_field)
        self.observations[key] = (*self.observations.get(key, ()), outcome)[-2:]
        if len(self.observations) > 64:
            del self.observations[next(iter(self.observations))]
        best = self.best_outcome.get(key)
        crashed_short_while_engaged = (
            best is not None
            and (
                (shortfall and distance > max(shortfall_limit, best.distance))
                or distance > max(best.distance * 1.35, 65.0 if context.min_slingshots > 0 else ENGAGE_RADIUS)
            )
        )
        matching_attempts = [
            record for record in self.attempts.get(key, [])
            if record.miss is None and abs(_angle_delta(record.angle, plan.angle)) <= ANGLE_MATCH_RADIUS
        ]
        if len(matching_attempts) == 1 and not crashed_short_while_engaged:
            matching_attempts[0].miss = distance

        hist = self.history.setdefault(key, [])
        if not crashed_short_while_engaged:
            hist.append(outcome)
            del hist[:-ENGAGE_HISTORY]
        had_opposite = best is not None and any(
            h.signed_miss * best.signed_miss < 0.0 and not h.shortfall for h in hist[:-1]
        )
        valid_bracket_cross = (
            best is not None
            and not outcome.shortfall
            and distance <= min(best.distance * 1.15 + 6.0, ENGAGE_RADIUS)
            and outcome.signed_miss * best.signed_miss < 0.0
            and not had_opposite
        )
        if best is None or distance < best.distance:
            self.best_outcome[key] = outcome
        if (
            best is None
            or distance < best.distance - max(0.4, 0.12 * max(0.0, best.distance - PLAYER_RADIUS))
            or valid_bracket_cross
        ):
            self.engage_stall[key] = 0
        else:
            self.engage_stall[key] = self.engage_stall.get(key, 0) + 1
        if len(self.best_outcome) > 64:
            oldest = next(iter(self.best_outcome))
            self.best_outcome.pop(oldest)
            self.history.pop(oldest, None)
            self.engage_stall.pop(oldest, None)
        return outcome

    def observe_opportunistic(
        self,
        origin: Point,
        speed: float,
        angle: float,
        enemies: tuple[Point, ...],
        path: tuple[Point, ...],
        min_slingshots: int = 0,
        planets: tuple[object, ...] = (),
    ) -> None:
        """Record accidental near-misses against other enemies passed along the trajectory."""
        if len(path) < 12:
            return
        engage_radius = 65.0 if min_slingshots > 0 else ENGAGE_RADIUS
        for enemy in enemies:
            key = ShotKey(origin, enemy, speed)
            measured = measure_miss(key, path)
            if measured is None:
                continue
            signed_miss, distance = measured
            if distance > engage_radius:
                continue
            if min_slingshots > 0 and (not planets or count_path_slingshots(path, planets, enemy) < min_slingshots):
                continue
            axial_miss, shortfall = _miss_geometry(key, path)
            if shortfall and distance > 14.0:
                continue
            outcome = ShotOutcome(key, angle, signed_miss, distance, axial_miss, shortfall)
            self.observations[key] = (*self.observations.get(key, ()), outcome)[-2:]
            hist = self.history.setdefault(key, [])
            hist.append(outcome)
            del hist[:-ENGAGE_HISTORY]
            best = self.best_outcome.get(key)
            had_opposite = best is not None and any(
                h.signed_miss * best.signed_miss < 0.0 and not h.shortfall for h in hist[:-1]
            )
            valid_bracket_cross = (
                best is not None
                and not outcome.shortfall
                and distance <= min(best.distance * 1.15 + 6.0, ENGAGE_RADIUS)
                and outcome.signed_miss * best.signed_miss < 0.0
                and not had_opposite
            )
            if best is None or distance < best.distance:
                self.best_outcome[key] = outcome
            if (
                best is None
                or distance < best.distance - max(0.4, 0.12 * max(0.0, best.distance - PLAYER_RADIUS))
                or valid_bracket_cross
            ):
                self.engage_stall[key] = 0

    def matching_observations(self, key: ShotKey, speed_tol: float = SPEED_MATCH_TOLERANCE) -> tuple[ShotOutcome, ...]:
        """Return observations matching (origin, target) within small wire-speed drift."""
        exact = self.observations.get(key)
        if exact:
            return exact
        matched: list[ShotOutcome] = []
        for other_key, outcomes in self.observations.items():
            if (
                abs(other_key.speed - key.speed) <= speed_tol
                and math.hypot(other_key.origin.x - key.origin.x, other_key.origin.y - key.origin.y) <= PLAYER_RADIUS
                and math.hypot(other_key.target.x - key.target.x, other_key.target.y - key.target.y) <= PLAYER_RADIUS
            ):
                matched.extend(outcomes)
        return tuple(matched[-2:])

    def engaged_key(self, context: AimContext) -> ShotKey | None:
        """Return the (origin, target, speed) whose real shots came closest to a still-present enemy."""
        chosen: ShotKey | None = None
        chosen_distance = math.inf
        ox, oy = context.origin.x, context.origin.y
        engage_radius = 65.0 if context.min_slingshots > 0 else ENGAGE_RADIUS
        for key, best in self.best_outcome.items():
            if best.shortfall and best.distance > (24.0 if context.min_slingshots > 0 else 16.0):
                continue
            if key.speed < 8.0 and (best.shortfall or best.distance > (28.0 if context.min_slingshots > 0 else 24.0)):
                continue
            ranked_distance = best.distance * (1.45 if best.shortfall else 1.0) * (12.0 / max(7.0, min(18.0, key.speed)))
            if best.distance > engage_radius or ranked_distance >= chosen_distance:
                continue
            if math.hypot(key.origin.x - ox, key.origin.y - oy) > 1.0:
                continue
            max_stall = (
                ENGAGE_MAX_STALL
                if (best.distance <= (28.0 if context.min_slingshots > 0 else 20.0) and not best.shortfall)
                else 1
            )
            if self.engage_stall.get(key, 0) >= max_stall:
                continue
            if not any(
                math.hypot(enemy.x - key.target.x, enemy.y - key.target.y) <= PLAYER_RADIUS
                for enemy in context.enemies
            ):
                continue
            chosen, chosen_distance = key, ranked_distance
        return chosen

    def engagement_plan(
        self,
        context: AimContext,
        energy: float,
        reserve: float = 1.0,
        gravity: GravityField | None = None,
        obstacles: tuple[tuple[float, float, float], ...] = (),
    ) -> tuple[ShotPlan | None, bool]:
        """Keep refining a near-miss instead of letting the planner jump to another target.

        Returns ``(plan, wait)``: a refined plan for the engaged target, ``(None, True)`` when the
        engaged speed is not yet affordable (waiting keeps the trajectory family intact), or
        ``(None, False)`` when nothing is engaged.
        """
        if context.min_slingshots > 0 and gravity is not None and len(gravity.planet_tuple()) < context.min_slingshots:
            return None, False
        key = self.engaged_key(context)
        if key is None:
            return None, False
        best = self.best_outcome.get(key)
        if context.min_slingshots == 0 and key.speed < 15.0 and energy >= 21.0 and (best is None or (best.distance > 22.0 and not best.shortfall)):
            return None, False
        if key.speed + reserve > energy:
            return None, True
        angle = self._engage_angle(key, gravity, obstacles, context.min_slingshots)
        self._record_attempt(key, angle)
        return ShotPlan(angle % 360.0, key.speed, True, key.target, context.min_slingshots), False

    def _physics_calibrated_step(
        self,
        key: ShotKey,
        base_angle: float,
        real_signed_miss: float,
        max_step: float,
        gravity: GravityField | None,
        obstacles: tuple[tuple[float, float, float], ...],
        min_slingshots: int = 0,
    ) -> float:
        """Compute the angle step that cancels real_signed_miss using the learned physics field's local sensitivity."""
        lever = max(80.0, math.hypot(key.target.x - key.origin.x, key.target.y - key.origin.y))
        step_cap = 1.35 if min_slingshots > 0 else max_step
        step0 = 0.85 * math.degrees(math.atan2(real_signed_miss, lever))
        if abs(step0) < 0.04:
            step0 = 0.04 if real_signed_miss > 0.0 else -0.04
        step0 = max(-step_cap, min(step_cap, step0))
        if gravity is None or gravity.paths_seen == 0:
            return step0

        obs_data = tuple((ox, oy, oradius, oradius * oradius) for ox, oy, oradius in obstacles)
        max_steps = min(30000 if min_slingshots > 0 else 16000, max(2250 + min_slingshots * 6250, int((1.55 * lever / key.speed + 20.0) * 25.0)))
        s0, a0, _, _, _ = _single_target_eval(
            key.origin.x, key.origin.y, key.target.x, key.target.y,
            key.speed, base_angle % 360.0, 0.04, max_steps, gravity, obs_data, min_slingshots,
        )
        if math.isinf(a0):
            return 0.35 * step0 if min_slingshots > 0 else step0

        probe = (0.04 if real_signed_miss > 0.0 else -0.04) if min_slingshots > 0 else step0
        s1, a1, _, _, _ = _single_target_eval(
            key.origin.x, key.origin.y, key.target.x, key.target.y,
            key.speed, (base_angle + probe) % 360.0, 0.04, max_steps, gravity, obs_data, min_slingshots,
        )
        if not math.isinf(a1):
            ds = s1 - s0
            if abs(ds) >= 0.05:
                step1 = -0.90 * real_signed_miss * (probe / ds)
                step1 = max(-step_cap, min(step_cap, step1))
                s2, a2, _, _, _ = _single_target_eval(
                    key.origin.x, key.origin.y, key.target.x, key.target.y,
                    key.speed, (base_angle + step1) % 360.0, 0.04, max_steps, gravity, obs_data, min_slingshots,
                )
                if not math.isinf(a2):
                    if abs(s2) < abs(s0) or abs((s2 - s0) + real_signed_miss) <= abs((s1 - s0) + real_signed_miss) + 0.5:
                        return step1
                else:
                    half_step = 0.5 * step1
                    s3, a3, _, _, _ = _single_target_eval(
                        key.origin.x, key.origin.y, key.target.x, key.target.y,
                        key.speed, (base_angle + half_step) % 360.0, 0.04, max_steps, gravity, obs_data, min_slingshots,
                    )
                    if not math.isinf(a3):
                        return half_step
            return max(-step_cap, min(step_cap, 0.55 * step0)) if min_slingshots > 0 else step0
        return 0.35 * step0 if min_slingshots > 0 else step0

    def _engage_angle(
        self,
        key: ShotKey,
        gravity: GravityField | None = None,
        obstacles: tuple[tuple[float, float, float], ...] = (),
        min_slingshots: int = 0,
    ) -> float:
        best = self.best_outcome[key]
        if best.shortfall and abs(best.signed_miss) < PLAYER_RADIUS:
            tried = [rec.angle for rec in self.attempts.get(key, [])]
            for offset in (0.18, -0.18, 0.32, -0.32, 0.55, -0.55, 0.9, -0.9, 1.4, -1.4):
                candidate = best.angle + offset
                if not any(abs(_angle_delta(candidate, angle)) < 0.03 for angle in tried) and not (
                    obstacles
                    and self._ray_hits_obstacle(
                        key.origin, candidate % 360.0, key.target, obstacles, key.speed, gravity, min_slingshots, True
                    )
                ):
                    return candidate
        if best.distance <= PLAYER_RADIUS:
            step = self._physics_calibrated_step(key, best.angle, best.signed_miss, 0.18, gravity, obstacles, min_slingshots)
            if abs(step) < 0.05:
                step = 0.05 if best.signed_miss >= 0.0 else -0.05
            candidate = best.angle + step
            tried = [rec.angle for rec in self.attempts.get(key, [])]
            if any(abs(_angle_delta(candidate, angle)) < 0.03 for angle in tried):
                candidate = best.angle + (0.10 if step >= 0.0 else -0.10)
            return candidate
        hist = self.history.get(key, [best])
        lever = max(80.0, math.hypot(key.target.x - key.origin.x, key.target.y - key.origin.y))

        def finalize(candidate_angle: float) -> float:
            step_limit = 1.35 if min_slingshots > 0 else ENGAGE_MAX_STEP
            step = max(-step_limit, min(step_limit, _angle_delta(candidate_angle, best.angle)))
            # If an earlier attempt on this side of best.angle crashed into a planet (miss is None),
            # bisect the clear gap between best.angle and the crash instead of repeating the crash.
            crashed_steps = [
                _angle_delta(rec.angle, best.angle)
                for rec in self.attempts.get(key, [])
                if rec.miss is None and 0.04 < abs(_angle_delta(rec.angle, best.angle)) <= ENGAGE_MAX_STEP + 0.5
            ]
            same_side_crashes = [cs for cs in crashed_steps if cs * step > 0.0 and abs(cs) <= abs(step) + 0.12]
            if same_side_crashes:
                nearest_crash = min(same_side_crashes, key=abs)
                if abs(nearest_crash) >= 0.24:
                    step = 0.5 * nearest_crash
                else:
                    step = -0.45 * step
            chosen = best.angle + step
            tried = [rec.angle for rec in self.attempts.get(key, [])] + [o.angle for o in hist]
            if any(abs(_angle_delta(chosen, t)) <= 0.03 for t in tried) or (
                obstacles and self._ray_hits_obstacle(key.origin, chosen % 360.0, key.target, obstacles, key.speed, gravity, min_slingshots, True)
            ):
                sign = 1.0 if step >= 0.0 else -1.0
                base_step = max(0.06 if min_slingshots > 0 else 0.14, min(0.9, 0.5 * math.degrees(math.atan2(best.distance, lever))))
                step_offsets = tuple(sign_m * base_step * mult for mult in (1.0, 2.0, 3.5, 5.5) for sign_m in (1.0, -1.0))
                found_alt = False
                for offset in step_offsets:
                    alt = best.angle + sign * offset
                    if not any(abs(_angle_delta(alt, t)) <= 0.03 for t in tried) and not (
                        obstacles and self._ray_hits_obstacle(key.origin, alt % 360.0, key.target, obstacles, key.speed, gravity, min_slingshots, True)
                    ):
                        chosen = alt
                        found_alt = True
                        break
                if not found_alt and any(abs(_angle_delta(chosen, t)) <= 0.03 for t in tried):
                    for offset in step_offsets:
                        alt = best.angle + sign * offset
                        if not any(abs(_angle_delta(alt, t)) <= 0.03 for t in tried):
                            chosen = alt
                            break
            return chosen

        # 1. Bracketed root: shots on both sides of the target -> interpolate between the tightest pair.
        left = [o for o in hist if o.signed_miss > 0.0]
        right = [o for o in hist if o.signed_miss < 0.0]
        if left and right:
            a = min(left, key=lambda o: o.signed_miss)
            b = max(right, key=lambda o: o.signed_miss)
            span = _angle_delta(b.angle, a.angle)
            if 0.005 <= abs(span) <= 2.0 * ENGAGE_MAX_STEP + 1.5:
                t = a.signed_miss / (a.signed_miss - b.signed_miss)
                t = min(0.85, max(0.15, t))  # stay strictly inside the bracket (regula falsi safeguard)
                return finalize(a.angle + t * span)

        # 2. Secant through the best shot and the nearest other measured angle.
        others = sorted(
            (o for o in hist if abs(_angle_delta(o.angle, best.angle)) >= 0.02),
            key=lambda o: o.distance,
        )
        if others:
            other = others[0]
            d_angle = _angle_delta(best.angle, other.angle)
            d_miss = best.signed_miss - other.signed_miss
            if abs(d_miss) >= 0.3:
                slope = d_miss / d_angle
                if abs(slope) >= 0.4:
                    return finalize(best.angle - 0.88 * best.signed_miss / slope)

        # 3. First near-miss: physics-calibrated step using local trajectory sensitivity in the learned field.
        step = self._physics_calibrated_step(key, best.angle, best.signed_miss, ENGAGE_MAX_STEP, gravity, obstacles, min_slingshots)
        return finalize(best.angle + step)

    def is_exhausted(self, key: ShotKey) -> bool:
        """Check if all probe offsets have already been tried without success."""
        return self.probe_streak.get(key, 0) >= len(PROBE_OFFSETS)

    def correct(
        self,
        context: AimContext,
        plan: ShotPlan,
        obstacles: tuple[tuple[float, float, float], ...] = (),
        gravity: GravityField | None = None,
    ) -> ShotPlan:
        """Stabilized feedback: proportional/secant correction when measurements exist, and a
        bounded obstacle-aware probe whenever the planner re-proposes an aim that already failed."""
        min_slingshots = context.min_slingshots
        key = ShotKey.for_plan(context, plan)
        outcomes = self.matching_observations(key)
        if plan.learned_field:
            outcomes = tuple(
                outcome
                for outcome in outcomes
                if outcome.learned_field
                and outcome.distance > PLAYER_RADIUS
                and abs(_angle_delta(plan.angle, outcome.angle)) <= FEEDBACK_MATCH_RADIUS
            )
        refined = plan
        secant_applied = False
        if outcomes and outcomes[-1].distance <= PLAYER_RADIUS:
            previous = outcomes[-1]
            tried = [record.angle for record in self.attempts.get(key, [])]
            offsets = (0.05, -0.05, 0.10, -0.10, 0.18, -0.18, 0.30, -0.30)
            angle = next((previous.angle + offset for offset in offsets if not any(abs(_angle_delta(previous.angle + offset, old)) < 0.03 for old in tried)), previous.angle + 0.10)
            if not self._ray_hits_obstacle(key.origin, angle, key.target, obstacles, plan.speed, gravity, min_slingshots, plan.learned_field):
                refined = ShotPlan(angle, plan.speed, plan.learned_field, plan.target, plan.slingshots, plan.flight_frames)
                secant_applied = True
        elif len(outcomes) >= 2 and outcomes[-1].distance > PLAYER_RADIUS:
            secant_plan = self._secant_plan(plan, outcomes, min_slingshots)
            if (
                secant_plan is not None
                and not self._already_failed(key, secant_plan.angle, min_slingshots)
                and not self._ray_hits_obstacle(
                    key.origin, secant_plan.angle, key.target, obstacles, plan.speed, gravity, min_slingshots, plan.learned_field
                )
            ):
                refined = secant_plan
                secant_applied = True
        elif len(outcomes) == 1 and PLAYER_RADIUS < outcomes[0].distance <= (65.0 if min_slingshots > 0 else 55.0):
            prop_plan = self._proportional_plan(key, plan, outcomes[0], gravity, obstacles, min_slingshots)
            if (
                prop_plan is not None
                and not self._already_failed(key, prop_plan.angle, min_slingshots)
                and not self._ray_hits_obstacle(
                    key.origin, prop_plan.angle, key.target, obstacles, plan.speed, gravity, min_slingshots, plan.learned_field
                )
            ):
                refined = prop_plan
                secant_applied = True

        blocked_by_obstacle = self._ray_hits_obstacle(
            key.origin, refined.angle, key.target, obstacles, refined.speed, gravity, min_slingshots, refined.learned_field
        )
        failed_angle = self._already_failed(key, refined.angle, min_slingshots)
        if plan.learned_field:
            failed_angle = failed_angle and any(
                outcome.learned_field
                and outcome.distance > PLAYER_RADIUS
                and abs(_angle_delta(refined.angle, outcome.angle)) <= FEEDBACK_MATCH_RADIUS
                for outcome in outcomes
            )
        if (not secant_applied and failed_angle) or blocked_by_obstacle:
            if not self.is_exhausted(key):
                refined = self._probe(key, refined, obstacles, gravity, min_slingshots)
        elif not failed_angle:
            self.probe_streak.pop(key, None)
        self._record_attempt(key, refined.angle)
        return refined

    def _proportional_plan(
        self,
        key: ShotKey,
        plan: ShotPlan,
        outcome: ShotOutcome,
        gravity: GravityField | None = None,
        obstacles: tuple[tuple[float, float, float], ...] = (),
        min_slingshots: int = 0,
    ) -> ShotPlan | None:
        if outcome.shortfall and abs(outcome.signed_miss) < PLAYER_RADIUS:
            return None
        max_ang_diff = 1.8 if min_slingshots > 0 else 6.0
        if abs(_angle_delta(plan.angle, outcome.angle)) > max_ang_diff:
            return None
        step_deg = self._physics_calibrated_step(key, outcome.angle, outcome.signed_miss, 1.8, gravity, obstacles, min_slingshots)
        if abs(step_deg) < 0.04:
            return None
        return ShotPlan((outcome.angle + step_deg) % 360.0, plan.speed, plan.learned_field, plan.target, plan.slingshots, plan.flight_frames)

    def _secant_plan(self, plan: ShotPlan, outcomes: tuple[ShotOutcome, ...], min_slingshots: int = 0) -> ShotPlan | None:
        latest, previous = outcomes[-1], outcomes[-2]
        if any(outcome.shortfall and abs(outcome.signed_miss) < PLAYER_RADIUS for outcome in (latest, previous)):
            return None
        if min_slingshots > 0 and (latest.distance > 45.0 or previous.distance > 80.0):
            return None
        max_ang_diff = 1.8 if min_slingshots > 0 else 8.0
        if abs(_angle_delta(plan.angle, latest.angle)) > max_ang_diff:
            return None
        angle_delta = _angle_delta(latest.angle, previous.angle)
        miss_delta = latest.signed_miss - previous.signed_miss
        if abs(angle_delta) < 0.05 or abs(angle_delta) > 8.0 or abs(miss_delta) < 0.5:
            return None
        correction = -0.85 * latest.signed_miss * angle_delta / miss_delta
        # Clamp instead of rejecting: a rejected secant used to fall through to the wide probe.
        correction = max(-SECANT_MAX_STEP, min(SECANT_MAX_STEP, correction))
        return ShotPlan((latest.angle + correction) % 360.0, plan.speed, plan.learned_field, plan.target, plan.slingshots, plan.flight_frames)

    def _already_failed(self, key: ShotKey, angle: float, min_slingshots: int = 0) -> bool:
        match_rad = 0.10 if min_slingshots > 0 else FEEDBACK_MATCH_RADIUS
        return any(
            (record.miss is None or record.miss > PLAYER_RADIUS)
            and abs(_angle_delta(record.angle, angle)) <= match_rad
            for record in self.attempts.get(key, [])
        )

    def _ray_hits_obstacle(
        self,
        origin: Point,
        angle: float,
        target: Point,
        obstacles: tuple[tuple[float, float, float], ...],
        speed: float = 10.0,
        gravity: GravityField | None = None,
        min_slingshots: int = 0,
        learned_field: bool = False,
    ) -> bool:
        for c_spd, c_ang in self.crashed_angles.get(origin, ()):
            if abs(c_spd - speed) < 0.1 and abs(_angle_delta(angle, c_ang)) <= (0.45 if min_slingshots > 0 else 1.6):
                return True
        if learned_field or not obstacles or min_slingshots > 0:
            return False
        dist = math.hypot(target.x - origin.x, target.y - origin.y)
        rad = math.radians(angle)
        ray_dx = dist * math.cos(rad)
        ray_dy = -dist * math.sin(rad)
        seg_sq = ray_dx * ray_dx + ray_dy * ray_dy
        if seg_sq == 0.0:
            return False
        spd_sq = max(25.0, speed * speed)
        for ox, oy, oradius in obstacles:
            r = max(20.0, oradius - 6.0)
            cap_r = r * math.sqrt(1.0 + (r * r) / (5.0 * spd_sq)) + 4.0
            r_sq = cap_r * cap_r
            u = ((ox - origin.x) * ray_dx + (oy - origin.y) * ray_dy) / seg_sq
            if u <= 0.0:
                continue
            frac = min(1.0, u)
            if (origin.x + frac * ray_dx - ox) ** 2 + (origin.y + frac * ray_dy - oy) ** 2 <= r_sq:
                return True
        return False

    def _probe(
        self,
        key: ShotKey,
        plan: ShotPlan,
        obstacles: tuple[tuple[float, float, float], ...] = (),
        gravity: GravityField | None = None,
        min_slingshots: int = 0,
    ) -> ShotPlan:
        # Instead of fixed blind offsets (+3, -3, +7...), simulate fine physics trajectory steps
        # around the base plan angle to find an angle that passes closest to the target without crashing!
        if gravity is not None:
            ctx = AimContext(key.origin, (key.target,), 0, min_slingshots)
            obs_data = tuple((ox, oy, oradius, oradius * oradius) for ox, oy, oradius in obstacles)
            best_cand_angle = None
            best_cand_miss = math.inf
            max_s = 12000 if min_slingshots > 0 else 4500
            probe_deltas = (
                (0.08, -0.08, 0.16, -0.16, 0.28, -0.28, 0.45, -0.45, 0.70, -0.70)
                if min_slingshots > 0
                else (0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0)
            )
            for delta in probe_deltas:
                cand = (plan.angle + delta) % 360.0
                if self._already_failed(key, cand, min_slingshots):
                    continue
                _, miss, _, _, _ = _single_target_eval(
                    key.origin.x, key.origin.y, key.target.x, key.target.y,
                    plan.speed, cand, 0.04, max_s, gravity, obs_data, min_slingshots,
                )
                if not math.isinf(miss) and miss < best_cand_miss:
                    best_cand_miss = miss
                    best_cand_angle = cand
            if best_cand_angle is not None:
                return ShotPlan(best_cand_angle, plan.speed, plan.learned_field, plan.target, plan.slingshots)

        if min_slingshots > 0:
            slingshot_probe_offsets = (0.2, -0.2, 0.4, -0.4, 0.65, -0.65, 0.95, -0.95)
            streak = self.probe_streak.get(key, 0)
            while streak < len(slingshot_probe_offsets):
                offset = slingshot_probe_offsets[streak]
                streak += 1
                cand_angle = (plan.angle + offset) % 360.0
                if not self._already_failed(key, cand_angle, min_slingshots):
                    self.probe_streak[key] = streak
                    return ShotPlan(cand_angle, plan.speed, plan.learned_field, plan.target, plan.slingshots)
            self.probe_streak[key] = len(slingshot_probe_offsets)
            return plan

        streak = self.probe_streak.get(key, 0)
        while streak < len(PROBE_OFFSETS):
            offset = PROBE_OFFSETS[streak]
            streak += 1
            cand_angle = (plan.angle + offset) % 360.0
            if not self._ray_hits_obstacle(key.origin, cand_angle, key.target, obstacles, plan.speed, gravity, min_slingshots, plan.learned_field):
                self.probe_streak[key] = streak
                return ShotPlan(cand_angle, plan.speed, plan.learned_field, plan.target, plan.slingshots)
        self.probe_streak[key] = len(PROBE_OFFSETS)
        return plan

    def _record_attempt(self, key: ShotKey, angle: float) -> None:
        records = self.attempts.setdefault(key, [])
        records.append(AttemptRecord(angle))
        del records[:-ATTEMPT_MEMORY]
        if len(self.attempts) > 64:
            oldest = next(iter(self.attempts))
            self.attempts.pop(oldest)
            self.probe_streak.pop(oldest, None)
