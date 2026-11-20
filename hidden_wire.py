from __future__ import annotations

import math
import os
from dataclasses import dataclass
from enum import StrEnum, unique

from aim_feedback import ENGAGE_RADIUS, FEEDBACK_MATCH_RADIUS, SECANT_MAX_STEP, ShotKey, ShotOutcome
from gravity import GravityField, Point
from strategy import PLAYER_RADIUS, ShotPlan, _single_target_eval, _wire_angle_4dp

WIRE_DT = 0.04
ORDINARY_HORIZON_FRAMES = 600
CONSTRAINED_HORIZON_FRAMES = 1100


@unique
class WireChoiceReason(StrEnum):
    CORRECTED_ELIGIBLE = "corrected_wire_plan_eligible"
    CORRECTED_UNMEASURABLE = "corrected_unmeasurable_original_kept"
    ORIGINAL_HIT_PRESERVED = "original_predicted_hit_preserved"
    OBSERVED_MISS_RETRY = "correction_preferred_over_observed_miss"
    BOTH_UNMEASURABLE = "both_unmeasurable_exploration_kept"
    ALTERNATE_WIRE_HIT = "alternate_route_wire_hit"
    ALTERNATES_NO_WIRE_HIT = "alternate_shortlist_no_wire_hit"


@dataclass(frozen=True, slots=True)
class WireValidationContext:
    origin: Point
    enemies: tuple[tuple[float, float], ...]
    gravity: GravityField
    obstacles: tuple[tuple[float, float, float], ...]
    min_slingshots: int
    observations: tuple[ShotOutcome, ...] = ()


@dataclass(frozen=True, slots=True)
class WireEvaluation:
    angle: float
    signed_miss: float
    miss: float
    confidence: float

    @property
    def measurable(self) -> bool:
        return math.isfinite(self.signed_miss) and math.isfinite(self.miss) and math.isfinite(self.confidence)

    @property
    def hit(self) -> bool:
        return self.measurable and self.miss <= PLAYER_RADIUS


@dataclass(frozen=True, slots=True)
class WirePlanChoice:
    plan: ShotPlan
    reason: WireChoiceReason
    evaluations: tuple[WireEvaluation, ...]


def wire_angle(angle: float) -> float:
    return _wire_angle_4dp(angle)


def _finite(value: float) -> float:
    return value if math.isfinite(value) else math.inf


def validate_hidden_wire_plan(
    original: ShotPlan,
    corrected: ShotPlan,
    context: WireValidationContext,
    alternate_plans: tuple[ShotPlan, ...] = (),
) -> WirePlanChoice:
    origin_x, origin_y = context.origin.x, context.origin.y
    cap_frames = CONSTRAINED_HORIZON_FRAMES if context.min_slingshots > 0 else ORDINARY_HORIZON_FRAMES
    candidates = tuple((
        (_finite(wire_angle(plan.angle)), _finite(plan.speed), _finite(plan.target.x), _finite(plan.target.y)),
        plan,
    ) for plan in (original, corrected))
    candidate_plans = {
        candidate: plan
        for candidate, plan in reversed(candidates)
    }
    unique_candidates = tuple(candidate_plans)
    outcomes: dict[tuple[float, float, float, float], WireEvaluation] = {}
    for candidate in unique_candidates:
        angle, speed, target_x, target_y = candidate
        plan = candidate_plans[candidate]
        if (
            speed <= 0.0
            or not math.isfinite(speed)
            or not math.isfinite(angle)
            or not math.isfinite(target_x)
            or not math.isfinite(target_y)
            or not math.isfinite(plan.flight_frames)
        ):
            outcomes[candidate] = WireEvaluation(angle, math.inf, math.inf, 0.0)
            continue
        target = plan.target
        distance = math.hypot(target.x - origin_x, target.y - origin_y)
        horizon_frames = min(
            cap_frames,
            max(120, math.ceil(2.5 * distance / speed + 60), math.ceil(plan.flight_frames + 25)),
        )
        wire_margin = 2.0 if context.min_slingshots > 0 else 4.0
        obstacle_data = tuple(
            (x, y, radius, radius * radius)
            for x, y, raw_radius in context.obstacles
            for radius in (raw_radius + wire_margin,)
        )
        signed_miss, miss, confidence, _flight_time, _actual_index = _single_target_eval(
            origin_x,
            origin_y,
            target.x,
            target.y,
            speed,
            angle,
            WIRE_DT,
            round(horizon_frames / WIRE_DT),
            context.gravity,
            obstacle_data,
            context.min_slingshots,
            context.enemies,
        )
        outcomes[candidate] = WireEvaluation(angle, signed_miss, miss, confidence)

    original_key = (
        _finite(wire_angle(original.angle)), _finite(original.speed), _finite(original.target.x), _finite(original.target.y)
    )
    corrected_key = (
        _finite(wire_angle(corrected.angle)), _finite(corrected.speed), _finite(corrected.target.x), _finite(corrected.target.y)
    )
    original_result = outcomes[original_key]
    corrected_result = outcomes[corrected_key]
    if not corrected_result.measurable:
        chosen, reason = (original, WireChoiceReason.CORRECTED_UNMEASURABLE) if original_result.measurable else (
            corrected,
            WireChoiceReason.BOTH_UNMEASURABLE,
        )
    elif original_result.hit and not corrected_result.hit:
        observed = next((
            outcome for outcome in reversed(context.observations)
            if math.hypot(outcome.key.origin.x - context.origin.x, outcome.key.origin.y - context.origin.y) <= PLAYER_RADIUS
            and math.hypot(outcome.key.target.x - original.target.x, outcome.key.target.y - original.target.y) <= PLAYER_RADIUS
            and abs(outcome.key.speed - original.speed) <= 0.6
            and abs((wire_angle(outcome.angle) - original_result.angle + 180.0) % 360.0 - 180.0) <= FEEDBACK_MATCH_RADIUS
        ), None)
        max_retry_dist = 80.0 if context.min_slingshots > 0 else max(ENGAGE_RADIUS, 60.0)
        if (
            observed is not None
            and not observed.shortfall
            and PLAYER_RADIUS < observed.distance <= max_retry_dist
            and corrected.target == original.target
            and abs(corrected.speed - original.speed) <= 0.6
            and abs((corrected_result.angle - original_result.angle + 180.0) % 360.0 - 180.0) <= SECANT_MAX_STEP + 0.5
            and (corrected_result.miss <= observed.distance + 4.0 or original_result.confidence < 0.75)
        ):
            chosen, reason = corrected, WireChoiceReason.OBSERVED_MISS_RETRY
        else:
            chosen, reason = original, WireChoiceReason.ORIGINAL_HIT_PRESERVED
    else:
        chosen, reason = corrected, WireChoiceReason.CORRECTED_ELIGIBLE
    evaluations = [outcomes[candidate] for candidate in unique_candidates]
    if not any(outcomes[key].hit for key in (original_key, corrected_key)) and alternate_plans:
        wire_margin = 2.0 if context.min_slingshots > 0 else 4.0
        for alternate in alternate_plans[:4]:
            angle = _finite(wire_angle(alternate.angle))
            speed = _finite(alternate.speed)
            target_x = _finite(alternate.target.x)
            target_y = _finite(alternate.target.y)
            if (
                speed <= 0.0
                or not math.isfinite(angle)
                or not math.isfinite(target_x)
                or not math.isfinite(target_y)
                or not math.isfinite(alternate.flight_frames)
            ):
                evaluations.append(WireEvaluation(angle, math.inf, math.inf, 0.0))
                continue
            distance = math.hypot(target_x - origin_x, target_y - origin_y)
            horizon_frames = min(
                cap_frames,
                max(120, math.ceil(2.5 * distance / speed + 60), math.ceil(alternate.flight_frames + 25)),
            )
            obstacle_data = tuple(
                (x, y, radius, radius * radius)
                for x, y, raw_radius in context.obstacles
                for radius in (raw_radius + wire_margin,)
            )
            signed_miss, miss, confidence, flight_time, _actual_index = _single_target_eval(
                origin_x, origin_y, target_x, target_y, speed, angle, WIRE_DT,
                round(horizon_frames / WIRE_DT), context.gravity, obstacle_data,
                context.min_slingshots, context.enemies,
            )
            evaluation = WireEvaluation(angle, signed_miss, miss, confidence)
            evaluations.append(evaluation)
            if evaluation.hit:
                chosen, reason = alternate, WireChoiceReason.ALTERNATE_WIRE_HIT
                break
        else:
            reason = WireChoiceReason.ALTERNATES_NO_WIRE_HIT
    canonical = ShotPlan(
        _finite(wire_angle(chosen.angle)), chosen.speed, chosen.learned_field, chosen.target, chosen.slingshots, chosen.flight_frames
    )
    return WirePlanChoice(canonical, reason, tuple(evaluations))


def retry_hidden_route(original: ShotPlan, context: WireValidationContext) -> WirePlanChoice | None:
    """Try at most six alternate target/speed routes, accepting only a wire hit."""
    if (
        os.environ.get("NW_HIDDEN_ROUTE_RETRY") != "1"
        or context.min_slingshots != 0
        or context.gravity.paths_seen < 4
    ):
        return None

    alternatives = tuple(
        target for target in context.enemies
        if math.hypot(target[0] - original.target.x, target[1] - original.target.y) > PLAYER_RADIUS
    )[:2]
    speeds = tuple(dict.fromkeys((original.speed, original.speed * 0.8, original.speed * 0.6)))
    origin_x, origin_y = context.origin.x, context.origin.y
    for target_x, target_y in alternatives:
        distance = math.hypot(target_x - origin_x, target_y - origin_y)
        for speed in speeds:
            angle = wire_angle(math.degrees(math.atan2(origin_y - target_y, target_x - origin_x)))
            horizon_frames = min(ORDINARY_HORIZON_FRAMES, max(120, math.ceil(2.5 * distance / speed + 60)))
            obstacle_data = tuple(
                (x, y, radius, radius * radius)
                for x, y, raw_radius in context.obstacles
                for radius in (raw_radius + 4.0,)
            )
            signed_miss, miss, confidence, flight_frames, _actual_index = _single_target_eval(
                origin_x, origin_y, target_x, target_y, speed, angle, WIRE_DT,
                round(horizon_frames / WIRE_DT), context.gravity, obstacle_data, 0, context.enemies,
            )
            evaluation = WireEvaluation(angle, signed_miss, miss, confidence)
            if evaluation.hit:
                plan = ShotPlan(angle, speed, False, Point(target_x, target_y), 0, flight_frames)
                return WirePlanChoice(plan, WireChoiceReason.ALTERNATE_WIRE_HIT, (evaluation,))
    return None
