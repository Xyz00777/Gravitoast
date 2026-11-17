from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum, unique

from gravity import GravityField, Point
from strategy import PLAYER_RADIUS, ShotPlan, _capture_radius, _single_target_eval

WIRE_DT = 0.04
ORDINARY_HORIZON_FRAMES = 600
CONSTRAINED_HORIZON_FRAMES = 1100


@unique
class WireChoiceReason(StrEnum):
    CORRECTED_ELIGIBLE = "corrected_wire_plan_eligible"
    CORRECTED_UNMEASURABLE = "corrected_unmeasurable_original_kept"
    ORIGINAL_HIT_PRESERVED = "original_predicted_hit_preserved"
    BOTH_UNMEASURABLE = "both_unmeasurable_exploration_kept"


@dataclass(frozen=True, slots=True)
class WireValidationContext:
    origin: Point
    enemies: tuple[tuple[float, float], ...]
    gravity: GravityField
    obstacles: tuple[tuple[float, float, float], ...]
    min_slingshots: int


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
    rounded = float(f"{angle % 360.0:.4f}")
    return 0.0 if rounded >= 360.0 else rounded


def _finite(value: float) -> float:
    return value if math.isfinite(value) else math.inf


def validate_hidden_wire_plan(
    original: ShotPlan,
    corrected: ShotPlan,
    context: WireValidationContext,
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
    outcomes: dict[tuple[float, float, Point], WireEvaluation] = {}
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
        obstacle_data = tuple(
            (x, y, radius, radius * radius)
            for x, y, raw_radius in context.obstacles
            for radius in (_capture_radius(raw_radius, speed),)
        )
        signed_miss, miss, confidence, _flight_time = _single_target_eval(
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
        chosen, reason = original, WireChoiceReason.ORIGINAL_HIT_PRESERVED
    else:
        chosen, reason = corrected, WireChoiceReason.CORRECTED_ELIGIBLE
    canonical = ShotPlan(
        _finite(wire_angle(chosen.angle)), chosen.speed, chosen.learned_field, chosen.target, chosen.slingshots, chosen.flight_frames
    )
    return WirePlanChoice(canonical, reason, tuple(outcomes[candidate] for candidate in unique_candidates))
