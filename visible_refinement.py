from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final, Protocol

SPEED_TIERS: Final = (5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0)
SPEED_OFFSETS: Final = (-2.0, -1.0, -0.5, -0.25, -0.1, -0.05, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
ANGLE_OFFSETS: Final = (0.0, -0.002, 0.002)
MAX_REFINEMENT_CALLS: Final = 110
MAX_MISS: Final = 4.0


@dataclass(frozen=True, slots=True)
class EvaluationInput:
    angle: float
    speed: float
    target: tuple[float, float]
    min_slingshots: int
    horizon_frames: int = 1998


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    signed_miss: float
    miss: float
    confidence: float
    flight_frames: float
    target: tuple[float, float]
    slingshots: int


class Evaluator(Protocol):
    def __call__(self, candidate: EvaluationInput, /) -> EvaluationResult: ...


@dataclass(frozen=True, slots=True)
class RefinementResult:
    plan: EvaluationInput | None
    evaluation: EvaluationResult | None
    evaluation_count: int


@dataclass(frozen=True, slots=True)
class RefinementRequest:
    finalists: tuple[EvaluationInput, ...]
    energy: float
    min_slingshots: int
    crashed_angles: tuple[tuple[float, float], ...] = ()
    max_enemy_distance: float | None = None


def affordable_speed_tiers(energy: float, *, min_slingshots: int) -> tuple[float, ...]:
    """Return affordable standard tiers in established preference order."""
    tiers = tuple(speed for speed in SPEED_TIERS if math.isfinite(energy) and speed <= energy)
    preferred = (15.0, 10.0, 20.0) if min_slingshots >= 4 else (15.0, 20.0, 10.0)
    ordered = (*[speed for speed in preferred if speed in tiers], *sorted(set(tiers) - set(preferred)))
    return tuple(ordered)


def constrained_horizon_frames(max_enemy_distance: float, speed: float, *, min_slingshots: int) -> int:
    """Compute the route horizon for a slingshot-constrained shot."""
    if min_slingshots <= 0:
        return 1998
    if not math.isfinite(max_enemy_distance) or not math.isfinite(speed) or speed <= 0.0:
        return 1998
    return min(1998, max(420 + 160 * min_slingshots, math.ceil(2.4 * max_enemy_distance / speed + 100)))


def preserve_seed_angles(angles: Iterable[float]) -> tuple[float, ...]:
    """Normalize and exactly deduplicate angles without coarse-bin replacement."""
    return tuple(sorted({angle % 360.0 for angle in angles if math.isfinite(angle)}))


def _wire_angle(angle: float) -> float:
    rounded = round(angle % 360.0, 4)
    return 0.0 if rounded >= 360.0 else rounded


def _wire_speed(speed: float, energy: float) -> float | None:
    if not math.isfinite(speed) or not math.isfinite(energy) or energy < 0.01:
        return None
    affordable_cap = min(50.0, energy)
    rounded = round(min(affordable_cap, max(0.01, speed)), 2)
    return min(rounded, math.floor(affordable_cap * 100.0) / 100.0)


def _eligible(candidate: EvaluationInput, result: EvaluationResult, slingshots: int) -> bool:
    return (
        all(math.isfinite(value) for value in (candidate.angle, candidate.speed, result.signed_miss, result.miss,
                                                result.confidence, result.flight_frames))
        and result.miss <= MAX_MISS
        and result.target == candidate.target
        and result.slingshots >= slingshots
    )


def _cost(result: EvaluationResult, speed: float) -> float:
    return result.miss + 0.01 * result.flight_frames + 0.1 * speed


def _is_blocked(candidate: EvaluationInput, crashed_angles: tuple[tuple[float, float], ...]) -> bool:
    return any(
        abs(crashed_speed - candidate.speed) < 0.1
        and abs((candidate.angle - crashed_angle + 180.0) % 360.0 - 180.0) <= 1.4
        for crashed_speed, crashed_angle in crashed_angles
    )


def _route_horizon(candidate: EvaluationInput, max_enemy_distance: float | None) -> EvaluationInput:
    if candidate.min_slingshots <= 0 or max_enemy_distance is None:
        return candidate
    required = constrained_horizon_frames(
        max_enemy_distance,
        candidate.speed,
        min_slingshots=candidate.min_slingshots,
    )
    horizon = min(1998, max(candidate.horizon_frames, required))
    return EvaluationInput(candidate.angle, candidate.speed, candidate.target,
                           candidate.min_slingshots, horizon)


def _neighbors(
    candidate: EvaluationInput,
    energy: float,
    max_enemy_distance: float | None,
) -> tuple[EvaluationInput, ...]:
    pairs = (
        (candidate.angle - 0.004, candidate.speed),
        (candidate.angle + 0.004, candidate.speed),
        (candidate.angle, candidate.speed - 0.01),
        (candidate.angle, candidate.speed + 0.01),
    )
    neighbors: list[EvaluationInput] = []
    for angle, speed in pairs:
        wire_speed = _wire_speed(speed, energy)
        if wire_speed is not None:
            neighbors.append(_route_horizon(
                EvaluationInput(_wire_angle(angle), wire_speed, candidate.target,
                                candidate.min_slingshots, candidate.horizon_frames),
                max_enemy_distance,
            ))
    return tuple(neighbors)


def refine_wire_speed(
    request: RefinementRequest,
    evaluator: Evaluator,
) -> RefinementResult:
    """Refine at most two exact finalists with a strict 110-call shared budget."""
    if request.min_slingshots > 0:
        evaluations: dict[EvaluationInput, EvaluationResult | None] = {}
        actual_calls = 0

        def constrained_evaluate(candidate: EvaluationInput) -> EvaluationResult | None:
            nonlocal actual_calls
            if candidate in evaluations:
                return evaluations[candidate]
            if _is_blocked(candidate, request.crashed_angles):
                evaluations[candidate] = None
                return None
            actual_calls += 1
            result = evaluator(candidate)
            evaluations[candidate] = result
            return result

        chosen: EvaluationInput | None = None
        chosen_result: EvaluationResult | None = None
        for original in request.finalists[:2]:
            if not all(math.isfinite(value) for value in (original.angle, original.speed)):
                continue
            base_speed = _wire_speed(original.speed, request.energy)
            if base_speed is None:
                continue
            base = _route_horizon(
                EvaluationInput(_wire_angle(original.angle), base_speed, original.target,
                                request.min_slingshots, original.horizon_frames),
                request.max_enemy_distance,
            )
            base_result = constrained_evaluate(base)
            if base_result is None or not _eligible(base, base_result, request.min_slingshots):
                continue
            candidates = [(base, base_result)]
            for angle_offset, speed_offset in ((-0.002, 0.0), (0.002, 0.0), (0.0, -0.05), (0.0, 0.05)):
                speed = _wire_speed(base.speed + speed_offset, request.energy)
                if speed is None:
                    continue
                candidate = _route_horizon(
                    EvaluationInput(_wire_angle(base.angle + angle_offset), speed,
                                    base.target, request.min_slingshots, base.horizon_frames),
                    request.max_enemy_distance,
                )
                result = constrained_evaluate(candidate)
                if result is not None and _eligible(candidate, result, request.min_slingshots):
                    candidates.append((candidate, result))
            candidate, result = min(candidates, key=lambda item: _cost(item[1], item[0].speed))
            if chosen_result is None or _cost(result, candidate.speed) < _cost(chosen_result, chosen.speed):
                chosen, chosen_result = candidate, result
        return RefinementResult(chosen, chosen_result, actual_calls)

    budget = MAX_REFINEMENT_CALLS
    evaluations: dict[EvaluationInput, EvaluationResult | None] = {}
    actual_calls = 0

    def evaluate(candidate: EvaluationInput) -> EvaluationResult | None:
        nonlocal actual_calls, budget
        if candidate in evaluations:
            return evaluations[candidate]
        if _is_blocked(candidate, request.crashed_angles):
            evaluations[candidate] = None
            return None
        if budget <= 0:
            return None
        budget -= 1
        actual_calls += 1
        result = evaluator(candidate)
        evaluations[candidate] = result
        return result

    chosen: EvaluationInput | None = None
    chosen_result: EvaluationResult | None = None
    for original in request.finalists[:2]:
        if not all(math.isfinite(value) for value in (original.angle, original.speed)):
            continue
        base_speed = _wire_speed(original.speed, request.energy)
        if base_speed is None:
            continue
        base = _route_horizon(
            EvaluationInput(_wire_angle(original.angle), base_speed, original.target,
                            request.min_slingshots, original.horizon_frames),
            request.max_enemy_distance,
        )
        base_result = evaluate(base)
        if base_result is None:
            continue

        base_is_measurable = all(math.isfinite(value) for value in (
            base_result.signed_miss, base_result.miss, base_result.confidence, base_result.flight_frames
        ))
        base_cost = _cost(base_result, base.speed) if base_is_measurable else math.inf
        if request.min_slingshots == 0 and chosen is None:
            chosen, chosen_result = base, base_result if base_is_measurable else None

        if request.min_slingshots > 0 and _eligible(base, base_result, request.min_slingshots):
            safe_original = True
            for neighbor in _neighbors(base, request.energy, request.max_enemy_distance):
                neighbor_result = evaluate(neighbor)
                safe_original = safe_original and neighbor_result is not None and _eligible(
                    neighbor, neighbor_result, request.min_slingshots
                )
            if not safe_original:
                continue
            if chosen is None:
                chosen, chosen_result = base, base_result

        candidates: dict[EvaluationInput, EvaluationResult] = {}
        for offset in (0.0, *SPEED_OFFSETS):
            speed = _wire_speed(base_speed + offset, request.energy)
            if speed is None:
                continue
            for angle_offset in ANGLE_OFFSETS:
                candidate = _route_horizon(
                    EvaluationInput(_wire_angle(base.angle + angle_offset), speed,
                                    base.target, request.min_slingshots, base.horizon_frames),
                    request.max_enemy_distance,
                )
                result = evaluate(candidate)
                if result is not None and _eligible(candidate, result, request.min_slingshots):
                    candidates[candidate] = result

        ranked_candidates = sorted(
            candidates.items(), key=lambda item: _cost(item[1], item[0].speed)
        )
        for candidate, result in ranked_candidates[:3]:
            robust = True
            for neighbor in _neighbors(candidate, request.energy, request.max_enemy_distance):
                neighbor_result = evaluate(neighbor)
                robust = robust and neighbor_result is not None and _eligible(
                    neighbor, neighbor_result, request.min_slingshots
                )
            candidate_cost = _cost(result, candidate.speed)
            if robust and candidate_cost + 1e-12 < base_cost:
                if chosen_result is None or chosen is None or candidate_cost < _cost(chosen_result, chosen.speed):
                    chosen, chosen_result = candidate, result

    return RefinementResult(chosen, chosen_result, actual_calls)
