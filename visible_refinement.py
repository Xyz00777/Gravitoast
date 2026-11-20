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


class BatchEvaluator(Protocol):
    def __call__(self, candidates: tuple[EvaluationInput, ...], /) -> tuple[EvaluationResult, ...]: ...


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
        and abs((candidate.angle - crashed_angle + 180.0) % 360.0 - 180.0) <= 1.4 + 1e-9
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
    batch_evaluator: BatchEvaluator | None = getattr(evaluator, "batch", None)
    if request.min_slingshots > 0:
        evaluations: dict[EvaluationInput, EvaluationResult | None] = {}
        actual_calls = 0

        def constrained_evaluate_many(candidates_to_eval: tuple[EvaluationInput, ...]) -> None:
            nonlocal actual_calls
            pending: list[EvaluationInput] = []
            for candidate in candidates_to_eval:
                if candidate in evaluations:
                    continue
                if _is_blocked(candidate, request.crashed_angles):
                    evaluations[candidate] = None
                    continue
                if candidate not in pending:
                    pending.append(candidate)
            if not pending:
                return
            if batch_evaluator is not None and len(pending) > 1:
                results = batch_evaluator(tuple(pending))
                actual_calls += len(pending)
                for candidate, result in zip(pending, results, strict=True):
                    evaluations[candidate] = result
            else:
                for candidate in pending:
                    actual_calls += 1
                    evaluations[candidate] = evaluator(candidate)

        def constrained_evaluate(candidate: EvaluationInput) -> EvaluationResult | None:
            constrained_evaluate_many((candidate,))
            return evaluations.get(candidate)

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
            offsets = ((-0.002, 0.0), (0.002, 0.0), (0.0, -0.05), (0.0, 0.05))
            probe_candidates: list[EvaluationInput] = []
            for angle_offset, speed_offset in offsets:
                speed = _wire_speed(base.speed + speed_offset, request.energy)
                if speed is None:
                    continue
                probe_candidates.append(_route_horizon(
                    EvaluationInput(_wire_angle(base.angle + angle_offset), speed,
                                    base.target, request.min_slingshots, base.horizon_frames),
                    request.max_enemy_distance,
                ))
            constrained_evaluate_many(tuple(probe_candidates))
            candidates: list[tuple[EvaluationInput, EvaluationResult]] = [(base, base_result)]
            for candidate in probe_candidates:
                result = evaluations.get(candidate)
                if result is not None and _eligible(candidate, result, request.min_slingshots):
                    candidates.append((candidate, result))
            left_cand = probe_candidates[0] if len(probe_candidates) >= 1 else None
            right_cand = probe_candidates[1] if len(probe_candidates) >= 2 else None
            left_ok = left_cand is not None and (res := evaluations.get(left_cand)) is not None and _eligible(left_cand, res, request.min_slingshots)
            right_ok = right_cand is not None and (res := evaluations.get(right_cand)) is not None and _eligible(right_cand, res, request.min_slingshots)

            def slingshot_rank(item: tuple[EvaluationInput, EvaluationResult]) -> float:
                cand, res = item
                score = _cost(res, cand.speed)
                # Prefer moving away from a one-sided cliff edge when miss stays comparable.
                if cand == base and (left_ok != right_ok):
                    score += 0.35
                elif left_cand is not None and cand == left_cand and left_ok and not right_ok and res.miss <= base_result.miss + 0.4:
                    score -= 0.15
                elif right_cand is not None and cand == right_cand and right_ok and not left_ok and res.miss <= base_result.miss + 0.4:
                    score -= 0.15
                return score

            candidate, result = min(candidates, key=slingshot_rank)
            if chosen_result is None or _cost(result, candidate.speed) < _cost(chosen_result, chosen.speed):
                chosen, chosen_result = candidate, result
        return RefinementResult(chosen, chosen_result, actual_calls)

    budget = MAX_REFINEMENT_CALLS
    evaluations: dict[EvaluationInput, EvaluationResult | None] = {}
    actual_calls = 0

    def evaluate_many(candidates_to_eval: tuple[EvaluationInput, ...]) -> None:
        nonlocal actual_calls, budget
        pending: list[EvaluationInput] = []
        for candidate in candidates_to_eval:
            if candidate in evaluations:
                continue
            if _is_blocked(candidate, request.crashed_angles):
                evaluations[candidate] = None
                continue
            if candidate not in pending:
                if budget <= 0:
                    continue
                budget -= 1
                pending.append(candidate)
        if not pending:
            return
        if batch_evaluator is not None and len(pending) > 1:
            results = batch_evaluator(tuple(pending))
            actual_calls += len(pending)
            for candidate, result in zip(pending, results, strict=True):
                evaluations[candidate] = result
        else:
            for candidate in pending:
                actual_calls += 1
                evaluations[candidate] = evaluator(candidate)

    def evaluate(candidate: EvaluationInput) -> EvaluationResult | None:
        evaluate_many((candidate,))
        return evaluations.get(candidate)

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
            base_neighbors = _neighbors(base, request.energy, request.max_enemy_distance)
            evaluate_many(base_neighbors)
            safe_original = all(
                (nr := evaluations.get(neighbor)) is not None and _eligible(neighbor, nr, request.min_slingshots)
                for neighbor in base_neighbors
            )
            if not safe_original:
                continue
            if chosen is None:
                chosen, chosen_result = base, base_result

        sweep_list: list[EvaluationInput] = []
        for offset in (0.0, *SPEED_OFFSETS):
            speed = _wire_speed(base_speed + offset, request.energy)
            if speed is None:
                continue
            for angle_offset in ANGLE_OFFSETS:
                sweep_list.append(_route_horizon(
                    EvaluationInput(_wire_angle(base.angle + angle_offset), speed,
                                    base.target, request.min_slingshots, base.horizon_frames),
                    request.max_enemy_distance,
                ))
        evaluate_many(tuple(sweep_list))
        candidates: dict[EvaluationInput, EvaluationResult] = {}
        for candidate in sweep_list:
            result = evaluations.get(candidate)
            if result is not None and _eligible(candidate, result, request.min_slingshots):
                candidates[candidate] = result

        ranked_candidates = sorted(
            candidates.items(), key=lambda item: _cost(item[1], item[0].speed)
        )
        for candidate, result in ranked_candidates[:3]:
            candidate_cost = _cost(result, candidate.speed)
            if not (candidate_cost + 1e-12 < base_cost):
                continue
            cand_neighbors = _neighbors(candidate, request.energy, request.max_enemy_distance)
            evaluate_many(cand_neighbors)
            robust = all(
                (nr := evaluations.get(neighbor)) is not None and _eligible(neighbor, nr, request.min_slingshots)
                for neighbor in cand_neighbors
            )
            if robust:
                if chosen_result is None or chosen is None or candidate_cost < _cost(chosen_result, chosen.speed):
                    chosen, chosen_result = candidate, result

    return RefinementResult(chosen, chosen_result, actual_calls)
