from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import strategy
from gravity import GravityField, Point
from strategy import AimContext, ShotPlan
from visible_refinement import (
    EvaluationInput,
    EvaluationResult,
    RefinementRequest,
    refine_wire_speed,
    affordable_speed_tiers,
    constrained_horizon_frames,
    preserve_seed_angles,
    MAX_REFINEMENT_CALLS,
)


class RefinementEvaluator:
    def __init__(self, evaluate) -> None:
        self.evaluate = evaluate
        self.calls: list[EvaluationInput] = []

    def __call__(self, candidate: EvaluationInput) -> EvaluationResult:
        self.calls.append(candidate)
        return self.evaluate(candidate)


class VisibleRefinementTests(unittest.TestCase):
    def test_constrained_retry_angles_skip_crashed_speed_window(self) -> None:
        retry_angles = (3.0, 1.0)
        crashed = ((15.0, 1.0),)

        valid_angles = strategy._filter_blocked_angles(retry_angles, 15.0, crashed)

        self.assertEqual(valid_angles, (3.0,))

    def test_constrained_entrypoint_never_evaluates_blocked_dense_or_wire_angle(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(2100.0, 100.0),), 0, 2)
        calls: list[tuple[float, float, float]] = []

        class BatchFastSim:
            def eval_informed_batch(self, *args) -> None:
                count = int(args[12].value)
                angles = args[13]
                speed = args[14].value
                timestep = args[15].value
                results = args[-1]
                for index in range(count):
                    angle = angles[index] % 360.0
                    calls.append((speed, timestep, angle))
                    result = results[index]
                    result.target_index = 0
                    result.slingshots = 2
                    result.max_slingshots = 2
                    result.flight_frames = 10.0
                    result.signed_miss = 1.0
                    result.miss = 1.0
                    result.confidence = 1.0

        with patch.object(strategy, "_FASTSIM", BatchFastSim()), patch.object(
            strategy, "_candidate_angles", return_value=(3.0,)
        ):
            strategy.choose_informed_shot(
                context, (), 20.0, crashed_angles=((15.0, 1.0),)
            )

        blocked_calls = [
            call for call in calls
            if abs(call[0] - 15.0) < 0.1
            and abs((call[2] - 1.0 + 180.0) % 360.0 - 180.0) <= 1.4
        ]
        self.assertEqual(blocked_calls, [])

    def test_wire_refinement_never_evaluates_speed_specific_crashed_angle(self) -> None:
        target = (100.0, 0.0)
        evaluator = RefinementEvaluator(
            lambda candidate: EvaluationResult(0.0, 0.0, 1.0, 100.0, target, 2)
        )
        request = RefinementRequest(
            (EvaluationInput(1.0, 15.0, target, 2),), 20.0, 2, ((15.0, 1.0),)
        )

        result = refine_wire_speed(request, evaluator)

        self.assertIsNone(result.plan)
        self.assertEqual(evaluator.calls, [])

    def test_wire_refinement_finds_lower_cost_robust_wire_speed(self) -> None:
        target = (100.0, 0.0)
        original = EvaluationInput(0.0, 10.0, target, 0)

        def evaluate(candidate: EvaluationInput) -> EvaluationResult:
            angle_error = min(candidate.angle % 360.0, (360.0 - candidate.angle % 360.0))
            miss = abs(candidate.speed - 10.25) * 1.0 + angle_error * 100
            return EvaluationResult(miss, miss, 0.9, 100.0, target, 0)

        evaluator = RefinementEvaluator(evaluate)
        result = refine_wire_speed(RefinementRequest((original,), 12.0, 0), evaluator)

        self.assertEqual(result.plan.speed, 10.25)
        self.assertLessEqual(result.evaluation_count, 55)
        self.assertLessEqual(len(evaluator.calls), 55)

    def test_refinement_rejects_wrong_target_and_nonfinite_results(self) -> None:
        target = (100.0, 0.0)
        original = EvaluationInput(0.0, 10.0, target, 2)
        evaluator = RefinementEvaluator(
            lambda candidate: EvaluationResult(0.0, 0.0, 1.0, 80.0, (101.0, 0.0), 2)
            if candidate.speed != 10.0
            else EvaluationResult(float("nan"), float("nan"), 0.0, 80.0, target, 2)
        )

        result = refine_wire_speed(RefinementRequest((original,), 12.0, 2), evaluator)

        self.assertIsNone(result.plan)
        self.assertLessEqual(result.evaluation_count, 55)

    def test_ordinary_nonfinite_refinement_preserves_original_fallback(self) -> None:
        target = (100.0, 0.0)
        original = EvaluationInput(12.34567, 10.0, target, 0)
        evaluator = RefinementEvaluator(
            lambda candidate: EvaluationResult(float("nan"), float("nan"), 0.0, 100.0, target, 0)
        )

        result = refine_wire_speed(RefinementRequest((original,), 10.0, 0), evaluator)

        self.assertEqual(result.plan, EvaluationInput(12.3457, 10.0, target, 0))

    def test_speed_horizon_and_seed_utilities_preserve_boundaries(self) -> None:
        self.assertEqual(affordable_speed_tiers(10.0, min_slingshots=2), (10.0, 5.0, 6.0, 7.0, 8.0))
        self.assertEqual(affordable_speed_tiers(50.0, min_slingshots=4)[:3], (15.0, 10.0, 20.0))
        self.assertEqual(affordable_speed_tiers(float("nan"), min_slingshots=2), ())
        self.assertEqual(constrained_horizon_frames(400.0, 10.0, min_slingshots=4), 1060)
        self.assertEqual(constrained_horizon_frames(10000.0, 0.01, min_slingshots=2), 1998)
        self.assertEqual(preserve_seed_angles((0.0, 360.0, 0.00001, 90.0)), (0.0, 0.00001, 90.0))

    def test_candidate_seeds_in_a_shared_coarse_bin_are_both_retained(self) -> None:
        origin = Point(100.0, 100.0)
        angle = math.radians(0.7)
        context = AimContext(
            origin,
            (Point(200.0, 100.0), Point(100.0 + 100.0 * math.cos(angle), 100.0 - 100.0 * math.sin(angle))),
            0,
        )

        candidates = strategy._candidate_angles(context)

        self.assertIn(0.0, candidates)
        self.assertIn(0.7, candidates)

    def test_constrained_informed_entrypoint_uses_affordable_speed_at_energy_ten(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(1100.0, 100.0),), 0, 4)
        evaluated_speeds: list[float] = []
        evaluated_horizons: list[int] = []

        def evaluate(trajectory, _angle, _planets):
            evaluated_speeds.append(trajectory.speed)
            horizon = trajectory.max_frames or strategy._planning_frames(trajectory)
            evaluated_horizons.append(round(horizon))
            return (1.0, 100.0, 0) if trajectory.speed <= 5.1 else (float("inf"), 100.0, 0)

        with patch.object(strategy, "_FASTSIM", None), patch.object(strategy, "_candidate_angles", return_value=(0.0,)), patch.object(
            strategy, "_known_trajectory_score", side_effect=evaluate
        ):
            plan = strategy.choose_informed_shot(context, (), 10.0)

        self.assertIsNotNone(plan)
        self.assertLessEqual(plan.speed, 10.0)
        self.assertIn(5.0, evaluated_speeds)
        self.assertGreaterEqual(max(evaluated_horizons), 1060)

    def test_informed_entrypoint_returns_canonical_wire_values(self) -> None:
        target = Point(220.0, 120.0)
        context = AimContext(Point(120.0, 120.0), (target,), 0)
        coarse_angle = 20.123456

        def evaluate(trajectory, angle, _planets):
            distance = abs(trajectory.speed - 5.75) * 10.0
            angle_error = abs((angle - coarse_angle + 180.0) % 360.0 - 180.0)
            return distance + angle_error * 100.0, 100.0, 0

        with patch.object(strategy, "_FASTSIM", None), patch.object(
            strategy, "_candidate_angles", return_value=(coarse_angle,)
        ), patch.object(strategy, "_known_trajectory_score", side_effect=evaluate):
            plan = strategy.choose_informed_shot(context, (), 10.0)

        self.assertIsNotNone(plan)
        self.assertEqual(plan.speed, 5.75)
        self.assertEqual(plan.angle, 20.1235)

    def test_speed_refinement_rejects_unaffordable_zero_energy(self) -> None:
        evaluator = RefinementEvaluator(
            lambda candidate: EvaluationResult(1.0, 1.0, 0.9, 100.0, candidate.target, 0)
        )
        result = refine_wire_speed(
            RefinementRequest((EvaluationInput(0.0, 10.0, (20.0, 30.0), 0),), 0.0, 0), evaluator
        )

        self.assertIsNone(result.plan)
        self.assertEqual(result.evaluation_count, 0)

    def test_quantized_speed_never_rounds_above_energy(self) -> None:
        target = (20.0, 30.0)
        evaluator = RefinementEvaluator(
            lambda candidate: EvaluationResult(
                abs(candidate.speed - 10.0) * 100.0,
                abs(candidate.speed - 10.0) * 100.0,
                0.9,
                100.0,
                target,
                0,
            )
        )

        result = refine_wire_speed(RefinementRequest((EvaluationInput(20.0, 10.006, target, 0),), 10.006, 0), evaluator)

        self.assertEqual(result.plan.speed, 10.0)
        self.assertTrue(all(candidate.speed <= 10.006 for candidate in evaluator.calls))

    def test_constrained_original_validates_all_neighbors_and_call_cap(self) -> None:
        target = (80.0, 20.0)
        original = EvaluationInput(359.99999, 12.0, target, 2)
        evaluator = RefinementEvaluator(
            lambda candidate: EvaluationResult(1.0, 1.0, 0.8, 120.0, target, 2)
        )

        result = refine_wire_speed(RefinementRequest((original, original), 12.0, 2), evaluator)

        self.assertLessEqual(result.evaluation_count, MAX_REFINEMENT_CALLS)
        self.assertEqual(result.plan.angle, 0.0)
        self.assertTrue(all(candidate.min_slingshots == 2 for candidate in evaluator.calls))

    def test_constrained_original_is_preserved_when_robust_search_does_not_improve(self) -> None:
        target = (80.0, 20.0)
        original = EvaluationInput(30.0, 10.0, target, 2)
        evaluator = RefinementEvaluator(
            lambda candidate: EvaluationResult(
                abs(candidate.speed - 10.0),
                abs(candidate.speed - 10.0),
                0.9,
                100.0,
                target,
                2,
            )
        )

        result = refine_wire_speed(RefinementRequest((original,), 10.0, 2), evaluator)

        self.assertEqual(result.plan, EvaluationInput(30.0, 10.0, target, 2))

    def test_two_finalists_share_the_hard_call_budget_and_exact_cache(self) -> None:
        target_a, target_b = (80.0, 20.0), (90.0, 30.0)
        finalists = (
            EvaluationInput(15.0, 10.0, target_a, 0),
            EvaluationInput(25.0, 10.0, target_b, 0),
        )
        evaluator = RefinementEvaluator(
            lambda candidate: EvaluationResult(1.0, 1.0, 0.9, 100.0, candidate.target, 0)
        )

        result = refine_wire_speed(RefinementRequest(finalists, 12.0, 0), evaluator)

        self.assertLessEqual(result.evaluation_count, MAX_REFINEMENT_CALLS)
        self.assertEqual(result.evaluation_count, len(set(evaluator.calls)))


class VisibleSlingshotRegressionTests(unittest.TestCase):
    def test_constrained_hidden_shot_keeps_affordable_low_speed_route(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(400.0, 100.0),), 0, 2)
        gravity = GravityField()
        expected = ShotPlan(0.0, 10.0, False, context.enemies[0], 2, 300.0)

        with patch.object(strategy, "_exploration_shot", return_value=expected) as explore:
            plan = strategy.choose_hidden_shot(context, gravity, 10.0)

        self.assertEqual(plan, expected)
        explore.assert_called_once()

    def test_unconstrained_hidden_planner_preserves_valid_low_speed_plan(self) -> None:
        context = AimContext(Point(50.0, 50.0), (Point(300.0, 250.0),), 0)
        gravity = GravityField()
        expected = ShotPlan(45.0, 10.0, False, context.enemies[0])

        with patch.object(strategy, "_exploration_shot", return_value=expected):
            plan = strategy.choose_hidden_shot(context, gravity, 10.0)

        self.assertEqual(plan, expected)


class VisibleSlingshotCharacterizationTests(unittest.TestCase):
    def test_planning_frames_keep_constrained_requirement_horizon(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(500.0, 100.0),), 0, 4)
        trajectory = strategy.ShotTrajectory(context, 10.0)

        self.assertEqual(strategy._planning_frames(trajectory), 1060)


if __name__ == "__main__":
    unittest.main()
