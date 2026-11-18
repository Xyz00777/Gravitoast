from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import strategy
from gravity import GravityField, Point
from visible_refinement import EvaluationInput, EvaluationResult


class StrategyVerificationFixTests(unittest.TestCase):
    def test_live_verification_checks_planet_collision_past_frame_1500(self) -> None:
        given_planet = strategy.Planet(1600.0, 100.0, 20.0, 0.0)
        enemy = Point(1800.0, 100.0)
        observed_horizons: list[float] = []
        original_score = strategy._known_trajectory_score

        def capture_horizon(
            trajectory: strategy.ShotTrajectory,
            angle: float,
            planets: tuple[strategy.Planet, ...],
        ) -> tuple[float, float, int]:
            observed_horizons.append(trajectory.max_frames or 0.0)
            return original_score(trajectory, angle, (given_planet,))

        with patch.object(strategy, "_FASTSIM", None), patch.object(
            strategy, "_known_trajectory_score", side_effect=capture_horizon
        ):
            strategy.simulate_live_shot(0.0, 100.0, 0.0, 1.0, (given_planet,), (enemy,))

        self.assertEqual(observed_horizons, [1999.0])
        self.assertTrue(math.isinf(original_score(
            strategy.ShotTrajectory(strategy.AimContext(Point(0.0, 100.0), (enemy,), 0), 1.0, 0.04, 1999.0),
            0.0,
            (given_planet,),
        )[0]))

    def test_sixth_near_hit_candidate_reaches_hidden_wire_evaluator(self) -> None:
        finalists = tuple(EvaluationInput(float(index), 10.0, 1, 0, 100.0) for index in range(6))
        seen: list[EvaluationInput] = []

        def evaluate(candidate: EvaluationInput) -> EvaluationResult:
            seen.append(candidate)
            miss = 2.0 if candidate.angle == 5.0 else math.inf
            return EvaluationResult(0.0, miss, 0.5, 10.0, (100.0, 100.0), 0)

        strategy._verify_hidden_wire_window(finalists, evaluate)

        self.assertIn(5.0, [candidate.angle for candidate in seen])

    def test_single_target_eval_keeps_geometry_hit_on_actual_winning_target(self) -> None:
        result = strategy._single_target_eval(
            0.0,
            0.0,
            100.0,
            100.0,
            10.0,
            45.0,
            0.04,
            100,
            GravityField(),
            (),
            all_enemies=((100.0, 100.0), (70.0, 70.0)),
        )

        self.assertTrue(math.isfinite(result[1]))
        self.assertEqual(result[4], 1)
