from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import strategy
from gravity import GravityField, PlanetRegion, Point
from strategy import AimContext, ShotPlan


class PlannerLatencyTests(unittest.TestCase):
    def test_mass_robust_plan_prefers_lower_worst_case_miss(self) -> None:
        nominal = ShotPlan(10.0, 20.0, False, Point(100.0, 100.0))
        alternate = ShotPlan(20.0, 20.0, False, Point(100.0, 100.0))

        selected = strategy._select_mass_robust_plan(
            nominal,
            (alternate,),
            ((1.0, 8.0, 7.0), (2.0, 3.0, 2.5)),
        )

        self.assertEqual(selected, alternate)

    def test_mass_robust_plan_preserves_nominal_hit(self) -> None:
        nominal = ShotPlan(10.0, 20.0, False, Point(100.0, 100.0))
        alternate = ShotPlan(20.0, 20.0, False, Point(100.0, 100.0))

        selected = strategy._select_mass_robust_plan(
            nominal,
            (alternate,),
            ((2.0, 5.0, 4.0), (5.0, 1.0, 1.0)),
        )

        self.assertEqual(selected, nominal)

    def test_mass_robust_experiment_is_opt_in_and_high_support_only(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(400.0, 100.0),), 0)
        nominal = ShotPlan(0.0, 20.0, False, context.enemies[0])
        alternate = ShotPlan(1.0, 20.0, False, context.enemies[0])
        regions = tuple(
            PlanetRegion(200.0 + index * 50.0, 300.0, 3, 3, False, 2000.0, 25.0, hits=2)
            for index in range(22)
        )
        field = GravityField(_cached_planets=regions)
        evaluator_misses = iter((1.0, 8.0, 8.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0))

        with (
            patch.dict(os.environ, {"NW_HIDDEN_MASS_ROBUST": "1"}),
            patch.object(strategy, "choose_informed_shot", side_effect=(nominal, alternate, alternate)) as choose,
            patch.object(
                strategy,
                "_known_trajectory_score",
                side_effect=lambda *_args: (next(evaluator_misses), 10, 0),
            ),
        ):
            selected = strategy.choose_hidden_shot(context, field, 20.0)

        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertEqual(selected.angle, alternate.angle)
        self.assertEqual(choose.call_count, 3)

    def test_mass_robust_experiment_is_off_by_default(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(400.0, 100.0),), 0)
        nominal = ShotPlan(0.0, 20.0, False, context.enemies[0])
        regions = tuple(
            PlanetRegion(200.0 + index * 50.0, 300.0, 3, 3, False, 2000.0, 25.0, hits=2)
            for index in range(22)
        )

        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(strategy, "choose_informed_shot", return_value=nominal) as choose,
            patch.object(strategy, "_known_trajectory_score") as evaluate,
        ):
            selected = strategy.choose_hidden_shot(context, GravityField(_cached_planets=regions), 20.0)

        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertEqual(selected.angle, nominal.angle)
        self.assertEqual(choose.call_count, 1)
        evaluate.assert_not_called()

    def test_mass_robust_experiment_does_not_run_below_support_threshold(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(400.0, 100.0),), 0)
        expected = ShotPlan(0.0, 10.0, False, context.enemies[0])
        regions = tuple(
            PlanetRegion(200.0 + index * 50.0, 300.0, 3, 3, False, 2000.0, 25.0, hits=2)
            for index in range(21)
        )

        with (
            patch.dict(os.environ, {"NW_HIDDEN_MASS_ROBUST": "1"}),
            patch.object(strategy, "choose_informed_shot") as choose,
            patch.object(strategy, "_exploration_shot", return_value=expected),
        ):
            selected = strategy.choose_hidden_shot(context, GravityField(_cached_planets=regions), 10.0)

        self.assertEqual(selected, expected)
        choose.assert_not_called()

    def test_refinement_horizon_caps_preserve_constrained_routes(self) -> None:
        self.assertEqual(strategy._refine_horizon_frames(0, 2000), 320)
        self.assertEqual(strategy._refine_horizon_frames(2, 2000), 1200)

    def test_constrained_finalists_drop_near_duplicate_routes_and_cap_at_four(self) -> None:
        def candidate(angle: float, speed: float, target: int = 0):
            return (False, 1.0, speed, angle, target, 0.9, 100.0, 2)

        ranked = [
            candidate(10.0, 10.0),
            candidate(11.0, 10.2),
            candidate(20.0, 10.0),
            candidate(30.0, 10.0),
            candidate(40.0, 10.0),
            candidate(50.0, 10.0),
        ]

        finalists = strategy._select_hidden_finalists(
            ranked,
            min_slingshots=2,
            enemies=(Point(0.0, 0.0),),
        )

        self.assertEqual(len(finalists), 4)
        self.assertEqual(finalists.count(ranked[0]), 1)
        self.assertNotIn(ranked[1], finalists)

    def test_valid_constrained_slingshot_plan_is_preserved(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(400.0, 100.0),), 0, 2)
        expected = ShotPlan(0.0, 10.0, False, context.enemies[0], 2, 300.0)

        with patch.object(strategy, "_exploration_shot", return_value=expected):
            plan = strategy.choose_hidden_shot(context, GravityField(), 10.0)

        self.assertEqual(plan, expected)


if __name__ == "__main__":
    unittest.main()
