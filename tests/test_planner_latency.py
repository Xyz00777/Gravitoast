from __future__ import annotations

import unittest
from unittest.mock import patch

import strategy
from gravity import GravityField, Point
from strategy import AimContext, ShotPlan


class PlannerLatencyTests(unittest.TestCase):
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
