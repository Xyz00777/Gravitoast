from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import hidden_wire
from gravity import GravityField, Point
from strategy import (
    AimContext,
    Planet,
    ShotPlan,
    _single_target_eval,
    choose_hidden_shot,
)


class ExactModelValidationTests(unittest.TestCase):
    def test_hidden_trajectory_collides_with_analytic_planet_without_obstacle(self) -> None:
        # Given a planet directly on the firing line, When no obstacle is supplied, Then the trajectory still terminates on that planet.
        field = GravityField()
        field.seed_known_planets((Planet(50.0, 0.0, 10.0, 1_000.0),))

        result = _single_target_eval(0.0, 0.0, 100.0, 0.0, 10.0, 0.0, 0.04, 500, field, (), 0, ((100.0, 0.0),))

        self.assertTrue(math.isinf(result[1]))

    def test_seeded_authoritative_model_enters_exact_validation_path(self) -> None:
        # Given authoritative planet records, When choosing a hidden-planner shot, Then the plan retains its exact physics model.
        planets = tuple(Planet(100.0 + (index % 6) * 300.0, 100.0 + (index // 6) * 250.0, 20.0, 800.0) for index in range(24))
        field = GravityField()
        field.seed_known_planets(planets)

        plan = choose_hidden_shot(AimContext(Point(20.0, 20.0), (Point(1_800.0, 1_000.0),), 0), field, 20.0)

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.exact_planets, planets)

    def test_exact_known_model_validates_without_approximate_hidden_evaluator(self) -> None:
        # Given an exact known planet model, When validating a direct hit, Then hidden-grid evaluation is not used.
        target = Point(100.0, 0.0)
        planets = (Planet(0.0, 200.0, 20.0, 1e-6),)
        plan = ShotPlan(
            0.0,
            10.0,
            True,
            target,
            0,
            10.0,
            exact_planets=planets,
            exact_collision_radii=(20.0,),
        )
        context = hidden_wire.WireValidationContext(
            Point(0.0, 0.0), ((100.0, 0.0),), GravityField(), (), 0,
        )

        with patch.object(hidden_wire, "_single_target_eval", side_effect=AssertionError("approximate evaluator called")):
            choice = hidden_wire.validate_hidden_wire_plan(plan, plan, context)

        self.assertTrue(choice.verified_hit)


if __name__ == "__main__":
    unittest.main()
