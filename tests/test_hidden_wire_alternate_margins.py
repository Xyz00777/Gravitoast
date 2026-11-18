import unittest
from unittest.mock import patch

import hidden_wire
from gravity import GravityField, Point
from strategy import ShotPlan


class HiddenWireAlternateMarginTests(unittest.TestCase):
    def test_grazing_alternate_cannot_win_on_raw_obstacle_radius(self) -> None:
        # Given a grazing alternate, When primary-equivalent obstacle margins apply,
        # Then the alternate cannot win solely because raw radii are smaller.
        target = Point(100.0, 0.0)
        original = ShotPlan(0.0, 20.0, False, target, 0, 5.0)
        alternate = ShotPlan(0.0, 20.0, False, Point(200.0, 0.0), 0, 5.0)
        context = hidden_wire.WireValidationContext(
            Point(0.0, 0.0), ((100.0, 0.0),), GravityField(), ((50.0, 0.0, 10.0),), 0,
        )

        def evaluate(
            _ox: float, _oy: float, _tx: float, _ty: float, _speed: float, _angle: float,
            _dt: float, _steps: int, _gravity: GravityField,
            obstacles: tuple[tuple[float, float, float, float], ...], _minimum: int,
            _enemies: tuple[tuple[float, float], ...],
        ) -> tuple[float, float, float, float, int]:
            return (0.0, 0.0, 1.0, 5.0, 0) if obstacles[0][2] <= 10.0 else (20.0, 20.0, 1.0, 5.0, 0)

        with patch.object(hidden_wire, "_single_target_eval", side_effect=evaluate):
            choice = hidden_wire.validate_hidden_wire_plan(original, original, context, (alternate,))

        self.assertEqual(choice.reason, hidden_wire.WireChoiceReason.ALTERNATES_NO_WIRE_HIT)
        self.assertEqual(choice.plan, original)
