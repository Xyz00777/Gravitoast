import unittest
from unittest.mock import patch

import strategy
from gravity import GravityField, Point
from hidden_wire import WireChoiceReason, WireValidationContext, validate_hidden_wire_plan
from server_reference import Launch, Scene, Vec, simulate
from strategy import ShotPlan


class HiddenSampledHitTests(unittest.TestCase):
    def test_wire_validation_keeps_hit_over_a_between_substep_near_miss(self) -> None:
        # At speed 25 the missile advances one unit per server substep. The
        # horizontal correction passes 3.99 units away, halfway between samples.
        origin = Point(100.0, 100.0)
        target = Point(400.5, 103.99)
        original = ShotPlan(359.24, 25.0, True, target)
        corrected = ShotPlan(0.0, 25.0, True, target)
        source = Vec(origin.x, origin.y)
        scene = Scene((), (source, Vec(target.x, target.y)), Vec(1885.0, 1061.0), 500.0)
        self.assertEqual(simulate(Launch(source, original.angle, original.speed), scene).terminal, "player")
        self.assertEqual(simulate(Launch(source, corrected.angle, corrected.speed), scene).terminal, "bounds")

        backends = (("Python", None), ("C", strategy._FASTSIM)) if strategy._FASTSIM else (("Python", None),)
        for name, backend in backends:
            with self.subTest(backend=name), patch.object(strategy, "_FASTSIM", backend):
                context = WireValidationContext(origin, ((target.x, target.y),), GravityField(), (), 0)
                choice = validate_hidden_wire_plan(original, corrected, context)

                self.assertFalse(choice.evaluations[0].hit, "A segment crossing is not a sampled hit")
                self.assertEqual(choice.reason, WireChoiceReason.ORIGINAL_HIT_PRESERVED)
                self.assertEqual(choice.plan, original)
