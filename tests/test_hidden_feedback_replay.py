import unittest

from aim_feedback import AimFeedback
from gravity import GravityField, Point
from hidden_wire import WireValidationContext, validate_hidden_wire_plan
from server_reference import Launch, Planet, Scene, Vec, simulate
from strategy import AimContext, ShotPlan


class HiddenFeedbackReplayTests(unittest.TestCase):
    def test_real_near_miss_takes_priority_over_a_predicted_hit(self) -> None:
        source, destination = Vec(200.0, 500.0), Vec(800.0, 500.0)
        scene = Scene(
            (Planet(Vec(500.0, 660.0), 30.0, 2700.0),),
            (source, destination), Vec(1885.0, 1061.0), 500.0,
        )
        origin, target = Point(source.x, source.y), Point(destination.x, destination.y)
        aim = AimContext(origin, (target,), 0)
        original = ShotPlan(0.0, 20.0, False, target)
        trace = simulate(Launch(source, original.angle, original.speed), scene)
        self.assertEqual(trace.terminal, "bounds")
        feedback = AimFeedback()
        observed = feedback.observe((aim, original), tuple(Point(p.x, p.y) for p in trace.points))
        assert observed is not None
        gravity = GravityField()
        corrected = feedback.correct(aim, original, gravity=gravity)

        context = WireValidationContext(origin, ((target.x, target.y),), gravity, (), 0, (observed,))
        chosen = validate_hidden_wire_plan(original, corrected, context).plan

        self.assertEqual(simulate(Launch(source, chosen.angle, chosen.speed), scene).terminal, "player")
