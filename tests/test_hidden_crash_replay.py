import unittest

from aim_feedback import AimFeedback
from gravity import Point
from server_reference import Launch, Planet, Scene, Vec, simulate
from strategy import AimContext, ShotPlan


class HiddenCrashReplayTests(unittest.TestCase):
    def test_measurable_planet_shortfall_is_remembered_as_a_crash(self) -> None:
        origin, target = Point(200.0, 500.0), Point(1200.0, 500.0)
        source = Vec(origin.x, origin.y)
        scene = Scene(
            (Planet(Vec(1130.0, 500.0), 30.0, 2700.0),),
            (source, Vec(target.x, target.y)), Vec(1885.0, 1061.0), 500.0,
        )
        plan = ShotPlan(0.0, 20.0, True, target)
        trace = simulate(Launch(source, plan.angle, plan.speed), scene)
        self.assertEqual(trace.terminal, "planet")
        feedback = AimFeedback()

        feedback.observe((AimContext(origin, (target,), 0), plan), tuple(Point(p.x, p.y) for p in trace.points))

        self.assertEqual(feedback.crashed_for_origin(origin), ((plan.speed, plan.angle),))
