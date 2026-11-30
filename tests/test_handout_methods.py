from __future__ import annotations

import unittest
from unittest.mock import patch

from aim_feedback import AimFeedback
from gravity import GravityField, Point
from handout_methods import (
    ExternalArc,
    HandoutMode,
    ReverseInput,
    drop_acceleration,
    empirical_plan,
    handout_active,
    handout_mode,
    reverse_trace_candidates,
)
from server_reference import Launch, Planet as ReferencePlanet, Scene, Vec, simulate
from strategy import AimContext, Planet, ShotPlan


class FakeAimFeedback(AimFeedback):
    __slots__ = ("_plan", "_wait")

    def __init__(self, plan: ShotPlan | None, wait: bool) -> None:
        super().__init__()
        self._plan = plan
        self._wait = wait

    def engagement_plan(
        self,
        context: AimContext,
        energy: float,
        reserve: float = 1.0,
        gravity: GravityField | None = None,
        obstacles: tuple[tuple[float, float, float], ...] = (),
    ) -> tuple[ShotPlan | None, bool]:
        return self._plan, self._wait


class HandoutMethodTests(unittest.TestCase):
    def test_handout_mode_defaults_and_reads_configured_mode(self) -> None:
        # Given no configured mode, When queried, Then the existing mode is selected.
        with patch.dict("os.environ", {}, clear=True):
            self.assertIs(handout_mode(), HandoutMode.OFF)
        with patch.dict("os.environ", {"NW_HANDOUT_MODE": "combined"}):
            self.assertIs(handout_mode(), HandoutMode.COMBINED)

    def test_combined_handout_methods_apply_only_to_hidden_planning(self) -> None:
        # Given combined mode, When planning with or without planet records, Then handout methods apply only in hidden mode.
        self.assertFalse(handout_active(HandoutMode.OFF, False))
        self.assertFalse(handout_active(HandoutMode.OFF, True))
        self.assertTrue(handout_active(HandoutMode.HANDOUT, False))
        self.assertTrue(handout_active(HandoutMode.HANDOUT, True))
        self.assertTrue(handout_active(HandoutMode.COMBINED, False))
        self.assertFalse(handout_active(HandoutMode.COMBINED, True))

    def test_drop_acceleration_uses_first_step(self) -> None:
        # Given a path beginning at the launch point, When acceleration is inferred, Then it doubles the first displacement.
        result = drop_acceleration(Point(2, 3), (Point(2, 3), Point(4, 6)))
        self.assertEqual(result, Point(4, 6))

    def test_drop_acceleration_rejects_invalid_path(self) -> None:
        # Given a path with insufficient movement, When acceleration is inferred, Then no estimate is returned.
        self.assertIsNone(drop_acceleration(Point(0, 0), (Point(0, 0), Point(0.001, 0))))

    def test_reverse_trace_returns_reverse_heading(self) -> None:
        # Given an opponent trace passing through the bot origin, When candidates are computed, Then its local velocity is reversed.
        path = tuple(Point(float(index), 0.0) for index in range(10))
        arc = ExternalArc(2, Point(0, 0), 0.0, 1.0, path, 100.0)
        context = AimContext(Point(5, 0), (Point(0, 0), Point(50, 0)), 1)
        candidates = reverse_trace_candidates(ReverseInput(context, (arc,), ((2, Point(0, 0)),), 1, 10.0, ()))
        self.assertEqual(len(candidates), 1)
        self.assertAlmostEqual(candidates[0].angle, 180.0)
        self.assertAlmostEqual(candidates[0].speed, 1.0)

    def test_reverse_trace_reverses_vertical_screen_velocity(self) -> None:
        # Given a downward trace through the bot, When reversed, Then the shot heads upward toward the original shooter.
        path = tuple(Point(0.0, float(index)) for index in range(10))
        arc = ExternalArc(2, Point(0, 0), 270.0, 1.0, path, 100.0)
        context = AimContext(Point(0, 5), (Point(0, 0), Point(50, 0)), 1)

        candidates = reverse_trace_candidates(ReverseInput(context, (arc,), ((2, Point(0, 0)),), 1, 10.0, ()))

        self.assertEqual(len(candidates), 1)
        self.assertAlmostEqual(candidates[0].angle, 90.0)

    def test_reverse_trace_counts_slingshots_on_reversed_prefix(self) -> None:
        # Given a curved trace reaching the bot, When one slingshot is required, Then the reversed segment retains its valid flyby.
        trace = simulate(
            Launch(Vec(400.0, 500.0), 20.0, 10.0),
            Scene((ReferencePlanet(Vec(500.0, 500.0), 20.0, 1_000.0),),
                  (Vec(100.0, 500.0),), Vec(2_000.0, 2_000.0), 5_000.0),
        )
        path = tuple(Point(point.x, point.y) for point in trace.points)
        arc = ExternalArc(2, path[0], 20.0, 10.0, path, 100.0)
        context = AimContext(path[10], (path[0],), 1, 1)
        planets = (Planet(500.0, 500.0, 20.0, 1_000.0),)
        data = ReverseInput(context, (arc,), ((2, path[0]),), 1, 50.0, planets)

        candidates = reverse_trace_candidates(data)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].slingshots, 1)
        self.assertEqual(candidates[0].target, path[0])

    def test_reverse_trace_rejects_capped_paths(self) -> None:
        # Given a server trace at the cap, When candidates are computed, Then it is not used.
        path = tuple(Point(float(index), 0.0) for index in range(1999))
        arc = ExternalArc(2, Point(0, 0), 0.0, 1.0, path, 100.0)
        context = AimContext(Point(5, 0), (Point(0, 0), Point(50, 0)), 1)
        self.assertEqual(reverse_trace_candidates(ReverseInput(context, (arc,), ((2, Point(0, 0)),), 1, 10.0, ())), ())

    def test_empirical_plan_uses_engagement_plan(self) -> None:
        # Given feedback with a ready engagement correction, When requested, Then the returned plan is preserved.
        plan = ShotPlan(12.0, 20.0, True, Point(80, 0))
        feedback = FakeAimFeedback(plan, True)
        gravity = GravityField()
        result = empirical_plan(feedback, AimContext(Point(0, 0), (Point(80, 0),), 1), 30.0, (), gravity)
        self.assertEqual(result, plan)


if __name__ == "__main__":
    unittest.main()
