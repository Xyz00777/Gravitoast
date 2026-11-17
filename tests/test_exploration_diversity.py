from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from gravity import GravityField, Point
from strategy import AimContext, ShotPlan, _exploration_shot, _is_recent_route


class ExplorationDiversityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.origin = Point(100.0, 100.0)
        self.target = Point(200.0, 100.0)

    def plan(
        self,
        shot_number: int,
        crashed_angles: tuple[tuple[float, float], ...] = (),
        recent_trajectories: tuple[tuple[float, float, float, float], ...] = (),
    ) -> ShotPlan:
        context = AimContext(self.origin, (self.target,), shot_number)
        return _exploration_shot(
            context,
            (30.0,),
            crashed_angles=crashed_angles,
            recent_trajectories=recent_trajectories,
        )

    def test_successive_shots_cover_distinct_first_offsets(self) -> None:
        plans = tuple(self.plan(number) for number in range(15))

        self.assertEqual(len({plan.angle for plan in plans}), 15)

    def test_crashed_speed_and_angle_is_skipped(self) -> None:
        first = self.plan(0)

        plan = self.plan(0, crashed_angles=((first.speed, first.angle),))

        self.assertNotAlmostEqual(plan.angle, first.angle)

    def test_recent_trajectory_is_skipped(self) -> None:
        first = self.plan(0)

        plan = self.plan(0, recent_trajectories=((100.0, 100.0, first.angle, first.speed),))

        self.assertNotAlmostEqual(plan.angle, first.angle)

    def test_blocked_candidates_still_produce_fallback_plan(self) -> None:
        gravity = GravityField()
        gravity.paths_seen = 1

        with patch("strategy._trajectory_score", return_value=(float("inf"), 0.0, 0, 0)):
            plan = _exploration_shot(
                AimContext(self.origin, (self.target,), 0),
                (30.0,),
                gravity=gravity,
            )

        self.assertEqual(plan.speed, 30.0)

    def test_recent_route_matches_same_origin_speed_and_nearby_angle(self) -> None:
        self.assertTrue(_is_recent_route(100.0, 100.0, 30.0, 20.0, ((100.0, 100.0, 30.0, 20.0),)))

    def test_recent_route_respects_angle_wraparound(self) -> None:
        self.assertTrue(_is_recent_route(100.0, 100.0, 359.5, 20.0, ((100.0, 100.0, 0.5, 20.0),)))

    def test_recent_route_ignores_far_origin_speed_and_angle(self) -> None:
        recent = ((200.0, 100.0, 30.0, 20.0), (100.0, 100.0, 30.0, 40.0), (100.0, 100.0, 90.0, 20.0))
        self.assertFalse(_is_recent_route(100.0, 100.0, 30.0, 20.0, recent))

    def test_bot_records_canonical_wire_angle_and_speed(self) -> None:
        source = Path("newtonwars_bot.py").read_text()

        self.assertIn("feedback.record_shot(pending_context.origin, wire_angle, wire_speed)", source)
        self.assertIn("recent_trajectories=feedback.recent_trajectories()", source)


if __name__ == "__main__":
    unittest.main()
