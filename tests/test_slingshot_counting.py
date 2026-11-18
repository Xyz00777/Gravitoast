from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from gravity import GravityField, Point
import strategy
from strategy import AimContext, Planet, ShotTrajectory
from server_reference import Launch, Planet as ReferencePlanet, Scene, Vec, simulate


class SlingshotCountingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.planet = Planet(0.0, 0.0, 10.0, 1_000_000.0)

    def test_sparse_quarter_turn_uses_full_angular_increment(self) -> None:
        path = (
            Point(56.5685, -56.5685),
            Point(35.3553, -35.3553),
            Point(35.3553, 35.3553),
            Point(56.5685, 56.5685),
        )

        with patch.object(strategy, "SLINGSHOT_MIN_SWEEP", 99.0), patch.object(
            strategy, "SLINGSHOT_DEEP_SWEEP", 1.5
        ), patch.object(strategy, "SLINGSHOT_DEEP_BEND", 0.0):
            count = strategy.count_path_slingshots(path, (self.planet,))

        self.assertEqual(count, 1)

    def test_segment_chord_inside_envelope_is_counted(self) -> None:
        path = (
            Point(-90.0, 20.0),
            Point(-70.0, 20.0),
            Point(-75.0, 20.0),
            Point(75.0, 20.0),
            Point(90.0, 20.0),
        )

        with patch.object(strategy, "SLINGSHOT_MIN_BEND", 0.0):
            count = strategy.count_path_slingshots(path, (self.planet,))

        self.assertEqual(count, 1)

    def test_reversing_arc_accumulates_absolute_sweep(self) -> None:
        path = (
            Point(40.0, -69.282),
            Point(25.0, -43.301),
            Point(50.0, 0.0),
            Point(25.0, 43.301),
            Point(50.0, 0.0),
            Point(25.0, -43.301),
        )

        with patch.object(strategy, "SLINGSHOT_MIN_BEND", 0.0):
            count = strategy.count_path_slingshots(path, (self.planet,))

        self.assertEqual(count, 1)

    def test_c_engine_and_python_fallback_agree_at_same_timestep(self) -> None:
        self.assertIsNotNone(strategy._FASTSIM)
        context = AimContext(Point(400.0, 500.0), (Point(900.0, 700.0),), 0, 1)
        trajectory = ShotTrajectory(context, 10.0, 0.04, 100.0)
        gravity = GravityField()
        gravity.planet_version = 987_654
        gravity._planet_tuple = ((500.0, 500.0, 400.0, 1_000.0),)
        gravity._planet_tuple_version = gravity.planet_version

        accelerated = strategy._trajectory_score(trajectory, 20.0, gravity, exact=True)
        with patch.object(strategy, "_FASTSIM", None):
            fallback = strategy._trajectory_score(trajectory, 20.0, gravity, exact=True)

        self.assertLessEqual(abs(accelerated[0] - fallback[0]), 0.2)
        self.assertLessEqual(abs(accelerated[2] - fallback[2]), 1)
        self.assertEqual(accelerated[3], fallback[3])

    def test_server_reference_trace_is_verified_as_slingshot(self) -> None:
        reference_planet = ReferencePlanet(Vec(500.0, 500.0), 20.0, 1_000.0)
        scene = Scene((reference_planet,), (Vec(100.0, 500.0),), Vec(2000.0, 2000.0), 5000.0)
        trace = simulate(Launch(Vec(400.0, 500.0), 20.0, 10.0), scene)
        path = tuple(Point(point.x, point.y) for point in trace.points)

        count = strategy.count_path_slingshots(path, (Planet(500.0, 500.0, 20.0, 1_000.0),))

        self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
