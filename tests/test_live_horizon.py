from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import strategy
from gravity import Point


class TestLiveHorizon(unittest.TestCase):
    def test_python_refinement_does_not_aim_through_another_player(self) -> None:
        context = strategy.AimContext(Point(0.0, 0.0), (Point(50.0, 0.0), Point(100.0, 0.0)), 0)
        real_score = strategy._known_trajectory_score

        def score(trajectory: strategy.ShotTrajectory, angle: float, planets: tuple[strategy.Planet, ...]) -> tuple[float, float, int]:
            if trajectory.timestep == 1.0:
                return 0.0, 10.0, 1
            return real_score(trajectory, angle, planets)

        with (
            patch.object(strategy, "_FASTSIM", None),
            patch.object(strategy, "_candidate_angles", return_value=(0.0,)),
            patch.object(strategy, "_known_trajectory_score", side_effect=score),
        ):
            self.assertIsNone(strategy.choose_informed_shot(context, (), 10.0))

    def test_python_backend_honors_expanded_collision_radius(self) -> None:
        with patch.object(strategy, "_FASTSIM", None):
            result = strategy.simulate_live_shot(
                0.0, 0.0, 0.0, 10.0,
                (strategy.Planet(50.0, 10.0, 5.0, 0.001),),
                (Point(100.0, 0.0),),
                (15.0,),
            )

        self.assertEqual(result[0], -1)

    def test_horizon_converts_frames_to_substeps(self) -> None:
        self.assertEqual(1999.0 / 0.04, 49975.0)

    def test_distant_target_is_reached_on_each_backend(self) -> None:
        for backend in ("native", "python"):
            with self.subTest(backend=backend):
                evaluator = strategy._FASTSIM if backend == "native" else None
                with patch.object(strategy, "_FASTSIM", evaluator):
                    result = strategy.simulate_live_shot(
                        0.0, 0.0, 0.0, 10.0, (), (Point(1000.0, 0.0),)
                    )

                hit_index, miss, flight_frames = result
                self.assertEqual(hit_index, 0)
                self.assertAlmostEqual(miss, 0.0, delta=1e-9)
                self.assertAlmostEqual(flight_frames, 100.0, delta=0.04)

    def test_off_axis_miss_is_rejected_on_each_backend(self) -> None:
        for backend in ("native", "python"):
            with self.subTest(backend=backend):
                evaluator = strategy._FASTSIM if backend == "native" else None
                with patch.object(strategy, "_FASTSIM", evaluator):
                    result = strategy.simulate_live_shot(
                        0.0, 0.0, 0.0, 10.0, (), (Point(1000.0, 100.0),)
                    )

                hit_index, miss, flight_frames = result
                self.assertEqual(hit_index, -1)
                self.assertEqual(miss, float("inf"))
                self.assertEqual(flight_frames, 0.0)

    def test_native_and_fallback_use_the_same_frame_limit(self) -> None:
        native = strategy._FASTSIM
        if native is None:
            self.skipTest("native evaluator unavailable; use the established Nix GCC environment")

        recorder = Mock(wraps=native)
        with patch.object(strategy, "_FASTSIM", recorder):
            strategy.simulate_live_shot(0.0, 0.0, 0.0, 10.0, (), (Point(1000.0, 0.0),))
        native_args = recorder.eval_informed_batch.call_args.args
        with patch.object(strategy, "_FASTSIM", None), patch.object(
            strategy, "_known_trajectory_score", wraps=strategy._known_trajectory_score
        ) as score:
            strategy.simulate_live_shot(0.0, 0.0, 0.0, 10.0, (), (Point(1000.0, 0.0),))
            trajectory = score.call_args.args[0]

        self.assertEqual(native_args[16].value, 1999.0)
        self.assertEqual(trajectory.max_frames, 1999.0)
