from __future__ import annotations

import unittest
import ctypes
from types import SimpleNamespace
from unittest.mock import patch

import strategy
from gravity import GravityField, Point
from strategy import AimContext


class HiddenRefinementRegressionTests(unittest.TestCase):
    def test_alternate_plans_collects_bounded_refinements_after_coarse_hits(self) -> None:
        class FakeFastSim:
            def __init__(self) -> None:
                self.coarse_speeds: list[float] = []
                self.fine_angles: list[float] = []

            def eval_hidden_batch(self, *args: object) -> None:
                speed = args[18].value
                timestep = args[19].value
                count = args[16].value
                results = args[-1]
                if timestep > 1.0:
                    self.coarse_speeds.append(speed)
                if timestep <= 0.04:
                    self.fine_angles.extend(args[17][index] for index in range(count))
                for index in range(count):
                    results[index].miss = 1.0
                    results[index].signed_miss = 0.5
                    results[index].confidence = 0.9
                    results[index].flight_frames = 12.0
                    results[index].target_index = 0
                    results[index].slingshots = 0

        fastsim = FakeFastSim()
        context = AimContext(Point(100.0, 100.0), (Point(300.0, 100.0),), 0)
        gravity = GravityField()
        gravity.paths_seen = 1
        alternates = []

        with (
            patch.object(strategy, "_FASTSIM", fastsim),
            patch.object(strategy, "_sync_hidden_grid_c", return_value=(0, None, None, None, None)),
            patch.object(strategy, "_candidate_angles", return_value=(0.0, 5.0, 10.0)),
            patch.object(
                strategy,
                "refine_wire_speed",
                return_value=SimpleNamespace(plan=None, evaluation=None, evaluation_count=0),
            ),
        ):
            plan = strategy.choose_hidden_shot(context, gravity, 50.0, alternate_plans=alternates)

        self.assertIsNotNone(plan)
        self.assertGreater(len(fastsim.coarse_speeds), 1)
        self.assertGreater(len(fastsim.fine_angles), 15)
        self.assertGreater(len(alternates), 1)
        self.assertLessEqual(len(alternates), 6)

    def test_hidden_refinement_keeps_a_400_frame_coarse_corridor(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(500.0, 100.0),), 0, 0)
        gravity = GravityField()
        gravity.paths_seen = 1

        def coarse_score(*_args: object, **_kwargs: object) -> tuple[float, float, int, int]:
            return 1.0, 0.9, 267, 0

        def refinement_eval(
            _ox: float,
            _oy: float,
            _tx: float,
            _ty: float,
            _speed: float,
            _angle: float,
            dt: float,
            max_steps: int,
            *_args: object,
        ) -> tuple[float, float, float, float]:
            return 1.0, 1.0, 0.9, max_steps * dt, 0

        with (
            patch.object(strategy, "_FASTSIM", None),
            patch.object(strategy, "_candidate_angles", return_value=(0.0,)),
            patch.object(strategy, "_trajectory_score", side_effect=coarse_score),
            patch.object(strategy, "_single_target_eval", side_effect=refinement_eval),
        ):
            plan = strategy.choose_hidden_shot(context, gravity, 50.0)

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertGreaterEqual(plan.flight_frames, 428.0)
        self.assertLessEqual(plan.flight_frames, 600.0)


class ExistingRefinementCharacterizationTests(unittest.TestCase):
    def test_hidden_refinement_remains_bounded_for_short_corridor(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(200.0, 100.0),), 0, 0)
        gravity = GravityField()
        gravity.paths_seen = 1

        def coarse_score(*_args: object, **_kwargs: object) -> tuple[float, float, int, int]:
            return 1.0, 0.9, 20, 0

        def refinement_eval(
            _ox: float,
            _oy: float,
            _tx: float,
            _ty: float,
            _speed: float,
            _angle: float,
            dt: float,
            max_steps: int,
            *_args: object,
        ) -> tuple[float, float, float, float]:
            return 1.0, 1.0, 0.9, max_steps * dt, 0

        with (
            patch.object(strategy, "_FASTSIM", None),
            patch.object(strategy, "_candidate_angles", return_value=(0.0,)),
            patch.object(strategy, "_trajectory_score", side_effect=coarse_score),
            patch.object(strategy, "_single_target_eval", side_effect=refinement_eval),
        ):
            plan = strategy.choose_hidden_shot(context, gravity, 50.0)

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertLessEqual(plan.flight_frames, 320.0)

    def test_adjacent_secant_bracket_never_crosses_ineligible_samples(self) -> None:
        samples = ((0.0, -8.0), (1.0, 2.0), (1.5, None), (2.0, -1.0), (3.0, 9.0))

        bracket = strategy._select_secant_bracket(samples)

        self.assertEqual(bracket, ((0.0, -8.0), (1.0, 2.0)))

    def test_secant_proposal_stays_inside_bracket(self) -> None:
        bracket = ((1.0, 8.0), (2.0, 1.0))

        angle = strategy._secant_proposal(bracket)

        self.assertEqual(angle, 1.5)

    def test_retry_angles_use_midpoint_without_repeating_secant(self) -> None:
        bracket = ((0.0, -1.0), (2.0, 3.0))

        angles = strategy._secant_retry_angles(bracket, ())

        self.assertEqual(angles, (0.5, 1.0))


class SecantBracketRegressionTests(unittest.TestCase):
    def test_secant_bracket_ignores_nonfinite_and_same_sign_samples(self) -> None:
        samples = ((0.0, -4.0), (1.0, float("nan")), (2.0, 3.0), (3.0, 4.0))

        bracket = strategy._select_secant_bracket(samples)

        self.assertIsNone(bracket)

    def test_informed_entrypoint_does_not_bridge_wrong_target_sample(self) -> None:
        class FakeFastSim:
            def __init__(self) -> None:
                self.secant_calls: list[float] = []

            def eval_informed_batch(self, *args: object) -> None:
                angles = args[13]
                timestep = args[15].value
                results = args[-1]
                count = len(angles)
                for index in range(count):
                    result = results[index]
                    result.miss = 10.0
                    result.signed_miss = -10.0 if index == 0 else 10.0
                    result.confidence = 0.9
                    result.flight_frames = 12.0
                    result.target_index = 0
                    result.slingshots = 0
                if timestep == 0.04 and count == 5:
                    results[1].miss = 0.1
                    results[1].target_index = 1
                if timestep == 0.04 and count == 1:
                    self.secant_calls.append(angles[0])

        fastsim = FakeFastSim()
        context = AimContext(Point(100.0, 100.0), (Point(300.0, 100.0),), 0)

        with patch.object(strategy, "_FASTSIM", fastsim):
            plan = strategy._search_informed_speed_phase(
                context, (), (0.0,), (10.0,), True, 10.0, (), None
            )

        self.assertIsNone(plan)
        self.assertEqual(fastsim.secant_calls, [])

    def test_informed_entrypoint_retries_midpoint_after_invalid_secant(self) -> None:
        class FakeFastSim:
            def __init__(self) -> None:
                self.single_angles: list[float] = []

            def eval_informed_batch(self, *args: object) -> None:
                angles = args[13]
                timestep = args[15].value
                results = args[-1]
                count = len(angles)
                for index in range(count):
                    result = results[index]
                    result.miss = 10.0
                    result.signed_miss = 1.0
                    result.confidence = 0.9
                    result.flight_frames = 12.0
                    result.target_index = 0
                    result.slingshots = 0
                if timestep == 0.5:
                    results[0].miss = 10.0
                elif timestep == 0.25:
                    results[count // 2].miss = 5.0
                elif timestep == 0.04 and count == 5:
                    for index, miss in enumerate((-2.0, -1.0, 2.0, 3.0, 4.0)):
                        results[index].signed_miss = miss
                        results[index].miss = abs(miss)
                elif timestep == 0.04 and count == 1:
                    self.single_angles.append(angles[0])
                    if len(self.single_angles) == 1:
                        results[0].miss = 1e30
                        results[0].target_index = -1
                    else:
                        results[0].miss = 0.5
                        results[0].signed_miss = -0.5
                elif timestep == 0.04:
                    for index in range(count):
                        results[index].miss = 1.0
                        results[index].signed_miss = 0.1

        fastsim = FakeFastSim()
        context = AimContext(Point(100.0, 100.0), (Point(300.0, 100.0),), 0)

        with patch.object(strategy, "_FASTSIM", fastsim), patch.object(
            strategy,
            "refine_wire_speed",
            side_effect=lambda request, _evaluator: SimpleNamespace(
                plan=request.finalists[0], evaluation=None, evaluation_count=0
            ),
        ):
            plan = strategy._search_informed_speed_phase(
                context, (), (0.0,), (10.0,), True, 10.0, (), None
            )

        self.assertGreaterEqual(len(fastsim.single_angles), 2)
        self.assertLessEqual(len(fastsim.single_angles), 6)
        self.assertNotEqual(fastsim.single_angles[0], fastsim.single_angles[1])


if __name__ == "__main__":
    unittest.main()
