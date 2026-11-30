from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from server_reference import Launch, Scene, Vec, simulate
from server_reference import Planet as ReferencePlanet

from gravity import GravityField, ImpactCluster, Point
from trajectory_fit import (
    FitResult,
    PlanetFit,
    TrajectoryObservation,
    fit_planets_to_trajectories,
)


class TrajectoryFitTests(unittest.TestCase):
    def test_position_fit_improves_perturbed_planet_model(self) -> None:
        # Given a server-generated curved path and a perturbed planet, When fitting positions, Then the model moves closer with lower loss.
        true_planet = ReferencePlanet(Vec(200.0, 0.0), 30.0, 2_700.0)
        trace = simulate(
            Launch(Vec(-200.0, 0.0), 20.0, 10.0),
            Scene((true_planet,), (), Vec(2_000.0, 2_000.0), 500.0),
        )
        observation = TrajectoryObservation(
            tuple(Point(point.x, point.y) for point in trace.points[:81]),
            20.0,
            10.0,
        )
        initial = PlanetFit(188.0, 7.0, 30.0, 2_700.0)

        result = fit_planets_to_trajectories((observation,), (initial,))

        self.assertLess(result.final_loss, result.initial_loss * 0.98)
        fitted = result.planets[0]
        self.assertLess(math.hypot(fitted.x - 200.0, fitted.y), math.hypot(initial.x - 200.0, initial.y))
        self.assertAlmostEqual(fitted.mass, fitted.radius**3 / 10.0)

    def test_gravity_field_applies_periodic_fit_and_clears_observations(self) -> None:
        # Given twelve completed traces and an impact cluster, When the periodic fit runs, Then its model is applied and reset clears trace history.
        field = GravityField()
        field.impact_clusters.append(ImpactCluster(100.0, 100.0, 30.0, 2_700.0, hits=2))
        observation = TrajectoryObservation(
            (Point(-100.0, 0.0), Point(-99.0, 0.0), Point(-98.0, 0.0), Point(-97.0, 0.0)),
            0.0,
            10.0,
        )
        fitted = PlanetFit(112.0, 100.0, 30.0, 2_700.0)

        with (
            patch.dict("os.environ", {"NW_TRAJECTORY_FIT": "1"}),
            patch("trajectory_fit.fit_planets_to_trajectories", return_value=FitResult((fitted,), 5.0, 2.0, 1)) as fit,
        ):
            for _ in range(12):
                field.observe_path(observation.path, (), observation.angle, observation.speed)

        self.assertEqual(fit.call_count, 1)
        self.assertEqual(field.impact_clusters[0].center_x, 112.0)
        field.clear()
        self.assertEqual(field.trajectory_observations, ())

    def test_trajectory_fit_is_disabled_by_default(self) -> None:
        # Given no opt-in flag, When twelve traces arrive, Then the fitter is not called.
        field = GravityField()
        field.impact_clusters.append(ImpactCluster(100.0, 100.0, 30.0, 2_700.0, hits=2))
        path = (Point(-100.0, 0.0), Point(-99.0, 0.0), Point(-98.0, 0.0), Point(-97.0, 0.0))

        with (
            patch.dict("os.environ", {}, clear=True),
            patch("trajectory_fit.fit_planets_to_trajectories") as fit,
        ):
            for _ in range(12):
                field.observe_path(path, (), 0.0, 10.0)

        fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
