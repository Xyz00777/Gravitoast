from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import strategy
from gravity import GravityField, Point


class PlanetClearanceRankingTests(unittest.TestCase):
    def test_disabled_clearance_keeps_existing_winner(self) -> None:
        candidates = (("near", True, 1.0, 0.8, 2.0, 5.0), ("far", True, 1.0, 0.8, 2.0, 80.0))

        with patch.dict(os.environ, {"NW_HIDDEN_CLEARANCE_RANK": "0"}):
            ranked = strategy._rank_hidden_clearance(candidates)

        self.assertEqual(ranked[0][0], "near")

    def test_enabled_clearance_breaks_comparable_hit_tie(self) -> None:
        candidates = (("near", True, 1.0, 0.8, 2.0, 5.0), ("far", True, 1.0, 0.8, 2.0, 80.0))

        with patch.dict(os.environ, {"NW_HIDDEN_CLEARANCE_RANK": "1"}):
            ranked = strategy._rank_hidden_clearance(candidates)

        self.assertEqual(ranked[0][0], "far")

    def test_large_clearance_miss_does_not_beat_hit(self) -> None:
        candidates = (("hit", True, 1.0, 0.8, 10.0, 0.0), ("miss", False, 20.0, 0.8, 10.0, 1000.0))

        with patch.dict(os.environ, {"NW_HIDDEN_CLEARANCE_RANK": "1"}):
            ranked = strategy._rank_hidden_clearance(candidates)

        self.assertEqual(ranked[0][0], "hit")

    def test_equal_clearance_preserves_ranking_in_both_modes(self) -> None:
        candidates = (("first", True, 1.0, 0.8, 3.0, 42.0), ("second", True, 1.0, 0.8, 4.0, 42.0))
        with patch.dict(os.environ, {"NW_HIDDEN_CLEARANCE_RANK": "0"}):
            disabled = strategy._rank_hidden_clearance(candidates)
        with patch.dict(os.environ, {"NW_HIDDEN_CLEARANCE_RANK": "1"}):
            enabled = strategy._rank_hidden_clearance(candidates)
        self.assertEqual(tuple(item[0] for item in disabled), tuple(item[0] for item in enabled))

    @unittest.skipUnless(strategy._FASTSIM is not None, "C simulator unavailable")
    def test_c_and_python_fallback_clearance_match(self) -> None:
        gravity = GravityField()
        gravity._planet_tuple = ((100.0, 100.0, 400.0, 0.0),)
        gravity._planet_tuple_version = gravity.planet_version
        trajectory = strategy.ShotTrajectory(
            strategy.AimContext(Point(0.0, 0.0), (Point(30.0, 0.0),), 0, 0), 10.0, timestep=0.04
        )
        with patch.object(strategy, "_FASTSIM", None):
            fallback = strategy._trajectory_score(trajectory, 0.0, gravity, max_steps=3, exact=True)
        accelerated = strategy._trajectory_score(trajectory, 0.0, gravity, max_steps=3, exact=True)
        self.assertAlmostEqual(accelerated[4], fallback[4], delta=1e-8)


if __name__ == "__main__":
    unittest.main()
