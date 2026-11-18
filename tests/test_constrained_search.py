import unittest
from unittest.mock import patch

from gravity import GravityField
from strategy import AimContext, Point, choose_hidden_shot


class _CandidateSearchReached(Exception):
    pass


class ConstrainedSearchTests(unittest.TestCase):
    def test_min_slingshots_runs_candidate_search_instead_of_always_exploring(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(500.0, 100.0),), 0, 1)
        gravity = GravityField()
        gravity.paths_seen = 5

        with patch.object(
            __import__("strategy"),
            "_exploration_shot",
            side_effect=AssertionError("constrained plan fell back to exploration"),
        ):
            with patch.object(
                __import__("strategy"),
                "_candidate_angles",
                side_effect=_CandidateSearchReached,
            ):
                with self.assertRaises(_CandidateSearchReached):
                    choose_hidden_shot(context, gravity, 100.0, obstacles=((300.0, 100.0, 20.0),))


if __name__ == "__main__":
    unittest.main()
