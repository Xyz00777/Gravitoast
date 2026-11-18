from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import strategy


class HiddenHitRobustnessTests(unittest.TestCase):
    def test_robust_hit_breaks_an_equal_rank_tie_only_when_enabled(self) -> None:
        rank = (False, 3.0, 10.0, 1.0, 0, 0, 12.0)
        candidates = (("fragile", rank, None), ("robust", rank, 0.4))

        with patch.dict(os.environ, {"NW_HIDDEN_HIT_ROBUST": "0"}):
            disabled = strategy._rank_hidden_hit_robustness(candidates)
        with patch.dict(os.environ, {"NW_HIDDEN_HIT_ROBUST": "1"}):
            enabled = strategy._rank_hidden_hit_robustness(candidates)

        self.assertEqual(disabled[0][0], "fragile")
        self.assertEqual(enabled[0][0], "robust")

    def test_fragile_candidates_keep_existing_order_when_no_robust_hit_exists(self) -> None:
        candidates = (
            ("best-fragile", (False, 1.0, 10.0, 1.0, 0, 0, 12.0), None),
            ("fallback", (False, 2.0, 10.0, 1.0, 0, 0, 12.0), None),
        )

        with patch.dict(os.environ, {"NW_HIDDEN_HIT_ROBUST": "1"}):
            ranked = strategy._rank_hidden_hit_robustness(candidates)

        self.assertEqual(tuple(candidate[0] for candidate in ranked), ("best-fragile", "fallback"))


if __name__ == "__main__":
    unittest.main()
