from __future__ import annotations

import unittest

from visible_refinement import EvaluationInput, EvaluationResult
from strategy import PLAYER_RADIUS, _verify_hidden_wire_window


class HiddenWindowVerificationTests(unittest.TestCase):
    def _result(self, candidate: EvaluationInput, miss: float) -> EvaluationResult:
        return EvaluationResult(0.0, miss, 1.0, 12.0, candidate.target, candidate.min_slingshots)

    def test_wire_rounded_angle_is_accepted_with_supported_neighbors(self) -> None:
        candidate = EvaluationInput(10.00006, 20.0, (100.0, 0.0), 0, 100)
        angles: list[float] = []

        def evaluate(item: EvaluationInput) -> EvaluationResult:
            angles.append(item.angle)
            return self._result(item, 2.0)

        verified = _verify_hidden_wire_window((candidate,), evaluate)

        self.assertIsNotNone(verified)
        assert verified is not None
        self.assertEqual(verified[0].angle, 10.0001)
        self.assertEqual(angles, [10.0001, 10.0001 - 0.004, 10.0001 + 0.004])

    def test_too_narrow_window_is_rejected(self) -> None:
        candidate = EvaluationInput(10.0, 20.0, (100.0, 0.0), 0, 100)

        def evaluate(item: EvaluationInput) -> EvaluationResult:
            miss = 2.0 if item.angle == 10.0 else PLAYER_RADIUS + 1.0
            return self._result(item, miss)

        self.assertIsNone(_verify_hidden_wire_window((candidate,), evaluate))

    def test_evaluation_count_is_bounded_and_second_finalist_is_tried(self) -> None:
        first = EvaluationInput(10.0, 20.0, (100.0, 0.0), 0, 100)
        second = EvaluationInput(20.0, 20.0, (200.0, 0.0), 0, 100)
        calls: list[EvaluationInput] = []

        def evaluate(item: EvaluationInput) -> EvaluationResult:
            calls.append(item)
            miss = 2.0
            if item.target == first.target and item.angle != 10.0:
                miss = 9.0
            return self._result(item, miss)

        verified = _verify_hidden_wire_window((first, second, first), evaluate)

        self.assertIsNotNone(verified)
        assert verified is not None
        self.assertEqual(verified[0].target, second.target)
        self.assertLessEqual(len(calls), 6)
        self.assertEqual(len(calls), 6)

    def test_constrained_candidate_is_not_subject_to_ordinary_window_check(self) -> None:
        candidate = EvaluationInput(10.0, 20.0, (100.0, 0.0), 2, 100)
        calls: list[EvaluationInput] = []

        def evaluate(item: EvaluationInput) -> EvaluationResult:
            calls.append(item)
            return self._result(item, 2.0)

        self.assertIsNone(_verify_hidden_wire_window((candidate,), evaluate))
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
