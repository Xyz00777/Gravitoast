import unittest

from visible_refinement import (
    EvaluationInput,
    EvaluationResult,
    RefinementRequest,
    refine_wire_speed,
)


class ConstrainedRefinementContractTests(unittest.TestCase):
    def test_exact_legal_base_survives_neighbor_losing_slingshot(self) -> None:
        target = (80.0, 20.0)
        original = EvaluationInput(30.0, 10.0, target, 2)
        calls: list[EvaluationInput] = []

        def evaluate(candidate: EvaluationInput) -> EvaluationResult:
            calls.append(candidate)
            slingshots = 1 if candidate.angle == 29.998 else 2
            miss = 1.0 if candidate.angle == 30.0 and candidate.speed == 10.0 else 2.0
            return EvaluationResult(miss, miss, 0.8, 100.0, target, slingshots)

        result = refine_wire_speed(RefinementRequest((original,), 10.0, 2), evaluate)

        self.assertEqual(result.plan, original)
        self.assertEqual(result.evaluation_count, len(calls))

    def test_invalid_base_is_rejected_even_when_corrections_are_legal(self) -> None:
        target = (80.0, 20.0)
        original = EvaluationInput(30.0, 10.0, target, 2)

        def evaluate(candidate: EvaluationInput) -> EvaluationResult:
            slingshots = 2 if candidate.angle != 30.0 else 1
            return EvaluationResult(5.0, 5.0, 0.8, 100.0, target, slingshots)

        result = refine_wire_speed(RefinementRequest((original,), 10.0, 2), evaluate)

        self.assertIsNone(result.plan)


if __name__ == "__main__":
    unittest.main()
