import unittest

from src.evaluation.evaluate import evaluate
from src.evaluation.evaluate_retrieval import (
    expand_reference_options,
    validate_parallel_lines as validate_retrieval_lines,
)


class TestEvaluation(unittest.TestCase):
    def test_evaluate_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            evaluate(
                predictions=["Hà Nội"],
                references=["Hà Nội", "Quảng Ninh"],
            )

    def test_evaluate_supports_multiple_references(self):
        metrics = evaluate(
            predictions=["Hồ Gươm"],
            references=["Hồ Hoàn Kiếm;Hồ Gươm"],
        )

        self.assertEqual(
            metrics["exact_match"],
            1.0,
        )

    def test_retrieval_validation_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            validate_retrieval_lines(
                questions=["Hồ Hoàn Kiếm ở đâu?"],
                references=[],
            )

    def test_retrieval_expands_list_references(self):
        options = expand_reference_options(
            "Vịnh Hạ Long, Bảo tàng Quảng Ninh;Hạ Long"
        )

        self.assertIn(
            "Vịnh Hạ Long",
            options,
        )
        self.assertIn(
            "Bảo tàng Quảng Ninh",
            options,
        )


if __name__ == "__main__":
    unittest.main()
