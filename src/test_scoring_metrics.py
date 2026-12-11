"""Unit tests for normalized Exact Match and whitespace-token F1 scoring."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring_metrics import compute_em_f1, normalize_answer  # noqa: E402


class TestScoringMetrics(unittest.TestCase):
    def test_normalize_preserves_indic_marks_and_strips_punctuation(self) -> None:
        self.assertEqual(normalize_answer("  New Rochelle,  1789! "), "new rochelle 1789")
        self.assertEqual(normalize_answer("দিল্লি।  "), "দিল্লি")
        self.assertEqual(normalize_answer("अंतिम-चरण (१२)"), "अंतिमचरण १२")
        self.assertEqual(normalize_answer(None), "")
        self.assertEqual(normalize_answer("  \t\n "), "")

    def test_exact_match_and_partial_token_f1(self) -> None:
        exact = compute_em_f1("विलियम पिट,", "विलियम पिट")
        self.assertEqual(exact["em"], 1.0)
        self.assertEqual(exact["token_f1"], 1.0)

        partial = compute_em_f1("ब्रिटिश साम्राज्य और भारत", "ब्रिटिश साम्राज्य")
        self.assertEqual(partial["em"], 0.0)
        self.assertAlmostEqual(partial["token_f1"], 2.0 / 3.0)

    def test_duplicate_token_overlap_and_empty_inputs(self) -> None:
        dup = compute_em_f1("ஒரு ஒரு ஒரு", "ஒரு நாள்")
        self.assertEqual(dup["em"], 0.0)
        self.assertAlmostEqual(dup["token_f1"], 2.0 * (1.0 / 3.0) * 0.5 / ((1.0 / 3.0) + 0.5))

        empty = compute_em_f1("", "பதில்")
        self.assertEqual(empty["em"], 0.0)
        self.assertEqual(empty["token_f1"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
