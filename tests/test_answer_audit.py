"""Clean-room numeric/format answer audit contracts."""

import unittest
from decimal import Decimal

from evaluation.answer_audit import audit_rows, paired_audit, recover_numeric


class NumericAudit(unittest.TestCase):
    def test_explicit_review_of_missing_answer_and_fraction(self):
        rows = [
            {
                "id": 1,
                "completion": "unfinished reasoning",
                "gold": "9",
                "valid": False,
                "correct": False,
            },
            {
                "id": 2,
                "completion": "#### 1/175",
                "gold": "180",
                "valid": False,
                "correct": False,
            },
        ]
        review = {
            1: {"kind": "no_final_answer", "reason": "No answer submitted"},
            2: {
                "kind": "numeric",
                "numeric": "1/175",
                "reason": "Explicit final fraction",
            },
        }
        automatic = audit_rows(rows)
        self.assertEqual(automatic["counts"]["unresolved"], 2)
        result = audit_rows(rows, review)
        self.assertEqual(result["counts"]["noncompliant_incorrect"], 2)
        self.assertEqual(result["no_final_answer"], 1)
        self.assertTrue(result["numeric_accuracy_is_complete"])

    def test_review_cannot_override_parsed_numeric_answer(self):
        rows = [
            {
                "id": 1,
                "completion": "#### 2 + 3 = 5",
                "gold": "9",
                "valid": False,
                "correct": False,
            }
        ]
        with self.assertRaisesRegex(ValueError, "only resolve an unresolved"):
            audit_rows(
                rows, {1: {"kind": "numeric", "numeric": "9", "reason": "Not allowed"}}
            )

    def test_review_cannot_include_another_example(self):
        with self.assertRaisesRegex(ValueError, "outside the evaluation"):
            audit_rows([], {3: {"kind": "no_final_answer", "reason": "Wrong ID"}})

    def test_explicit_final_assertions(self):
        for text, expected in [
            ("#### 75 - 66 = 9", "9"),
            ("work = #### 133", "133"),
            ("#### 1 page", "1"),
            (r"#### $ \frac{9}{4} $", "2.25"),
            ("#### 6,400 + 4,800 = 11,200", "11200"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(recover_numeric(text)[0], Decimal(expected))

    def test_does_not_repair_or_search_reasoning(self):
        for text in (
            "The number 9 appears here.\nI cannot solve this.",
            "#### 3 + 1.5",
            "#### 2 or 9",
            "#### 9\nbut maybe something else",
            r"#### \frac{1}{0}",
        ):
            self.assertIsNone(recover_numeric(text)[0])

    def test_four_categories_and_format_regression(self):
        def row(text, valid, correct):
            return {
                "id": 1,
                "completion": text,
                "gold": "9",
                "valid": valid,
                "correct": correct,
            }

        report = paired_audit(
            [row("#### 9", True, True)], [row("#### 75 - 66 = 9", False, False)]
        )
        self.assertEqual(
            report["transitions"]["compliant_correct"]["noncompliant_correct"], 1
        )
        self.assertEqual(report["after"]["numeric_correct"], 1)
