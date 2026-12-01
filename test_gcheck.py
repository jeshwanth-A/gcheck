import unittest
from pathlib import Path

from gcheck import Report, check, compare

POLICY = "The studio lends tripods for two days. Pickup is at the front desk."
EXAMPLES = [
    ("supported", "You can borrow a tripod for two days.", ["supported"]),
    ("unsupported", "The studio delivers tripods to your home.", ["unsupported"]),
    ("mixed", "Pickup is at the front desk and delivery is free.", ["supported", "unsupported"]),
]


class GroundingTests(unittest.TestCase):
    def test_handbook_grades_live(self):
        folder = Path(__file__).with_name("examples")
        policy = (folder / "policy.txt").read_text(encoding="utf-8")
        supported, unsupported = "supported", "unsupported"
        cases = [
            ("bad", 25, [unsupported, unsupported, unsupported, supported]),
            ("average", 50, [supported, unsupported, supported, unsupported]),
            ("good", 75, [supported, supported, supported, unsupported]),
        ]
        for grade, score, verdicts in cases:
            with self.subTest(grade=grade):
                answer = (folder / f"{grade}.txt").read_text(encoding="utf-8")
                report = check(policy, answer)
                self.assertEqual([claim.verdict for claim in report.claims], verdicts)
                self.assertEqual((report.score_percent, report.grade), (score, grade))

    def test_no_claims_has_no_grade(self):
        report = Report(claims=[])
        self.assertIsNone(report.score_percent)
        self.assertIsNone(report.grade)

    def test_examples_live(self):
        for name, answer, expected in EXAMPLES:
            with self.subTest(name=name):
                claims = check(POLICY, answer).claims
                self.assertEqual([claim.verdict for claim in claims], expected)
                for claim in claims:
                    self.assertTrue(claim.claim.strip())
                    if claim.verdict == "supported":
                        self.assertTrue(claim.evidence)
                        self.assertIn(claim.evidence, POLICY)

    def test_comparison_live(self):
        folder = Path(__file__).with_name("examples")
        result = compare((folder / "policy.txt").read_text(), (folder / "average.txt").read_text())
        self.assertEqual(len(set(result["passages"])), 3)
        full, rag = result["full"], result["rag"]
        self.assertEqual([c["claim"] for c in full["claims"]], [c["claim"] for c in rag["claims"]])
        self.assertEqual(result["score_percent"], (full["score_percent"] + rag["score_percent"]) / 2)

    def test_empty_answer(self):
        with self.assertRaisesRegex(ValueError, "Provide both"):
            check(POLICY, " ")


if __name__ == "__main__":
    unittest.main()
