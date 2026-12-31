"""Отчёт сохраняет измерение, но не превращает старую подсказку в рекомендацию."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _common.match_candidate import CANDIDATE_KEY, current_portrait_candidate, get_report_match_distance


class ReportDistanceTests(unittest.TestCase):
    def test_revision_changes_priority_but_not_the_candidate(self):
        hint = {"student_id": "A7K3-S001", "cluster_label": 0,
                "distance": 0.38254, "input_revision": "old"}
        face = {CANDIDATE_KEY: hint.copy(), "match_distance": 0.72}
        self.assertEqual(get_report_match_distance(face, "old"), 0.3825)
        self.assertEqual(get_report_match_distance(face, "new"), 0.72)
        del face["match_distance"]
        for revision in (None, "", "new"):
            with self.subTest(revision=revision):
                self.assertEqual(get_report_match_distance(face, revision), 0.3825)
                self.assertIsNone(current_portrait_candidate(face, revision))
        self.assertEqual(face, {CANDIDATE_KEY: hint})

    def test_invalid_numbers_are_skipped_in_both_sources(self):
        for bad in (None, False, True, "0.25", [], {}, -1.0, -0.01, float("nan"),
                    float("inf"), float("-inf"), 10**400):
            with self.subTest(bad=bad):
                hint = {"student_id": "A7K3-S001", "cluster_label": 0,
                        "distance": bad, "input_revision": "current"}
                face = {CANDIDATE_KEY: hint, "match_distance": bad}
                self.assertIsNone(current_portrait_candidate(face, "current"))
                self.assertEqual(get_report_match_distance(face, "current"), -1.0)
                self.assertEqual(get_report_match_distance({**face, "match_distance": 1.0}, "current"), 1.0)
                hint["distance"] = 0
                self.assertEqual(get_report_match_distance(face, "new"), 0.0)

    def test_missing_or_malformed_candidate(self):
        for hint in (None, [], "invalid", {}):
            self.assertEqual(get_report_match_distance({CANDIDATE_KEY: hint}), -1.0)


if __name__ == "__main__":
    unittest.main()
