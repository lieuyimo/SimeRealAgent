import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "requires NumPy")
class TestOperatorStudyAnalysis(unittest.TestCase):
    def test_unresolved_rounds_do_not_enter_paired_accuracy(self):
        import numpy as np

        from paper.revision_20261126.analysis.analyze_study import analyze, build_records

        groups = {}
        for participant in ("P000", "P001"):
            for index in range(12):
                round_number = index + 3
                condition = "C1" if index < 6 else "C2"
                start = {
                    "event": "start",
                    "condition": condition,
                    "scored": True,
                    "scenario": "S1",
                }
                events = [start]
                if index == 11 and participant == "P000":
                    events.append({**start, "event": "timeout", "initial_decision_time_s": 90})
                elif index != 11:
                    events.append({
                        **start,
                        "event": "choice",
                        "initial_choice": "REALIGN",
                        "final_choice": "REALIGN",
                        "initial_correct": True,
                        "final_correct": True,
                        "initial_decision_time_s": 12,
                        "confidence": 90,
                    })
                groups[participant, round_number] = events
        groups["P002", 1] = [{"event": "start", "condition": "C1", "practice": True}]

        records = build_records(groups)
        unresolved = next(r for r in records if r["participant"] == "P001" and r["round"] == 14)
        self.assertIsNone(unresolved["initial_correct"])
        self.assertFalse(unresolved["timeout"])

        result = analyze(records, np.random.default_rng(7))
        self.assertEqual(result["completion"], {"P000": 12, "P001": 11, "P002": 0})
        self.assertEqual(result["incomplete_participants"], ["P001", "P002"])
        self.assertEqual(result["completion_by_condition"]["P001"], {"C1": 6, "C2": 5})
        self.assertEqual(result["n_records"], 23)
        self.assertEqual(result["round_outcomes_by_condition"]["C2"], {
            "n_submitted": 10,
            "n_timeouts": 1,
            "n_unresolved": 1,
            "n_resolved": 11,
            "timeout_rate_among_resolved": 1 / 11,
        })
        self.assertEqual(result["pooled"]["n_participants"], 1)
        self.assertEqual(result["pooled"]["n_trials"], 12)
        self.assertAlmostEqual(result["pooled"]["mean_acc_C2"], 5 / 6)
        self.assertEqual(result["timeout_sensitivity_pooled"]["n_trials"], 11)
        self.assertEqual(result["timeout_sensitivity_pooled"]["mean_acc_C2"], 1)
        self.assertEqual(result["secondary"]["initial_decision_time_s"]["C2_mean"], 12)
        self.assertEqual(result["secondary"]["confidence"]["C2_mean"], 90)
        self.assertEqual(result["choice_revision"]["n_trials"], 11)

    def test_questionnaire_and_missing_block_ratings(self):
        import numpy as np

        from paper.revision_20261126.analysis.analyze_study import (
            TLX_ITEMS,
            secondary,
            summarize_post_questionnaire,
        )

        events = {
            "P000": {"jian": [7] * 4 + [1] * 7 + [7], "manipulation": "Private text"},
            "P001": {"jian": [8] * 12},
        }
        result = summarize_post_questionnaire(events, {"P000", "P001", "P002"})
        self.assertEqual(result["n_valid"], 1)
        self.assertEqual(result["n_invalid"], 1)
        self.assertEqual(result["n_missing_among_primary_participants"], 1)
        self.assertEqual(result["mean_trust_score_1_to_7"], 7)
        self.assertEqual(result["items"][4], {"item": 5, "mean_raw": 1, "mean_scored": 7})
        self.assertNotIn("Private text", str(result))

        blocks = {
            ("P000", 0, "C1"): {"tlx": dict.fromkeys(TLX_ITEMS, 30), "trust": 80},
            ("P000", 1, "C2"): {"tlx": dict.fromkeys(TLX_ITEMS, 40), "trust": 50},
            ("P000", 2, "C2"): {"tlx": dict.fromkeys(TLX_ITEMS, 60), "trust": 60},
        }
        rng = np.random.default_rng(7)
        self.assertEqual(secondary([], rng, blocks)["tlx_raw"]["n_participants"], 0)
        blocks["P000", 3, "C1"] = {"tlx": dict.fromkeys(TLX_ITEMS, 50), "trust": 70}
        result = secondary([], rng, blocks)
        self.assertEqual(result["tlx_raw"]["n_participants"], 1)
        self.assertEqual(result["tlx_raw"]["mean_diff"], 10)
        self.assertEqual(result["trust"]["mean_diff"], -20)
