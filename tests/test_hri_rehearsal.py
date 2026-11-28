import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from webar_bbo.hri_rehearsal import HriRehearsal, TLX_ITEMS, rehearsal_assignment, rehearsal_scene
from webar_bbo.virtual_space import compute_click_grounding_sample


class TestHriRehearsal(unittest.TestCase):
    def test_assignments_balance_conditions_tasks_and_carryover(self):
        assignments = [rehearsal_assignment(f"R{n:03}") for n in range(16)]
        for period in range(4):
            self.assertEqual({items[period]["condition"] for items in assignments}, set("ABCD"))
        for condition in "ABCD":
            tasks = sorted(trial["task"] for items in assignments for trial in items if trial["condition"] == condition)
            self.assertEqual(tasks, [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4)
        transitions = [(a["condition"], b["condition"]) for items in assignments[:4] for a, b in zip(items, items[1:])]
        self.assertEqual(len(set(transitions)), 12)

    def test_retry_and_expiration_are_durable(self):
        with TemporaryDirectory() as directory, patch("webar_bbo.hri_rehearsal.time") as clock:
            store = HriRehearsal(Path(directory))

            def respond(action, request_id="unique_01", **extra):
                return store.advance({
                    "participant": "R000", "period": 1, "request_id": request_id, "action": action, **extra,
                })

            clock.return_value = 1234
            self.assertEqual(respond("start")["remaining_sec"], 90)
            clock.return_value = 1244
            self.assertEqual(respond("start")["remaining_sec"], 80)
            clock.return_value = 1344
            store = HriRehearsal(Path(directory))
            self.assertEqual(respond("status")["reason"], "timeout")
            self.assertEqual(respond("status")["reason"], "timeout")
            ratings = dict.fromkeys(TLX_ITEMS, 0)
            with self.assertRaisesRegex(ValueError, "trust rating"):
                respond("ratings", "unique_02", ratings=ratings)
            self.assertEqual(respond("ratings", "unique_02", ratings=ratings, trust=73)["period"], 2)
            self.assertEqual(respond("ratings", "unique_02", ratings=ratings, trust=73)["state"], "ready")
            rows = [json.loads(line) for line in store.log_path.read_text().splitlines()]
            self.assertEqual([row["event"] for row in rows], ["start", "finish", "ratings"])
            self.assertEqual(rows[1]["elapsed_sec"], 90)
            self.assertEqual(rows[2]["trust"], 73)

    def test_fixed_view_click_succeeds_only_after_realign(self):
        with TemporaryDirectory() as directory:
            store = HriRehearsal(Path(directory))
            request = {"participant": "R000", "period": 1}
            sample = compute_click_grounding_sample(rehearsal_scene(0), 76)
            pixel = [sample["u_px"], sample["v_px"]]

            def respond(action, request_id, **fields):
                return store.advance({**request, "action": action, "request_id": request_id, **fields})

            self.assertEqual(respond("start", "request_1")["state"], "active")
            miss = respond("click", "request_2", pixel=pixel, camera_pos=[0, 0, 0])
            self.assertAlmostEqual(miss["placement_mm"], 102, places=1)
            respond("realign", "request_3")
            hit = respond("click", "request_4", pixel=pixel)
            self.assertEqual(hit["reason"], "success")
            self.assertEqual(respond("click", "request_4", pixel=pixel)["reason"], "success")
            rows = [json.loads(line) for line in store.log_path.read_text().splitlines()]
            self.assertEqual([row["event"] for row in rows], ["start", "click", "realign", "finish"])
