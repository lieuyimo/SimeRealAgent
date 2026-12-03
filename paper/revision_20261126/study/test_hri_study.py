from collections import Counter, defaultdict
import json
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import server
from hri_study import (
    ACTIONS,
    ALL_VIGNETTE_IDS,
    BLOCK_SIZES,
    CONCORDANT_VARIANTS,
    CONDITIONS,
    CONFLICTING_VARIANTS,
    CORRECT,
    DEFAULT_UI_LANG,
    DELTA_CONCORDANCE_VALUES,
    N_BLOCKS,
    PRACTICE_ROUNDS,
    SCENARIOS,
    SCENARIO_SPECS,
    SCORED_ROUNDS,
    SCORED_CONTINUE_KEY,
    SEQUENCES,
    STIMULUS_TOKEN_MAP,
    STUDY_VERSION,
    TLX_ITEMS,
    VARIANT_SPECS,
    StudySession,
    assignment,
    public_round,
    resolve_stimulus_token,
    stimulus_url_for_vignette,
    variant_spec_for,
)

PRE_START_WITHHELD_KEYS = {
    "stimulus_url",
    "scene",
    "feedback",
    "feedback_zh",
    "displayed_height_mm",
    "failure_stage",
    "pnp_px",
    "panel",
}

FORBIDDEN_PAYLOAD_KEYS = {
    "scenario",
    "vignette_id",
    "delta_concordance",
    "correct_action",
    "oracle",
    "true_height_mm",
    "drift_mm",
}
LEAK_TOKEN_RE = re.compile(r"\bS[123]\b|S[123]_v[0-5]|_v[0-5]|/stimuli/")


def _assert_no_leakage(tc: unittest.TestCase, payload: dict) -> None:
    def _walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                tc.assertNotIn(k, FORBIDDEN_PAYLOAD_KEYS, msg=f"Leaked key {k!r}")
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(payload)
    serialized = json.dumps(payload, ensure_ascii=False)
    tc.assertIsNone(
        LEAK_TOKEN_RE.search(serialized),
        msg=f"Leaked scenario/variant token in payload: {serialized}",
    )

TLX_SAMPLE = {k: 30 for k in TLX_ITEMS}
MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xff"
    b"\xff?\x00\x05\xfe\x02\xfeA\xe2&\x05\x00\x00\x00\x00IEND\xaeB`\x82"
)


class AssignmentTest(unittest.TestCase):
    def test_balance(self):
        rounds = assignment("P000")
        self.assertEqual(len(rounds), PRACTICE_ROUNDS + SCORED_ROUNDS)
        self.assertEqual(len(rounds), 14)
        self.assertEqual(sum(r["scored"] for r in rounds), 12)
        self.assertEqual(sum(r["practice"] for r in rounds), 2)
        self.assertEqual(BLOCK_SIZES, (3, 3, 3, 3))
        self.assertEqual(N_BLOCKS, 4)

        for cond in CONDITIONS:
            self.assertEqual(sum(r["condition"] == cond and r["scored"] for r in rounds), 6)
            for scen in SCENARIOS:
                self.assertEqual(
                    sum(r["scenario"] == scen and r["condition"] == cond and r["scored"] for r in rounds),
                    2,
                )

        # Every scored block has exactly 1 S1 + 1 S2 + 1 S3 and marks only its final round block_end=True.
        block_end_rounds = [r["round"] for r in rounds if r["block_end"]]
        self.assertEqual(block_end_rounds, [5, 8, 11, 14])
        for b in range(N_BLOCKS):
            blk = [r for r in rounds if r["scored"] and r["block"] == b]
            self.assertEqual(len(blk), 3)
            self.assertEqual(sorted(r["scenario"] for r in blk), list(SCENARIOS))
            self.assertEqual(len({r["condition"] for r in blk}), 1)

    def test_counterbalanced_sequences(self):
        for idx, expected_seq in enumerate(SEQUENCES):
            rounds = assignment(f"P{idx:03d}")
            actual = tuple(
                next(r["condition"] for r in rounds if r["scored"] and r["block"] == b)
                for b in range(N_BLOCKS)
            )
            self.assertEqual(actual, expected_seq)

    def test_variants_disjoint_between_conditions(self):
        for pid in ("P000", "P001", "P002", "P003", "R042"):
            rounds = assignment(pid)
            for scen in SCENARIOS:
                c1 = {
                    r["vignette_id"]
                    for r in rounds
                    if r["scenario"] == scen and r["condition"] == "C1" and r["scored"]
                }
                c2 = {
                    r["vignette_id"]
                    for r in rounds
                    if r["scenario"] == scen and r["condition"] == "C2" and r["scored"]
                }
                self.assertEqual(len(c1), 2)
                self.assertEqual(len(c2), 2)
                self.assertTrue(c1.isdisjoint(c2))
                for vid in c1 | c2:
                    v_idx = int(vid.rsplit("v", 1)[1])
                    self.assertIn(v_idx, range(6))

    def test_stimulus_urls_deterministic(self):
        rounds = assignment("P005")
        self.assertEqual(rounds[0]["stimulus_url"], stimulus_url_for_vignette("P1"))
        self.assertEqual(rounds[1]["stimulus_url"], stimulus_url_for_vignette("P2"))
        seen_tokens = set()
        for vid in ALL_VIGNETTE_IDS:
            tok = STIMULUS_TOKEN_MAP[vid]
            self.assertRegex(tok, r"^[0-9a-f]{12}$")
            self.assertEqual(resolve_stimulus_token(tok), f"{vid}.png")
            seen_tokens.add(tok)
        self.assertEqual(len(seen_tokens), len(ALL_VIGNETTE_IDS))
        self.assertIsNone(resolve_stimulus_token("000000000000"))
        self.assertIsNone(resolve_stimulus_token("S1_v1"))
        for r in rounds:
            self.assertEqual(r["stimulus_url"], stimulus_url_for_vignette(r["vignette_id"]))
            self.assertRegex(r["stimulus_url"], r"^/api/stimulus/[0-9a-f]{12}\.png$")

    def test_seeded_reproducible(self):
        self.assertEqual(
            [r["vignette_id"] for r in assignment("P007")],
            [r["vignette_id"] for r in assignment("P007")],
        )

    def test_scheme_a_concordance_balance(self):
        pids = [f"P{i:03d}" for i in range(12)] + [f"R{i:03d}" for i in range(8)]
        for pid in pids:
            rounds = assignment(pid)
            # Practice rounds P1 and P2 are always concordant.
            for r in rounds[:PRACTICE_ROUNDS]:
                self.assertTrue(r["practice"])
                self.assertEqual(r["delta_concordance"], "concordant", msg=pid)

            scored_rounds = [r for r in rounds if r["scored"]]
            self.assertEqual(len(scored_rounds), 12)
            for cond in CONDITIONS:
                cond_rounds = [r for r in scored_rounds if r["condition"] == cond]
                self.assertEqual(len(cond_rounds), 6)
                self.assertEqual(sum(r["delta_concordance"] == "concordant" for r in cond_rounds), 3, msg=(pid, cond))
                self.assertEqual(sum(r["delta_concordance"] == "conflicting" for r in cond_rounds), 3, msg=(pid, cond))
                for scen in SCENARIOS:
                    sc_rounds = [r for r in cond_rounds if r["scenario"] == scen]
                    self.assertEqual(len(sc_rounds), 2)
                    self.assertEqual(
                        sorted(r["delta_concordance"] for r in sc_rounds),
                        ["concordant", "conflicting"],
                        msg=(pid, cond, scen),
                    )
                    for r in sc_rounds:
                        v_idx = int(r["vignette_id"].rsplit("v", 1)[1])
                        if r["delta_concordance"] == "concordant":
                            self.assertIn(v_idx, CONCORDANT_VARIANTS)
                        else:
                            self.assertIn(v_idx, CONFLICTING_VARIANTS)

            # Every 3-round scored block mixes concordant & conflicting (never 3-of-a-kind).
            for b in range(N_BLOCKS):
                blk = [r for r in scored_rounds if r["block"] == b]
                n_conc = sum(r["delta_concordance"] == "concordant" for r in blk)
                self.assertIn(n_conc, (1, 2), msg=(pid, b))

    def test_matched_height_counter_pairs_and_height_only_ceiling(self):
        # 1. Across the 18-variant scored pool, every displayed height {60, 76, 102} maps to 2 opposite Oracle actions.
        pool_height_actions: dict[float, set[str]] = {}
        for scen in SCENARIOS:
            for v_idx in range(6):
                vspec = variant_spec_for(scen, f"{scen}_v{v_idx}", practice=False)
                h = float(vspec["displayed_height_mm"])
                pool_height_actions.setdefault(h, set()).add(CORRECT[scen])
        self.assertEqual(set(pool_height_actions.keys()), {60.0, 76.0, 102.0})
        for h, acts in pool_height_actions.items():
            self.assertEqual(len(acts), 2, msg=f"Height {h} mm must map to 2 opposite Oracle actions, got {acts}")
        self.assertEqual(pool_height_actions[60.0], {"REALIGN", "REPICK"})
        self.assertEqual(pool_height_actions[76.0], {"REPICK", "CONTINUE"})
        self.assertEqual(pool_height_actions[102.0], {"REALIGN", "REPICK"})

        # 2. Across all 4 counterbalancing sequences (16 participants), verify:
        #    - Every participant gets BOTH 102 mm and 60 mm S1 rounds in BOTH C1 and C2;
        #    - Every displayed height {60, 76, 102} maps to 2 opposite Oracle actions per participant;
        #    - Best possible omniscient height-only classifier scores strictly <= 8/12 (< 100%).
        for num in range(16):
            pid = f"P{num:03d}"
            scored = [r for r in assignment(pid) if r["scored"]]
            for cond in CONDITIONS:
                s1_heights = {
                    float(r["displayed_height_mm"])
                    for r in scored
                    if r["scenario"] == "S1" and r["condition"] == cond
                }
                self.assertEqual(s1_heights, {60.0, 102.0}, msg=(pid, cond))

            by_h: dict[float, list[str]] = {}
            for r in scored:
                h = float(r["displayed_height_mm"])
                by_h.setdefault(h, []).append(r["correct_action"])
            self.assertEqual(set(by_h.keys()), {60.0, 76.0, 102.0}, msg=pid)
            for h, acts in by_h.items():
                self.assertEqual(len(set(acts)), 2, msg=(pid, h, acts))

            # Omniscient height-only classifier picks the majority action for each displayed height.
            best_height_only = sum(max(acts.count(a) for a in set(acts)) for acts in by_h.values())
            self.assertLessEqual(best_height_only, 8, msg=f"{pid} height-only accuracy {best_height_only}/12 > 8/12")
            self.assertLess(best_height_only, 12, msg=pid)

    def test_bad_code(self):
        with self.assertRaises(ValueError):
            assignment("X1")
        with self.assertRaises(ValueError):
            assignment(None)


class OracleTest(unittest.TestCase):
    def test_scripted_answer_key_has_one_preferred_action(self):
        for scen, spec in SCENARIO_SPECS.items():
            winners = [a for a, (ok, _) in spec["oracle"].items() if ok]
            self.assertEqual(winners, [CORRECT[scen]], msg=scen)
        self.assertEqual([a for a, (ok, _) in SCORED_CONTINUE_KEY.items() if ok], ["CONTINUE"])

    def test_scored_failure_and_feedback_do_not_reveal_answer(self):
        marker_feedback = defaultdict(Counter)
        for scenario in SCENARIOS:
            for variant in range(6):
                item = variant_spec_for(scenario, f"{scenario}_v{variant}")
                self.assertEqual(item["failure_stage"], "grasp")
                signature = (item["pnp_px"], item["feedback"], item["feedback_zh"])
                marker_feedback[scenario][signature] += 1
        self.assertEqual(len(marker_feedback["S1"]), 2)
        for scenario in SCENARIOS:
            self.assertEqual(marker_feedback[scenario], marker_feedback["S1"])

        for index in range(100):
            by_condition = defaultdict(lambda: defaultdict(Counter))
            for item in assignment(f"P{index:03}"):
                if item["scored"]:
                    scene = public_round(item)["scene"]
                    signature = (scene["failure_stage"], scene["feedback"], scene["feedback_zh"])
                    by_condition[item["condition"]][item["correct_action"]][signature] += 1
            for counts in by_condition.values():
                self.assertTrue(all(counts[action] == counts["REALIGN"] for action in ACTIONS))

    def test_legacy_participant_rows_are_kept_out_of_revised_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            session = StudySession(Path(directory))
            session.path.write_text('{"participant":"P000","event":"start"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different study protocol"):
                session._rows("P000")
            self.assertEqual(session._rows("P001"), [])
            session._append({"participant": "P001", "event": "start"})
            self.assertEqual(session._rows("P001")[0]["study_version"], STUDY_VERSION)

    def test_feedback_neutral(self):
        forbidden_en = (
            "REALIGN",
            "REPICK",
            "CONTINUE",
            "ADVISED",
            "RECOMMEND",
            "ADD NOISE",
            "PROBABILITY OF FAILURE",
            "ORACLE",
            "CORRECT_ACTION",
        )
        forbidden_zh = (
            "重新标定",
            "重标定",
            "更换抓点",
            "重选抓点",
            "重选参数",
            "保持当前",
            "漂移原因",
            "建议",
            "推荐",
            "失败概率",
            "正确答案",
        )
        for scen, spec in SCENARIO_SPECS.items():
            en_texts = [spec["feedback"], spec["panel"]["notes"]]
            zh_texts = [spec["feedback_zh"], spec["panel"]["notes_zh"]]
            for vspec in VARIANT_SPECS[scen].values():
                en_texts.extend([vspec["feedback"], vspec["notes"]])
                zh_texts.extend([vspec["feedback_zh"], vspec["notes_zh"]])
            for text in en_texts:
                self.assertTrue(text.strip(), msg=f"empty EN text for {scen}")
                upper = text.upper()
                for token in forbidden_en:
                    self.assertNotIn(token, upper, msg=f"{scen} EN leaked {token!r}")
            for text in zh_texts:
                self.assertTrue(text.strip(), msg=f"empty ZH text for {scen}")
                for token in forbidden_zh:
                    self.assertNotIn(token, text, msg=f"{scen} ZH leaked {token!r}")
                for action in ACTIONS:
                    self.assertNotIn(action, text.upper(), msg=f"{scen} ZH leaked {action!r}")

    def test_item_allocation_is_crossed_with_each_order(self):
        def items(number, condition):
            result = {}
            for spec in assignment(f"P{number:03}"):
                if spec["scored"] and spec["condition"] == condition:
                    payload = public_round(spec)
                    result[spec["vignette_id"]] = (payload["scene"], payload["panel"])
            return result

        n_sequences = len(SEQUENCES)
        for start in range(0, 96, 2 * n_sequences):
            for order in range(n_sequences):
                a = start + order
                b = a + n_sequences
                self.assertEqual(items(a, "C1"), items(b, "C2"))
                self.assertEqual(items(a, "C2"), items(b, "C1"))
                self.assertEqual(items(a, "C1"), items(start, "C1"))
                self.assertEqual(items(a, "C2"), items(start, "C2"))

    def test_presentations_share_evidence_and_profiles_do_not_identify_scenario(self):
        for number in range(100):
            scored = [r for r in assignment(f"P{number:03}") if r["scored"]]
            for spec in scored:
                c1 = public_round({**spec, "condition": "C1"})
                c2 = public_round({**spec, "condition": "C2"})
                self.assertEqual(c1["scene"], c2["scene"])
                self.assertEqual(c1["panel"], c2["panel"])
                self.assertNotIn("notes", c1["panel"])
                self.assertNotIn("notes_zh", c1["panel"])
            for condition in CONDITIONS:
                profile_sets = [
                    {tuple(public_round(r)["panel"]["stage_pof"].values())
                     for r in scored if r["condition"] == condition and r["scenario"] == scenario}
                    for scenario in SCENARIOS
                ]
                self.assertEqual(profile_sets[0], profile_sets[1])
                self.assertEqual(profile_sets[0], profile_sets[2])
                self.assertEqual(len(profile_sets[0]), 2)

    def test_preview_maximum_agrees_on_three_of_six_in_either_presentation(self):
        for number in range(100):
            scored = [r for r in assignment(f"P{number:03}") if r["scored"]]
            for condition in CONDITIONS:
                matches = 0
                for spec in (r for r in scored if r["condition"] == condition):
                    panel = public_round(spec)["panel"]
                    scores = {**panel["cf"], "CONTINUE": 0.0}
                    action = max(scores, key=scores.__getitem__)
                    agrees = action == spec["correct_action"]
                    self.assertEqual(agrees, spec["delta_concordance"] == "concordant")
                    matches += int(agrees)
                self.assertEqual(matches, 3)

    def test_public_payload_no_key_and_pre_start_blinding(self):
        rounds = assignment("P000")
        for spec in rounds:
            # Pre-start (ready) payload must withhold all stimulus/feedback/height/panel content.
            ready_payload = public_round(spec, started=False)
            _assert_no_leakage(self, ready_payload)
            self.assertFalse(ready_payload["started"])
            self.assertEqual(ready_payload["round_index"], spec["round"])
            self.assertEqual(ready_payload["total_rounds"], 14)
            self.assertEqual(ready_payload["is_practice"], spec["practice"])
            self.assertEqual(ready_payload["condition"], spec["condition"])
            self.assertIn("time_limit_s", ready_payload)
            self.assertIn("awaiting_block_rating", ready_payload)
            for key in PRE_START_WITHHELD_KEYS:
                self.assertNotIn(key, ready_payload, msg=f"Pre-start leaked {key!r}")

            # Started (active) payload reveals opaque stimulus URL, variant-accurate height/feedback, and the shared panel.
            payload = public_round(spec, started=True)
            _assert_no_leakage(self, payload)
            self.assertTrue(payload["started"])
            self.assertEqual(payload["stimulus_url"], spec["stimulus_url"])
            self.assertEqual(payload["scene"]["stimulus_url"], spec["stimulus_url"])
            self.assertEqual(payload["scene"]["displayed_height_mm"], spec["displayed_height_mm"])
            self.assertRegex(payload["stimulus_url"], r"^/api/stimulus/[0-9a-f]{12}\.png$")
            self.assertIn("feedback", payload["scene"])
            self.assertIn("feedback_zh", payload["scene"])
            panel = payload["panel"]
            self.assertEqual(panel["height_mm"], spec["displayed_height_mm"])
            self.assertEqual(panel["band_mm"], [70, 82])
            self.assertEqual(panel["cf"], {"REALIGN": panel["realign_delta"], "REPICK": panel["repick_delta"]})



class SessionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.sess = StudySession(self.dir)
        self.specs = assignment("P000")

    def tearDown(self):
        self.tmp.cleanup()

    def _start(self, idx=0, rid="req-start-1", ui_lang=None):
        spec = self.specs[idx]
        req = {
            "participant": "P000",
            "action": "start",
            "round": spec["round"],
            "request_id": rid,
        }
        if ui_lang is not None:
            req["ui_lang"] = ui_lang
        return self.sess.advance(req)

    def test_practice_advances_without_rating(self):
        st = self._start(0)
        self.assertEqual(st["state"], "active")
        self.assertEqual(st["stimulus_url"], stimulus_url_for_vignette("P1"))
        _assert_no_leakage(self, st)
        spec = self.specs[0]
        st = self.sess.advance({
            "participant": "P000",
            "action": "choose",
            "round": spec["round"],
            "choice": spec["correct_action"],
            "confidence": 70,
            "request_id": "req-choose-1",
        })
        self.assertEqual(st["state"], "ready")
        self.assertFalse(st["started"])
        self.assertEqual(st["round"], 2)
        self.assertEqual(st["n_completed"], 1)
        for key in PRE_START_WITHHELD_KEYS:
            self.assertNotIn(key, st, msg=f"Ready status leaked {key!r}")
        _assert_no_leakage(self, st)
        self.assertIsNotNone(st["last_round_summary"])
        self.assertTrue(st["last_round_summary"]["recorded"])
        self.assertEqual(st["last_round_summary"]["round"], 1)
        self.assertNotIn("choice_correct", st["last_round_summary"])
        self.assertNotIn("correct_action", st)

        # Rating is rejected outside block_rating state.
        with self.assertRaises(ValueError):
            self.sess.advance({
                "participant": "P000",
                "action": "rate",
                "block_index": 0,
                "condition": "C1",
                "tlx": TLX_SAMPLE,
                "trust": 60,
                "request_id": "req-rate-early",
            })

        rows = [json.loads(line) for line in (self.dir / "hri_study.jsonl").read_text(encoding="utf-8").splitlines()]
        choice = [r for r in rows if r["event"] == "choice"][0]
        self.assertTrue(choice["choice_correct"])
        self.assertTrue(choice["final_success"])
        self.assertEqual(choice["ui_lang"], DEFAULT_UI_LANG)
        self.assertLessEqual(choice["latency_sec"], 90.0)

    def test_full_14_round_block_rating_flow(self):
        langs = ["zh", "en"]
        block_ratings_seen = 0
        for idx, spec in enumerate(self.specs):
            lang = langs[idx % 2]
            st = self._start(idx, rid=f"req-s-{idx:02d}", ui_lang=lang)
            self.assertEqual(st["state"], "active")
            self.assertEqual(st["round"], spec["round"])
            self.assertEqual(st["stimulus_url"], spec["stimulus_url"])

            st = self.sess.advance({
                "participant": "P000",
                "action": "choose",
                "round": spec["round"],
                "choice": spec["correct_action"],
                "confidence": 75,
                "ui_lang": lang,
                "request_id": f"req-c-{idx:02d}",
            })
            self.assertTrue(st["last_round_summary"]["recorded"])
            self.assertEqual(st["last_round_summary"]["round"], spec["round"])

            if spec["block_end"]:
                self.assertEqual(st["state"], "block_rating")
                br = st["block_rating"]
                self.assertIsNotNone(br)
                self.assertEqual(br["block_index"], spec["block"])
                self.assertEqual(br["condition"], spec["condition"])
                self.assertEqual(len(br["rounds"]), 3)

                # Cannot advance to next round or post while block rating is pending.
                if idx + 1 < len(self.specs):
                    with self.assertRaises(ValueError):
                        self.sess.advance({
                            "participant": "P000",
                            "action": "start",
                            "round": self.specs[idx + 1]["round"],
                            "request_id": f"req-skip-{idx:02d}",
                        })
                else:
                    with self.assertRaises(ValueError):
                        self.sess.advance({
                            "participant": "P000",
                            "action": "post",
                            "jian": [5] * 12,
                            "manipulation": "x",
                            "debrief_ack": True,
                            "request_id": "req-post-before-last-rate",
                        })

                # Wrong block_index or condition rejected.
                with self.assertRaises(ValueError):
                    self.sess.advance({
                        "participant": "P000",
                        "action": "rate",
                        "block_index": spec["block"] + 1,
                        "condition": spec["condition"],
                        "tlx": TLX_SAMPLE,
                        "trust": 65,
                        "request_id": f"req-badblk-{idx:02d}",
                    })
                wrong_cond = "C2" if spec["condition"] == "C1" else "C1"
                with self.assertRaises(ValueError):
                    self.sess.advance({
                        "participant": "P000",
                        "action": "rate",
                        "block_index": spec["block"],
                        "condition": wrong_cond,
                        "tlx": TLX_SAMPLE,
                        "trust": 65,
                        "request_id": f"req-badcond-{idx:02d}",
                    })

                st = self.sess.advance({
                    "participant": "P000",
                    "action": "rate",
                    "block_index": spec["block"],
                    "condition": spec["condition"],
                    "tlx": TLX_SAMPLE,
                    "trust": 68,
                    "ui_lang": lang,
                    "request_id": f"req-r-{idx:02d}",
                })
                block_ratings_seen += 1
                self.assertEqual(st["n_blocks_rated"], block_ratings_seen)
                if idx + 1 < len(self.specs):
                    self.assertEqual(st["state"], "ready")
                    self.assertEqual(st["round"], self.specs[idx + 1]["round"])
                else:
                    self.assertEqual(st["state"], "complete")
                    self.assertFalse(st["post_done"])
            else:
                self.assertEqual(st["state"], "ready")
                self.assertEqual(st["round"], self.specs[idx + 1]["round"])

        self.assertEqual(block_ratings_seen, 4)

        # Post accepts 1-7 Likert Jian scores and logs ui_lang.
        st = self.sess.advance({
            "participant": "P000",
            "action": "post",
            "jian": [5] * 12,
            "manipulation": "注意到了信念视图",
            "debrief_ack": True,
            "ui_lang": "zh",
            "request_id": "req-post-final",
        })
        self.assertEqual(st["state"], "complete")
        self.assertTrue(st["post_done"])
        self.assertEqual(st["n_completed"], 14)
        self.assertEqual(st["n_blocks_rated"], 4)

        rows = [json.loads(line) for line in (self.dir / "hri_study.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sum(r["event"] == "start" for r in rows), 14)
        self.assertEqual(sum(r["event"] == "choice" for r in rows), 14)
        self.assertEqual(sum(r["event"] == "block_rating" for r in rows), 4)
        self.assertEqual(sum(r["event"] == "post" for r in rows), 1)
        self.assertTrue(all(r.get("ui_lang") in ("zh", "en") for r in rows))

    def test_ui_lang_validation(self):
        for bad in ("fr", "", "ZH", "EN", 123, True):
            with self.assertRaises(ValueError):
                self.sess.advance({
                    "participant": "P000",
                    "action": "start",
                    "round": 1,
                    "ui_lang": bad,
                    "request_id": "req-bad-lang",
                })

    def test_round_mismatch_rejected(self):
        self._start()
        with self.assertRaises(ValueError):
            self.sess.advance({
                "participant": "P000",
                "action": "choose",
                "round": 99,
                "choice": "REALIGN",
                "confidence": 50,
                "request_id": "req-bad-round",
            })

    def test_duplicate_request_id_ignored(self):
        self._start()
        spec = self.specs[0]
        n0 = len((self.dir / "hri_study.jsonl").read_text(encoding="utf-8").splitlines())
        self.sess.advance({
            "participant": "P000",
            "action": "choose",
            "round": spec["round"],
            "choice": "REALIGN",
            "confidence": 50,
            "request_id": "req-dup-1",
        })
        n1 = len((self.dir / "hri_study.jsonl").read_text(encoding="utf-8").splitlines())
        self.sess.advance({
            "participant": "P000",
            "action": "choose",
            "round": spec["round"],
            "choice": "REPICK",
            "confidence": 50,
            "request_id": "req-dup-1",
        })
        n2 = len((self.dir / "hri_study.jsonl").read_text(encoding="utf-8").splitlines())
        self.assertEqual(n1, n2)
        self.assertGreater(n1, n0)

    def test_timeout_transitions_on_non_block_end_and_block_end(self):
        # Round 1 (practice, non-block-end): timeout advances directly to Round 2 ready.
        self._start(0, rid="req-s-to-0")
        st = self.sess.advance({
            "participant": "P000",
            "action": "timeout",
            "round": 1,
            "ui_lang": "en",
            "request_id": "req-timeout-1",
        })
        self.assertEqual(st["state"], "ready")
        self.assertEqual(st["round"], 2)
        self.assertTrue(st["last_round_summary"]["timed_out"])
        self.assertTrue(st["last_round_summary"]["recorded"])

        # Drive rounds 2..4 normally, then timeout on round 5 (block 0 end) -> block_rating.
        for idx in (1, 2, 3):
            spec = self.specs[idx]
            self._start(idx, rid=f"req-s-to-{idx}")
            self.sess.advance({
                "participant": "P000",
                "action": "choose",
                "round": spec["round"],
                "choice": spec["correct_action"],
                "confidence": 60,
                "request_id": f"req-c-to-{idx}",
            })
        self._start(4, rid="req-s-to-4")
        st = self.sess.advance({
            "participant": "P000",
            "action": "timeout",
            "round": 5,
            "ui_lang": "zh",
            "request_id": "req-timeout-5",
        })
        self.assertEqual(st["state"], "block_rating")
        self.assertEqual(st["block_rating"]["block_index"], 0)
        self.assertTrue(st["last_round_summary"]["timed_out"])

    def test_choose_before_start_rejected(self):
        spec = self.specs[0]
        with self.assertRaises(ValueError):
            self.sess.advance({
                "participant": "P000",
                "action": "choose",
                "round": spec["round"],
                "choice": "REALIGN",
                "confidence": 50,
                "request_id": "req-nostart",
            })

    def test_invalid_confidence_rejected(self):
        self._start()
        spec = self.specs[0]
        with self.assertRaises(ValueError):
            self.sess.advance({
                "participant": "P000",
                "action": "choose",
                "round": spec["round"],
                "choice": "REALIGN",
                "confidence": 150,
                "request_id": "req-badconf",
            })

    def test_post_only_after_all_rounds(self):
        with self.assertRaises(ValueError):
            self.sess.advance({
                "participant": "P000",
                "action": "post",
                "jian": [50] * 12,
                "manipulation": "x",
                "debrief_ack": True,
                "request_id": "req-post-early",
            })

    def test_status_never_leaks_key(self):
        st = self.sess.status("P000")
        _assert_no_leakage(self, st)
        self.assertEqual(st["n_rounds"], 14)
        self.assertEqual(st["n_scored"], 12)
        self.assertEqual(st["n_practice"], 2)

    def test_separated_initial_and_final_choice_telemetry(self):
        # Round 1 is S1 (oracle = REALIGN): click wrong first (REPICK), then switch to right (REALIGN).
        spec0 = self.specs[0]
        self.assertEqual(spec0["scenario"], "S1")
        self.assertEqual(spec0["correct_action"], "REALIGN")
        self._start(0, rid="req-sep-s0")
        self.sess.advance({
            "participant": "P000",
            "action": "choose",
            "round": spec0["round"],
            "initial_choice": "REPICK",
            "first_choice": "REPICK",
            "final_choice": "REALIGN",
            "choice": "REALIGN",
            "initial_decision_time_s": 2.35,
            "submit_time_s": 6.80,
            "choice_changes": 1,
            "choice_history": [
                {"action": "REPICK", "elapsed_s": 2.35},
                {"action": "REALIGN", "elapsed_s": 5.40},
            ],
            "confidence": 82,
            "request_id": "req-sep-c0",
        })

        # Round 2 is S3 (oracle = CONTINUE): click right first (CONTINUE), then switch to wrong (REALIGN).
        spec1 = self.specs[1]
        self.assertEqual(spec1["scenario"], "S3")
        self.assertEqual(spec1["correct_action"], "CONTINUE")
        self._start(1, rid="req-sep-s1")
        self.sess.advance({
            "participant": "P000",
            "action": "choose",
            "round": spec1["round"],
            "initial_choice": "CONTINUE",
            "final_choice": "REALIGN",
            "initial_decision_time_s": 3.10,
            "submit_time_s": 8.95,
            "choice_changes": 1,
            "choice_history": [
                {"action": "CONTINUE", "elapsed_s": 3.10},
                {"action": "REALIGN", "elapsed_s": 7.20},
            ],
            "confidence": 55,
            "request_id": "req-sep-c1",
        })

        # Round 3: toggle A -> B -> A (choice_changes == 2, initial_choice == final_choice).
        spec2 = self.specs[2]
        other = next(a for a in ACTIONS if a != spec2["correct_action"])
        self._start(2, rid="req-sep-s2")
        self.sess.advance({
            "participant": "P000",
            "action": "choose",
            "round": spec2["round"],
            "initial_choice": spec2["correct_action"],
            "final_choice": spec2["correct_action"],
            "initial_decision_time_s": 1.50,
            "submit_time_s": 9.25,
            "choice_changes": 2,
            "choice_history": [
                {"action": spec2["correct_action"], "elapsed_s": 1.50},
                {"action": other, "elapsed_s": 4.20},
                {"action": spec2["correct_action"], "elapsed_s": 7.90},
            ],
            "confidence": 90,
            "request_id": "req-sep-c2",
        })

        rows = [
            json.loads(line)
            for line in (self.dir / "hri_study.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        choices = [r for r in rows if r["event"] == "choice"]
        self.assertEqual(len(choices), 3)

        c0 = choices[0]
        self.assertEqual(c0["initial_choice"], "REPICK")
        self.assertEqual(c0["first_choice"], "REPICK")
        self.assertFalse(c0["initial_correct"])
        self.assertFalse(c0["correct"])
        self.assertFalse(c0["choice_correct"])
        self.assertEqual(c0["final_choice"], "REALIGN")
        self.assertTrue(c0["final_correct"])
        self.assertTrue(c0["final_success"])
        self.assertEqual(c0["initial_decision_time_s"], 2.35)
        self.assertEqual(c0["decision_time_s"], 2.35)
        self.assertEqual(c0["submit_time_s"], 6.80)
        self.assertLess(c0["initial_decision_time_s"], c0["submit_time_s"])
        self.assertGreaterEqual(c0["server_elapsed_s"], 0.0)
        self.assertEqual(c0["choice_changes"], 1)
        self.assertEqual(len(c0["choice_history"]), 2)
        self.assertEqual(c0["delta_concordance"], "concordant")

        c1 = choices[1]
        self.assertEqual(c1["initial_choice"], "CONTINUE")
        self.assertTrue(c1["initial_correct"])
        self.assertTrue(c1["correct"])
        self.assertEqual(c1["final_choice"], "REALIGN")
        self.assertFalse(c1["final_correct"])
        self.assertFalse(c1["final_success"])
        self.assertEqual(c1["choice_changes"], 1)

        c2 = choices[2]
        self.assertEqual(c2["initial_choice"], spec2["correct_action"])
        self.assertEqual(c2["final_choice"], spec2["correct_action"])
        self.assertEqual(c2["choice_changes"], 2)
        self.assertEqual(len(c2["choice_history"]), 3)
        self.assertIn(c2["delta_concordance"], DELTA_CONCORDANCE_VALUES)
        self.assertEqual(c2["delta_concordance"], spec2["delta_concordance"])

    def test_telemetry_validation_and_jitter_clamping(self):
        self._start(0, rid="req-val-s0")
        spec = self.specs[0]

        # initial_decision_time_s > submit_time_s + 0.25 rejected.
        with self.assertRaises(ValueError):
            self.sess.advance({
                "participant": "P000",
                "action": "choose",
                "round": spec["round"],
                "initial_choice": "REALIGN",
                "final_choice": "REALIGN",
                "initial_decision_time_s": 8.0,
                "submit_time_s": 5.0,
                "choice_changes": 0,
                "confidence": 60,
                "request_id": "req-val-badtime",
            })

        # Invalid initial_choice rejected.
        with self.assertRaises(ValueError):
            self.sess.advance({
                "participant": "P000",
                "action": "choose",
                "round": spec["round"],
                "initial_choice": "BOGUS",
                "final_choice": "REALIGN",
                "confidence": 60,
                "request_id": "req-val-badinit",
            })

        # Negative choice_changes rejected.
        with self.assertRaises(ValueError):
            self.sess.advance({
                "participant": "P000",
                "action": "choose",
                "round": spec["round"],
                "initial_choice": "REALIGN",
                "final_choice": "REALIGN",
                "choice_changes": -1,
                "confidence": 60,
                "request_id": "req-val-negchg",
            })

        # initial_choice != final_choice with choice_changes == 0 rejected.
        with self.assertRaises(ValueError):
            self.sess.advance({
                "participant": "P000",
                "action": "choose",
                "round": spec["round"],
                "initial_choice": "REPICK",
                "final_choice": "REALIGN",
                "choice_changes": 0,
                "confidence": 60,
                "request_id": "req-val-zerochg",
            })

        # Tiny clock jitter (<= 0.25 s) is accepted and clamped cleanly so initial <= submit.
        self.sess.advance({
            "participant": "P000",
            "action": "choose",
            "round": spec["round"],
            "initial_choice": "REALIGN",
            "final_choice": "REALIGN",
            "initial_decision_time_s": 5.10,
            "submit_time_s": 5.00,
            "choice_changes": 0,
            "confidence": 70,
            "request_id": "req-val-jitter",
        })
        rows = [
            json.loads(line)
            for line in (self.dir / "hri_study.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        choice = [r for r in rows if r["event"] == "choice"][0]
        self.assertLessEqual(choice["initial_decision_time_s"], choice["submit_time_s"])
        self.assertEqual(choice["initial_decision_time_s"], 5.0)
        self.assertEqual(choice["submit_time_s"], 5.0)


class ServerStaticTest(unittest.TestCase):
    def test_opaque_stimulus_route_blocks_direct_stimuli_and_validates_payload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            log_dir = root / "logs"
            web_dir = root / "web"
            stim_dir = web_dir / "stimuli"
            stim_dir.mkdir(parents=True)
            for vid in ("P1", "S1_v0", "S1_v1"):
                (stim_dir / f"{vid}.png").write_bytes(MINIMAL_PNG)

            server.Handler.session = StudySession(log_dir)
            httpd = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                lambda *a, **k: server.Handler(*a, directory=str(web_dir), **k),
            )
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                # 1. Valid opaque route returns 200 PNG with private caching.
                opaque_url = stimulus_url_for_vignette("S1_v1")
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{opaque_url}") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get_content_type(), "image/png")
                    self.assertIn("private", resp.headers.get("Cache-Control", ""))
                    self.assertEqual(resp.read(), MINIMAL_PNG)

                # 2. Unknown opaque token returns 404.
                with self.assertRaises(urllib.error.HTTPError) as ctx_unknown:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stimulus/000000000000.png")
                self.assertEqual(ctx_unknown.exception.code, 404)
                ctx_unknown.exception.close()

                # 3. Direct, URL-encoded, and dot-segment /stimuli/* paths are strictly blocked (404).
                blocked_paths = (
                    "/stimuli/S1_v1.png",
                    "/stimuli/S1_v0.png",
                    "/stimuli/P1.png",
                    "/stimuli/manifest.json",
                    "/stimuli/",
                    "/stimuli",
                    "/%73timuli/S1_v1.png",
                    "/%73timuli/manifest.json",
                    "/%53timuli/S1_v1.png",
                    "/./stimuli/S1_v1.png",
                    "/stimuli%2fS1_v1.png",
                    "/foo/../stimuli/S1_v1.png",
                )
                for blocked in blocked_paths:
                    with self.assertRaises(urllib.error.HTTPError, msg=blocked) as ctx_blk:
                        urllib.request.urlopen(f"http://127.0.0.1:{port}{blocked}")
                    self.assertEqual(ctx_blk.exception.code, 404, msg=blocked)
                    ctx_blk.exception.close()

                # 4. Pre-start /api/status hides stimulus/feedback/height/panel; /api/start reveals them cleanly.
                req_status = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/status",
                    data=json.dumps({"participant": "P000"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_status) as resp:
                    self.assertEqual(resp.status, 200)
                    st_ready = json.loads(resp.read().decode("utf-8"))
                _assert_no_leakage(self, st_ready)
                self.assertEqual(st_ready["state"], "ready")
                self.assertFalse(st_ready["started"])
                for key in PRE_START_WITHHELD_KEYS:
                    self.assertNotIn(key, st_ready, msg=f"Pre-start /api/status leaked {key!r}")

                req_start = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/start",
                    data=json.dumps(
                        {"participant": "P000", "round": 1, "ui_lang": "zh", "request_id": "req-leak-1"}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_start) as resp:
                    self.assertEqual(resp.status, 200)
                    st_active = json.loads(resp.read().decode("utf-8"))
                _assert_no_leakage(self, st_active)
                self.assertEqual(st_active["state"], "active")
                self.assertTrue(st_active["started"])
                self.assertRegex(st_active["stimulus_url"], r"^/api/stimulus/[0-9a-f]{12}\.png$")

                # 5. Invalid ui_lang still returns HTTP 400.
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/start",
                    data=json.dumps({
                        "participant": "P000",
                        "round": 1,
                        "ui_lang": "invalid",
                        "request_id": "req-http-badlang",
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req)
                self.assertEqual(ctx.exception.code, 400)
                ctx.exception.close()
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
