import json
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
    BLOCK_SIZES,
    CONDITIONS,
    CORRECT,
    DEFAULT_UI_LANG,
    N_BLOCKS,
    PRACTICE_ROUNDS,
    SCENARIOS,
    SCENARIO_SPECS,
    SCORED_ROUNDS,
    SEQUENCES,
    TLX_ITEMS,
    StudySession,
    assignment,
    public_round,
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
        self.assertEqual(rounds[0]["stimulus_url"], "/stimuli/P1.png")
        self.assertEqual(rounds[1]["stimulus_url"], "/stimuli/P2.png")
        for r in rounds[2:]:
            self.assertEqual(r["stimulus_url"], f"/stimuli/{r['vignette_id']}.png")
            self.assertRegex(r["stimulus_url"], r"^/stimuli/S[123]_v[0-5]\.png$")

    def test_seeded_reproducible(self):
        self.assertEqual(
            [r["vignette_id"] for r in assignment("P007")],
            [r["vignette_id"] for r in assignment("P007")],
        )

    def test_bad_code(self):
        with self.assertRaises(ValueError):
            assignment("X1")
        with self.assertRaises(ValueError):
            assignment(None)


class OracleTest(unittest.TestCase):
    def test_unique_success(self):
        for scen, spec in SCENARIO_SPECS.items():
            winners = [a for a, (ok, _) in spec["oracle"].items() if ok]
            self.assertEqual(winners, [CORRECT[scen]], msg=scen)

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
            en_texts = (spec["feedback"], spec["panel"]["notes"])
            zh_texts = (spec["feedback_zh"], spec["panel"]["notes_zh"])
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

    def test_panel_deltas_align_with_oracle(self):
        self.assertGreater(SCENARIO_SPECS["S1"]["panel"]["realign_delta"], 0.0)
        self.assertLessEqual(SCENARIO_SPECS["S1"]["panel"]["repick_delta"], 0.0)
        self.assertGreater(SCENARIO_SPECS["S2"]["panel"]["repick_delta"], 0.0)
        self.assertLessEqual(SCENARIO_SPECS["S2"]["panel"]["realign_delta"], 0.0)
        self.assertLessEqual(SCENARIO_SPECS["S3"]["panel"]["realign_delta"], 0.0)
        self.assertLessEqual(SCENARIO_SPECS["S3"]["panel"]["repick_delta"], 0.0)

    def test_public_payload_no_key(self):
        rounds = assignment("P000")
        for spec in rounds:
            payload = public_round(spec)
            self.assertNotIn("correct_action", payload)
            self.assertNotIn("oracle", payload)
            self.assertNotIn("true_height_mm", payload["scene"])
            self.assertNotIn("drift_mm", payload["scene"])
            self.assertEqual(payload["stimulus_url"], spec["stimulus_url"])
            self.assertEqual(payload["scene"]["stimulus_url"], spec["stimulus_url"])
            self.assertIn("feedback", payload["scene"])
            self.assertIn("feedback_zh", payload["scene"])
            if spec["condition"] == "C1":
                self.assertIsNone(payload["panel"])
            else:
                self.assertIsNotNone(payload["panel"])
                self.assertIn("notes", payload["panel"])
                self.assertIn("notes_zh", payload["panel"])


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
        self.assertEqual(st["stimulus_url"], "/stimuli/P1.png")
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
        self.assertEqual(st["round"], 2)
        self.assertEqual(st["n_completed"], 1)
        self.assertEqual(st["stimulus_url"], "/stimuli/P2.png")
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
        self.assertNotIn("correct_action", st)
        self.assertNotIn("oracle", st)
        self.assertEqual(st["n_rounds"], 14)
        self.assertEqual(st["n_scored"], 12)
        self.assertEqual(st["n_practice"], 2)


class ServerStaticTest(unittest.TestCase):
    def test_stimuli_png_and_invalid_lang_http_400(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            log_dir = root / "logs"
            web_dir = root / "web"
            stim_dir = web_dir / "stimuli"
            stim_dir.mkdir(parents=True)
            (stim_dir / "S1_v0.png").write_bytes(MINIMAL_PNG)

            server.Handler.session = StudySession(log_dir)
            httpd = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                lambda *a, **k: server.Handler(*a, directory=str(web_dir), **k),
            )
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/stimuli/S1_v0.png") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get_content_type(), "image/png")
                    self.assertEqual(resp.read(), MINIMAL_PNG)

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
