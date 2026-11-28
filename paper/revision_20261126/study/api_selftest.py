"""End-to-end HTTP API test for the bilingual 14-round block-TLX study server."""
import json
import re
import shutil
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import server
from hri_study import TLX_ITEMS, StudySession, assignment, stimulus_url_for_vignette

FORBIDDEN_KEYS = {"scenario", "vignette_id", "delta_concordance", "correct_action", "oracle", "true_height_mm", "drift_mm"}
LEAK_RE = re.compile(r"\bS[123]\b|S[123]_v[0-5]|_v[0-5]|/stimuli/")


def assert_no_leakage(payload):
    def _walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                assert k not in FORBIDDEN_KEYS, f"Leaked key {k!r} in {payload}"
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(payload)
    raw = json.dumps(payload, ensure_ascii=False)
    assert LEAK_RE.search(raw) is None, f"Leaked token in payload: {raw}"

MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xff"
    b"\xff?\x00\x05\xfe\x02\xfeA\xe2&\x05\x00\x00\x00\x00IEND\xaeB`\x82"
)

tmp = Path(tempfile.mkdtemp())
log_dir = tmp / "logs"
web_dir = Path(__file__).resolve().parent / "web"
test_web_dir = tmp / "web_copy"
if (web_dir / "stimuli").is_dir() and any((web_dir / "stimuli").glob("*.png")):
    serve_dir = web_dir
else:
    (test_web_dir / "stimuli").mkdir(parents=True, exist_ok=True)
    for name in ("P1.png", "P2.png") + tuple(f"S{s}_v{v}.png" for s in (1, 2, 3) for v in range(6)):
        (test_web_dir / "stimuli" / name).write_bytes(MINIMAL_PNG)
    serve_dir = test_web_dir

server.Handler.session = StudySession(log_dir)
httpd = ThreadingHTTPServer(
    ("127.0.0.1", 0),
    lambda *a, **k: server.Handler(*a, directory=str(serve_dir), **k),
)
port = httpd.server_address[1]
threading.Thread(target=httpd.serve_forever, daemon=True).start()


def post(path, payload):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8")
        print("HTTP", err.code, path, payload, body)
        raise


try:
    pid = "P000"
    status = post("/api/status", {"participant": pid})
    assert_no_leakage(status)
    assert status["state"] == "ready" and status["started"] is False
    assert status["n_rounds"] == 14 and status["n_scored"] == 12 and status["n_practice"] == 2
    for hidden_key in ("stimulus_url", "scene", "feedback", "feedback_zh", "displayed_height_mm", "failure_stage", "pnp_px", "panel"):
        assert hidden_key not in status, f"Pre-start /api/status leaked {hidden_key!r}: {status}"

    # Direct, URL-encoded, and dot-segment /stimuli/* access must ALL return HTTP 404.
    for blocked in (
        "/stimuli/S1_v1.png",
        "/stimuli/manifest.json",
        "/%73timuli/S1_v1.png",
        "/%73timuli/manifest.json",
        "/./stimuli/S1_v1.png",
        "/stimuli%2fS1_v1.png",
    ):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}{blocked}")
            raise AssertionError(f"Expected HTTP 404 for {blocked}")
        except urllib.error.HTTPError as err:
            assert err.code == 404, (blocked, err.code)
            err.close()

    # Verify matched displayed-height counter-pairs & height-only ceiling <= 8/12 across all 4 sequences.
    for seq_idx in range(4):
        seq_scored = [r for r in assignment(f"P{seq_idx:03d}") if r["scored"]]
        by_h = {}
        for r in seq_scored:
            by_h.setdefault(float(r["displayed_height_mm"]), []).append(r["correct_action"])
        assert set(by_h.keys()) == {60.0, 76.0, 102.0}, (seq_idx, by_h)
        assert all(len(set(acts)) == 2 for acts in by_h.values()), (seq_idx, by_h)
        max_h_acc = sum(max(acts.count(a) for a in set(acts)) for acts in by_h.values())
        assert max_h_acc <= 8, (seq_idx, max_h_acc)

    # Reject invalid ui_lang with HTTP 400.
    bad_req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/start",
        data=json.dumps({
            "participant": pid,
            "round": 1,
            "ui_lang": "jp",
            "request_id": f"{pid}-badlang",
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urllib.request.urlopen(bad_req)
        raise AssertionError("Expected HTTP 400 for invalid ui_lang")
    except urllib.error.HTTPError as err:
        assert err.code == 400, err.code
        err.close()

    specs = assignment(pid)
    assert len(specs) == 14
    block_ratings = 0
    c2_concordant = 0
    c2_conflicting = 0
    for idx, spec in enumerate(specs):
        rnd = spec["round"]
        lang = "zh" if idx % 2 == 0 else "en"
        s = post("/api/start", {
            "participant": pid,
            "round": rnd,
            "ui_lang": lang,
            "request_id": f"{pid}-{rnd}-s",
        })
        assert s["state"] == "active", s
        assert_no_leakage(s)
        assert s["stimulus_url"] == spec["stimulus_url"], s
        assert re.fullmatch(r"/api/stimulus/[0-9a-f]{12}\.png", s["stimulus_url"]), s["stimulus_url"]
        assert s["scene"]["feedback"] and s["scene"]["feedback_zh"], s
        if spec["condition"] == "C2":
            assert s["panel"] is not None and s["panel"]["notes"] and s["panel"]["notes_zh"], s
            assert s["panel"]["cf"] == {
                "REALIGN": s["panel"]["realign_delta"],
                "REPICK": s["panel"]["repick_delta"],
            }, s["panel"]
            if spec["scored"]:
                if spec["delta_concordance"] == "concordant":
                    c2_concordant += 1
                else:
                    c2_conflicting += 1
        else:
            assert s["panel"] is None, s

        # Verify static PNG stimulus serves with image/png Content-Type.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{s['stimulus_url']}") as img_resp:
            assert img_resp.status == 200
            assert img_resp.headers.get_content_type() == "image/png"
            data = img_resp.read()
            assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 32

        # Exercise separated initial_choice vs final_choice on round 3 (first scored round).
        if rnd == 3:
            wrong_action = next(a for a in ("REALIGN", "REPICK", "CONTINUE") if a != spec["correct_action"])
            choose_payload = {
                "participant": pid,
                "round": rnd,
                "choice": spec["correct_action"],
                "final_choice": spec["correct_action"],
                "initial_choice": wrong_action,
                "first_choice": wrong_action,
                "initial_decision_time_s": 2.4,
                "submit_time_s": 6.1,
                "choice_changes": 1,
                "choice_history": [
                    {"action": wrong_action, "elapsed_s": 2.4},
                    {"action": spec["correct_action"], "elapsed_s": 5.0},
                ],
                "confidence": 70,
                "ui_lang": lang,
                "request_id": f"{pid}-{rnd}-c",
            }
        else:
            choose_payload = {
                "participant": pid,
                "round": rnd,
                "choice": spec["correct_action"],
                "final_choice": spec["correct_action"],
                "initial_choice": spec["correct_action"],
                "first_choice": spec["correct_action"],
                "initial_decision_time_s": 3.1,
                "submit_time_s": 4.5,
                "choice_changes": 0,
                "choice_history": [{"action": spec["correct_action"], "elapsed_s": 3.1}],
                "confidence": 70,
                "ui_lang": lang,
                "request_id": f"{pid}-{rnd}-c",
            }
        s = post("/api/choose", choose_payload)
        assert s["last_round_summary"] and s["last_round_summary"]["recorded"] is True, s
        assert "choice_correct" not in s["last_round_summary"]

        if spec["block_end"]:
            assert s["state"] == "block_rating", s
            br = s["block_rating"]
            assert br["block_index"] == spec["block"] and br["condition"] == spec["condition"], br
            s = post("/api/rate", {
                "participant": pid,
                "block_index": br["block_index"],
                "condition": br["condition"],
                "tlx": {k: 30 for k in TLX_ITEMS},
                "trust": 60,
                "ui_lang": lang,
                "request_id": f"{pid}-b{br['block_index']}-r",
            })
            block_ratings += 1
            if idx + 1 < len(specs):
                assert s["state"] == "ready", s
            else:
                assert s["state"] == "complete" and s["post_done"] is False, s
        else:
            assert s["state"] == "ready", s

    assert c2_concordant == 3 and c2_conflicting == 3, (c2_concordant, c2_conflicting)
    assert block_ratings == 4
    s = post("/api/post", {
        "participant": pid,
        "jian": [5] * 12,
        "manipulation": "saw belief panel / 看到信念视图",
        "debrief_ack": True,
        "ui_lang": "zh",
        "request_id": f"{pid}-post",
    })
    assert s["state"] == "complete" and s["post_done"] is True, s
    assert s["n_completed"] == 14 and s["n_blocks_rated"] == 4, s

    rows = [json.loads(line) for line in (log_dir / "hri_study.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(r["event"] == "block_rating" for r in rows) == 4
    assert all(r.get("ui_lang") in ("zh", "en") for r in rows)
    choices = [r for r in rows if r["event"] == "choice"]
    assert len(choices) == 14
    assert all(r.get("delta_concordance") in ("concordant", "conflicting") for r in choices)
    r3 = next(r for r in choices if r["round"] == 3)
    assert r3["initial_choice"] != r3["final_choice"]
    assert r3["first_choice"] == r3["initial_choice"]
    assert r3["initial_correct"] is False and r3["correct"] is False
    assert r3["final_correct"] is True and r3["final_success"] is True
    assert r3["choice_changes"] == 1 and len(r3["choice_history"]) == 2
    assert r3["initial_decision_time_s"] == 2.4 and r3["submit_time_s"] == 6.1
    assert r3["decision_time_s"] == 2.4 and r3["server_elapsed_s"] >= 0.0
    print(
        f"API OK: {s['n_completed']} rounds ({s['n_practice']} practice + {s['n_scored']} scored; "
        f"C2 3 concordant + 3 conflicting), {s['n_blocks_rated']} block ratings, "
        f"separated initial/final telemetry + bilingual + PNG verified; log {log_dir / 'hri_study.jsonl'}"
    )
finally:
    httpd.shutdown()
    httpd.server_close()
    shutil.rmtree(tmp, ignore_errors=True)
