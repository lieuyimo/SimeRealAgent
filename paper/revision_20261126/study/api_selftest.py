"""End-to-end HTTP API test for the bilingual 14-round block-TLX study server."""
import json
import shutil
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import server
from hri_study import TLX_ITEMS, StudySession, assignment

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
    assert "correct_action" not in status and "oracle" not in status
    assert status["n_rounds"] == 14 and status["n_scored"] == 12 and status["n_practice"] == 2
    assert status["stimulus_url"] == "/stimuli/P1.png"
    assert status["scene"]["feedback"] and status["scene"]["feedback_zh"]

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
        assert "correct_action" not in s and "oracle" not in s
        assert s["stimulus_url"] == spec["stimulus_url"], s
        assert s["scene"]["feedback"] and s["scene"]["feedback_zh"], s
        if spec["condition"] == "C2":
            assert s["panel"] is not None and s["panel"]["notes"] and s["panel"]["notes_zh"], s
        else:
            assert s["panel"] is None, s

        # Verify static PNG stimulus serves with image/png Content-Type.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{s['stimulus_url']}") as img_resp:
            assert img_resp.status == 200
            assert img_resp.headers.get_content_type() == "image/png"
            data = img_resp.read()
            assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 32

        s = post("/api/choose", {
            "participant": pid,
            "round": rnd,
            "choice": spec["correct_action"],
            "confidence": 70,
            "ui_lang": lang,
            "request_id": f"{pid}-{rnd}-c",
        })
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
    print(
        f"API OK: {s['n_completed']} rounds ({s['n_practice']} practice + {s['n_scored']} scored), "
        f"{s['n_blocks_rated']} block ratings, bilingual + PNG verified; log {log_dir / 'hri_study.jsonl'}"
    )
finally:
    httpd.shutdown()
    httpd.server_close()
    shutil.rmtree(tmp, ignore_errors=True)
