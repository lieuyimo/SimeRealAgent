"""Drive the 14-round block-TLX study backend with four synthetic participants."""
import random
from pathlib import Path

from hri_study import ACTIONS, TLX_ITEMS, StudySession, assignment

out = Path("/tmp/webar_revision/study/selftest_logs")
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*.jsonl"):
    f.unlink()
sess = StudySession(out)
rng = random.Random(11)
tlx = {k: 30 for k in TLX_ITEMS}

for p in range(1, 5):
    pid = f"P{p:03d}"
    lang = "zh" if p <= 3 else "en"
    for spec in assignment(pid):
        sess.advance({
            "participant": pid,
            "action": "start",
            "round": spec["round"],
            "ui_lang": lang,
            "request_id": f"{pid}-{spec['round']}-s",
        })
        p_correct = 0.85 if spec["condition"] == "C2" else 0.55
        choice = (
            spec["correct_action"]
            if rng.random() < p_correct
            else rng.choice([a for a in ACTIONS if a != spec["correct_action"]])
        )
        st = sess.advance({
            "participant": pid,
            "action": "choose",
            "round": spec["round"],
            "choice": choice,
            "confidence": rng.randint(50, 95),
            "ui_lang": lang,
            "request_id": f"{pid}-{spec['round']}-c",
        })
        if spec["block_end"]:
            assert st["state"] == "block_rating", st
            sess.advance({
                "participant": pid,
                "action": "rate",
                "block_index": spec["block"],
                "condition": spec["condition"],
                "tlx": tlx,
                "trust": rng.randint(50, 85),
                "ui_lang": lang,
                "request_id": f"{pid}-b{spec['block']}-r",
            })
    st = sess.advance({
        "participant": pid,
        "action": "post",
        "jian": [5] * 12,
        "manipulation": "saw belief panel",
        "debrief_ack": True,
        "ui_lang": lang,
        "request_id": f"{pid}-post",
    })
    assert st["state"] == "complete" and st["post_done"] is True, st
    assert st["n_completed"] == 14 and st["n_blocks_rated"] == 4, st

print("wrote", out / "hri_study.jsonl")
print(sess.status("P001"))
