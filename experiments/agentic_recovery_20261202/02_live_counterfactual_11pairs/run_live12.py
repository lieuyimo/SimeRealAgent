#!/usr/bin/env python3
"""Live MuJoCo confirmation subset for the free-agent decisions.

Runs the same matched-observation pair generator on 11 held-out seeds that
contain the 10 rule-error cases plus two physical-failure controls. Both fault
causes and both actions are executed, so the resulting rows can be compared
with the recorded counterfactuals and the free-agent's chosen action.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path.home() / "Proj" / "VR-webAR"
TMP = Path("/tmp/webar_live12")
sys.path.insert(0, str(TMP / "scripts"))
sys.path.insert(0, str(REPO / "paper" / "revision_20261126" / "tools"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import eval_observation_matched_recovery as m  # noqa: E402

SEEDS = [424, 434, 437, 443, 447, 453, 456, 463, 466, 468, 469]
STRATA = {
    424: "near_tolerance", 434: "occluded", 437: "occluded", 443: "occluded",
    447: "near_tolerance", 453: "occluded", 456: "occluded", 463: "nominal",
    466: "occluded", 468: "occluded", 469: "occluded",
}
OUT = TMP


def main() -> None:
    strata = STRATA
    config = {
        "autobio_dir": str(m.BENCHMARK.DEFAULT_AUTOBIO_DIR),
        "stage_wm": str(m.BENCHMARK.DEFAULT_STAGE_WM),
        "llm_base_url": m.BENCHMARK.DEFAULT_LLM_BASE_URL,
        "llm_model": m.BENCHMARK.DEFAULT_LLM_MODEL,
        "llm_api_key_file": str(m.BENCHMARK.DEFAULT_LLM_KEY_FILE),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    design = {
        "cohort": "live_confirmation_subset",
        "seeds": SEEDS,
        "strata": {str(s): strata[s] for s in SEEDS},
        "budget": m.BUDGET,
        "note": "Live MuJoCo rerun of 11 pairs; selected 12-scene confirmation subset.",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT / "manifest.json").write_text(json.dumps(design, indent=2) + "\n")
    jobs = [(seed, strata[seed], config) for seed in SEEDS]
    out_path = OUT / "physical_pairs.jsonl"
    if out_path.exists():
        out_path.unlink()
    m.replay.write_jobs(m.simulate_pair, jobs, 6, out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
