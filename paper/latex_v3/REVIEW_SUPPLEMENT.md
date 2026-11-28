# Review supplement

The archive preserves paths relative to the project root. After extraction, verify the contents and recompute the three main sets of comparisons with Python 3.10 or later. These commands use the standard library and archived rows. They do not call a model or rerun the simulator.

```bash
sha256sum -c SHA256SUMS
python3 scripts/analyze_v3_review_evidence.py > editorial_checks.json
python3 scripts/analyze_stage_iii_pairs.py > stage_iii_paired.json
```

`editorial_checks.json` reports Stage II layout-block comparisons, cylinder-input error, and cumulative trial costs and contact modes. It checks both the earlier three-arm archive and the five-arm rerun, including agreement on all pre-Impact trials. `stage_iii_paired.json` reports the Stage III suite-wise and pooled comparisons with the documented two-sided tests. The cumulative ledger stores the rendered click, compilation, each trial and its contact and recovery outcome. The archived experiment and the revised implementation are versioned separately. Simulator environments identify scene seeds. Optimization seeds specify the search within a scene. Both may recur across scenarios on one layout.

| Evidence | Path |
| --- | --- |
| Integrated tube-transfer benchmark and input frames | `experiments/cumulative_tube_recovery/` |
| Stage II datasets, checkpoints and condition summaries | `experiments/stage_ii_virtual_space/` |
| Stage III condition summaries and tests | `experiments/stage_iii_agentic/` |
| Stage I transfer, controlled recovery and diagnostic cases | `experiments/remote_webar4070_v2/`, `experiments/pilot_1130/`, `experiments/route_a_validation/` |
| Contact audit and Stage III extensions | `experiments/cap_body_audit/`, `output/roadmap-20261125/` |
| Stage I optimizer reuse and separate temporal evaluation | `experiments/external_robosuite/`, `experiments/external_autobio_lid/`, `output/roadmap-20261125/temporal_closed_loop/` |
| Corrected Viser false-alarm check | `output/stage-iii-4070/viser_conflict_unit_check.jsonl` |
| Viser browser excerpts and their event log | `output/video/stage_iii_live_browser_review.mp4`, `output/stage-iii-4070/viser_review_video_sessions.jsonl` |
| Separate Web Studio checks | `output/roadmap-20261125/web_belief.json`, `output/roadmap-20261125/hri_capture_qa/browser_result.json`, `output/roadmap-20261125/hri_capture_qa/hri_rehearsal.jsonl` |

The 45-second recording presents two Viser browser excerpts. The first displays compiler results and playback. The second displays an Impact decision based on failure evidence followed by playback of trial 3. The accompanying excerpt log gives actual episode and model timings. The revised false-alarm log is from a separate smoke test with live Qwen. Its three events record the preset, a scripted click through the Studio annotation handler, and the eight-trial episode. The episode tracks the 4.2 px image-space error, zero injected height drift, an unavailable metric residual, and the first successful placement at trial 6. The Web Studio checks use rendered scenes and an automated rehearsal. Studio code is under `scripts/` and `web/webar_pilot/`.

## Simulator and language service

The integrated run uses MuJoCo 3.3.0 and [AutoBio](https://github.com/autobio-bench/AutoBio). Check out AutoBio at `08504213356cbfe9a82bcd33a43cd282945a45df` under `third_party/AutoBio` to obtain its simulator source and assets. The archive includes both portable checkpoints, with hashes in the experiment summary, and all 800 RGB frames used by the 2,400 vision rows. The [five-arm protocol](experiments/cumulative_tube_recovery/editor_matched/README.md) gives the run command and the dependency and provenance file locations. Simulation entry points use `PYTHONPATH="$PWD/src"` and require Python 3.11 or later.

For a live-model rerun, make an OpenAI-compatible service available at `http://127.0.0.1:8001/v1` with model alias `qwen38`, or set the default `base_urls` and `model` arguments on `_QwenJsonClient` in `src/webar_bbo/stage_iii_agent.py` to match the service. Set `WEBAR_LLM_API_KEY` if required by the service. The archive identifies the original deployment by its served alias. Proposals and timings can vary across live runs. `SHA256SUMS` verifies the files as packaged for review. `matched-source.sha256` documents the source used in the original run, which used private addresses and local paths. Run the package integrity check before making local configuration edits.

Stage II rule and Stage III Suite 3 rule-only archives contain condition outcomes and first-success trials. Those historical controls lack complete per-trial traces. The later five-arm comparison includes all 720 trial records.

## RoboCOIN replay

The public [AI2 Alphabot 2 move-test-tube dataset](https://modelscope.cn/datasets/RoboCOIN/AI2_Alphabot_2_move_test_tube) is distributed by the RoboCOIN team under Apache License 2.0. The archive records the original clip and frame selections in `experiments/offline_video/robocoin_formal10/manifest.json` and provides the single-annotator click log and its derived summary. Download source clips from the publisher and cite Wu et al. (2025), arXiv:2511.17441. The paper figure adds annotation overlays to selected source frames. The external clips are available through the original distribution.
