# Overleaf & Springer Nature *Virtual Reality* Submission Guide (v3: Unified Stage I + II + III)

Target journal: ***Virtual Reality*** (Springer Nature) — `sn-jnl`, `sn-mathphys-num`.

Note: The original Stage I draft in `paper/latex/` remains completely frozen and unmodified. All Stage II World-Model & Grounding extensions, Stage III Agentic results (`SemLang + Spoken Conflict Verify + OOD Impact`), and all 11 numbered figures are assembled cleanly in `paper/latex_v3/`.

## Quick Overleaf Packaging

Run from the repository root to package `main.tex`, `references.bib` (34 cited entries), and all figure assets (`figures/`):

```bash
python3 scripts/pack_overleaf.py --latex-dir paper/latex_v3 --output dist/webar_bbo_v3_overleaf.zip
PYTHONPATH=src python3 scripts/audit_v3_manuscript.py
unzip -t dist/webar_bbo_v3_overleaf.zip
```

Output archive: `dist/webar_bbo_v3_overleaf.zip`.

## Uploading to Overleaf

1. In Overleaf, create a new project from the official **Springer Nature Journal Article Template** (`sn-jnl`, providing `sn-jnl.cls` and `sn-mathphys-num.bst`).
2. Upload the contents of `dist/webar_bbo_v3_overleaf.zip` (`main.tex`, `references.bib`, and `figures/`).
3. Set Compiler to **pdfLaTeX** and Main document to `main.tex`, then click **Recompile**.

Notice before final submission: complete the placeholder `[To be completed ...]` items in the title block (`\author`, `\affil`) and the `Declarations` section (Funding, Competing interests, Ethics approval, Author contributions).

## Reproducing the Stage III paired analysis

```bash
python3 scripts/analyze_stage_iii_pairs.py
```

The [recorded analysis](../../experiments/stage_iii_agentic/report/stage_iii_paired_stats.json) uses the archived per-condition success outcomes, reports both directions of discordance, and aggregates within rack layouts for the sign-flip sensitivity check.

The additional-layout SemLang, Impact and second-model runs are listed in the [experiment record](../../output/roadmap-20261125/README.md). The matched model report uses the same six layouts, utterances and budget. It reports response times for the two inference deployments and keeps these exploratory conditions separate from the original benchmark.

```bash
results=output/roadmap-20261125
python3 scripts/analyze_stage_iii_pairs.py --model-comparison \
  "$results/suite1_new_layouts_b12/stage_iii_eval_summary.json" \
  "$results/suite1_smollm3_b12/stage_iii_eval_summary.json"
```

## Running the Stage III demonstration

From the repository root, run the Viser Studio with the project interpreter.

```bash
MUJOCO_GL=egl third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py --port 8080
```

Open the local Viser page, enter an operator ID and load a Stage III scenario. Click the tube or choose a grasp height. Compile a typed instruction to inspect the bounds and four trust weights. Run the closed loop to see each trial and its recovery decision, followed by playback of the first successful trial or the final attempt. Live Qwen requires the configured qwen38 service. The offline selector runs the rule or regex comparison. The episode records model fallbacks, both physical and world-model scene settings, decisions, trial parameters and results under `experiments/stage_iii_agentic/interactive_sessions/`.

The [supplemental screen recording](../../output/video/stage_iii_live_browser.mp4) shows browser actions, live Qwen decisions, and Viser playback from three episodes run in sequence on `webar4070`. Waiting periods are condensed in the edit. The [session log](../../output/stage-iii-4070/live_recording_sessions.jsonl) ties the recording to the trial results. The earlier [archived-case demonstration](../../output/video/stage_iii_demo.mp4) uses an offline Studio run and rerendered benchmark cases.

For a live check, run the following commands sequentially from the project directory on `webar4070`, using its existing AutoBio environment and configured Qwen service.

```bash
MUJOCO_GL=egl third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py --stage-iii-smoke semlang
MUJOCO_GL=egl third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py --stage-iii-smoke conflict
MUJOCO_GL=egl third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py --stage-iii-smoke impact
```

Each command checks the local Viser HTTP entry point and runs one Studio episode. The JSON summary reports peak process memory, runtime errors, actual model use and transfer outcome. A scenario that never invokes its model path reports an unsuccessful smoke check. Events are written to `experiments/stage_iii_agentic/smoke_runs/interactive_sessions/`.
