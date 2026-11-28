# Overleaf & Springer Nature *Virtual Reality* Submission Guide (v3: Unified Stage I + II + III)

Target journal: ***Virtual Reality*** (Springer Nature) — `sn-jnl`, `sn-mathphys-ay`.

The unified manuscript in `paper/latex_v3/` includes the Stage I–III evaluations, the cumulative tube-transfer ablation, and the two external optimizer evaluations. The original Stage I draft is archived in `paper/latex/`.

## Quick Overleaf Packaging

Run from the repository root to package `main.tex`, `references.bib`, the manuscript figures, and the template checksum manifest.

```bash
python3 scripts/pack_overleaf.py --latex-dir paper/latex_v3 --output dist/webar_bbo_v3_overleaf.zip
python3 scripts/pack_v3_review_supplement.py
PYTHONPATH=src python3 scripts/audit_v3_manuscript.py
unzip -t dist/webar_bbo_v3_overleaf.zip
```

The manuscript source is in `dist/webar_bbo_v3_overleaf.zip`. Attach `dist/webar_bbo_v3_review_supplement.zip` separately as Online Resource 1 (`ESM_1.zip` at submission). It includes trial logs, code, a checksum manifest, and the Viser evidence. See [REVIEW_SUPPLEMENT.md](REVIEW_SUPPLEMENT.md) for verification steps.

## Uploading to Overleaf

1. Obtain the [Springer Nature Journal Article Template](https://www.springernature.com/gp/authors/campaigns/latex-author-support), **version 3.1 (December 2024)**. The tested template archive has SHA-256 `812e76dcaa9c28dc1bff1fb6065d51729b67d4ea140552a05088317414a3ecae`.
2. Extract the manuscript ZIP. Copy the official `sn-article-template/sn-jnl.cls` and `sn-article-template/bst/sn-mathphys-ay.bst` beside `main.tex`. From that directory check the two files with `sha256sum -c SPRINGER_TEMPLATE.sha256`.
3. Upload the sources and verified template files to the Overleaf project. Select **pdfLaTeX** and set `main.tex` as the main document. For a local build, run the following commands in the extracted directory.

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Repeat the final pdfLaTeX pass if it asks to update cross-references.

Before submission, confirm the author list, affiliations, corresponding author details, funding, competing interests and CRediT roles. Confirm the role of the offline annotator and the institutional determination on ethics and consent. The draft retains placeholders for these author-supplied facts.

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

## Reproducing the cumulative tube-transfer ablation

Use `python3 scripts/analyze_v3_review_evidence.py` to recalculate the geometry, layout-block and cumulative-cost checks. The [five-arm comparison](../../experiments/cumulative_tube_recovery/editor_matched/README.md) supplies the main table's trial ledger, rendered frames and launch command. The [earlier three-arm archive](../../experiments/cumulative_tube_recovery/README.md) covers the same 12 layouts and budget and supplies the separate archival table.

## Reproducing optimizer transfer

See the [round-nut experiment](../../experiments/external_robosuite/README.md) for the headless simulator environment, six methods, ten paired seeds, per-run statistics, and 1,440 trial records. The comparison uses scripted guidance and reports optimizer transfer from Stage I.

The [thermal-cycler experiment](../../experiments/external_autobio_lid/README.md) covers six additional arm-reset seeds on a shared AutoBio fixture and includes 864 trial records. Both studies use 12 rollouts and up to two follow-up hints in each episode.

The [fresh temporal-belief evaluation](../../output/roadmap-20261125/temporal_closed_loop/README.md) records 2,304 trials across 32 held-out tube-transfer layouts. It includes the matched candidate protocol, recurrent and static comparisons, and the separate fixed-trace training analysis.

## Running the Stage III demonstration

From the repository root, run the Viser Studio with the project interpreter.

```bash
MUJOCO_GL=egl third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py --port 8080
```

Open the local Viser page, enter an operator ID and load a Stage III scenario. Click the tube or choose a grasp height. Compile a typed instruction to inspect the bounds and four trust weights. Run the closed loop to see each trial and its recovery decision, followed by playback of the first successful trial or the final attempt. Live Qwen requires the configured qwen38 service. The offline selector runs the rule or regex comparison. The episode records model fallbacks, both physical and world-model scene settings, decisions, trial parameters and results under `experiments/stage_iii_agentic/interactive_sessions/`.

The [supplemental screen recording](../../output/video/stage_iii_live_browser_review.mp4) shows live Viser browser excerpts for SemLang compilation and zero-query Impact. The [excerpt log](../../output/stage-iii-4070/viser_review_video_sessions.jsonl) identifies those two episodes. The [revised false-alarm session](../../output/stage-iii-4070/viser_conflict_unit_check.jsonl) records a scripted tube click, both Qwen decisions, the applied proposals, and the replay in a single session. It logs reprojection error in pixels and leaves the metric residual empty when no measurement is available.

For a live check, run the following commands sequentially from the project directory with the configured Qwen service. The revised false-alarm check used Python 3.12, MuJoCo 3.3.0, Viser 1.1.1 and mjviser 0.0.17.

```bash
MUJOCO_GL=egl third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py --stage-iii-smoke semlang
MUJOCO_GL=egl third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py --stage-iii-smoke conflict
MUJOCO_GL=egl third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py --stage-iii-smoke impact
```

Each command checks the local Viser HTTP entry point and runs one Studio episode. The JSON summary reports peak process memory, runtime errors, actual model use and transfer outcome. A scenario that never invokes its model path reports an unsuccessful smoke check. Events are written to `experiments/stage_iii_agentic/smoke_runs/interactive_sessions/`.
