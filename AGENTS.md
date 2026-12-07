# Repository Guidelines

## Research and Implementation Reuse

- Before choosing a design or writing code for a requirement, check this repository and look for relevant papers, official implementations, public tasks, and datasets.
- Reuse an existing implementation that meets the acceptance criteria. If the gap is an interface, asset, or hardware difference, adapt only that part. Check the license and target compatibility before adopting external code.
- For proposed new work, record the closest prior work, what its available implementation covers, and the specific requirement it leaves unmet. Treat a paper without usable code as a method reference or baseline.

## Project Structure

- `src/webar_bbo/` contains the optimization protocol, simulators, world models, vision grounding, and Stage III agents. Put reusable logic here and keep command-line entry points in `scripts/`.
- `tests/` contains Python tests. `web/webar_pilot/` holds the browser UI, 3D Studio, and calibration assets. `schemas/` defines experiment and scene data formats.
- `experiments/` holds benchmark inputs, logs, and reports. Edit the unified manuscript in `paper/latex_v3/`. The Stage I manuscript in `paper/latex/` is a frozen reference.

## Local Development and Builds

Run these commands from the repository root.

- `PYTHONPATH=src python3 scripts/serve_webar_pilot.py --port 8081` serves the browser pilot and its API locally.
- `MUJOCO_GL=egl PYTHONPATH=src third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py --smoke` checks the Viser and MuJoCo integration. Use `--port 8080` to launch the interactive studio.
- `python3 scripts/pack_overleaf.py --latex-dir paper/latex_v3 --output dist/webar_bbo_v3_overleaf.zip` packages the unified manuscript for Overleaf. Run `PYTHONPATH=src python3 scripts/audit_v3_manuscript.py` to check manuscript and archive consistency.

## Experiment Host

- Run project experiments on the four-GPU host `user@100.64.0.8` by default. Use `ssh vr-webar-v100` from the configured workstation and run commands from `/home/user/Proj/VR-webAR` after sourcing `/home/user/.local/share/vr-webar/env.sh`.
- Use `$WEBAR_CPU_PYTHON` for the original AutoBio evaluator, `$WEBAR_WARP_PYTHON` for project GPU physics, `$WEBAR_ROBOSUITE_PYTHON` for round-nut assembly, and `$WEBAR_DEXBIO_PYTHON` from `$WEBAR_DEXBIO_ROOT` for the upstream DexBioLab baseline. Keep raw run outputs in `$WEBAR_RUNS_DIR` and record the revision, task seed and GPU assignment for reported experiments.

## Coding Style

Use four-space indentation in Python, `snake_case` for modules and functions, and `PascalCase` for classes. Follow the surrounding type annotations and keep core protocol and simulator imports compatible with the Python standard library. Use two-space indentation in the browser JavaScript and follow adjacent naming and formatting.

## Testing

Add regression cases to the relevant `unittest.TestCase` class in `tests/test_*.py`. Name test methods `test_<behavior>`. Run `PYTHONPATH=src python3 -m unittest discover -s tests -v` for the core suite. Repeat with `third_party/.venv_autobio/bin/python` when changing NumPy, MuJoCo, or Studio integration so dependency-gated tests run.

## Commits and Pull Requests

Follow the history with short, imperative subjects such as `feat(studio): add replay controls` or `docs(readme): clarify setup`. In the PR description, explain the change and list verification commands and results. Link related issues when available, include screenshots for visible Studio changes, and identify the source runs when updating experiment tables or manuscript claims.
