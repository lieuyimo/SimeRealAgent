"""CLI utility for the unified 11/21-11/28 WebAR single-tube pilot experiment logs."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from webar_bbo import (  # noqa: E402
    BENCHMARK_TASKS,
    PhysicsSkillSimulator,
    PilotActionType,
    PilotFailedStage,
    PilotSourceBackend,
    PilotTrialRecord,
    StageName,
    append_pilot_trial,
    init_pilot_log_files,
    optimal_reference_params,
    read_pilot_trials_jsonl,
    render_pilot_latex_tables,
    summarize_pilot_trials,
)

DEFAULT_PILOT_DIR = ROOT / "experiments" / "pilot_1130"
DEFAULT_CSV_PATH = DEFAULT_PILOT_DIR / "pilot_trials.csv"
DEFAULT_JSONL_PATH = DEFAULT_PILOT_DIR / "pilot_trials.jsonl"


def _str_to_bool(raw: str) -> bool:
    norm = raw.strip().lower()
    if norm in {"true", "1", "yes", "y"}:
        return True
    if norm in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean true/false, got {raw!r}")


def cmd_init(args: argparse.Namespace) -> int:
    init_pilot_log_files(args.csv, args.jsonl, force=args.force)
    print(f"Initialized clean pilot logs:\n  - {args.csv}\n  - {args.jsonl}")
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    rec = PilotTrialRecord(
        trial_id=args.trial_id,
        date=args.date,
        source_backend=PilotSourceBackend(args.source_backend),
        tube_id=args.tube_id,
        target_slot=args.target_slot,
        grasp_height_mm=args.grasp_height_mm,
        failed_stage=PilotFailedStage(args.failed_stage),
        approach_ok=args.approach_ok,
        tube_slipped=args.tube_slipped,
        stable_insert=args.stable_insert,
        human_time_sec=args.human_time_sec,
        sim_count=args.sim_count,
        action_taken=PilotActionType(args.action_taken),
        true_height_mm=args.true_height_mm,
        system_est_height_mm=args.system_est_height_mm,
        raw_score=args.raw_score,
        trajectory_path=args.trajectory_path,
        notes=args.notes,
    )
    saved = append_pilot_trial(rec, args.csv, args.jsonl)
    print(json.dumps(saved.to_dict(), indent=2))
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    records = read_pilot_trials_jsonl(args.jsonl)
    sim_b = PilotSourceBackend(args.sim_backend)
    cam_b = PilotSourceBackend(args.camera_backend)
    summary = summarize_pilot_trials(records, sim_backend=sim_b, camera_backend=cam_b)
    print(json.dumps(summary.to_dict(), indent=2))
    if args.export_latex is not None:
        tex_snippet = render_pilot_latex_tables(
            records, sim_backend=sim_b, camera_backend=cam_b
        )
        args.export_latex.parent.mkdir(parents=True, exist_ok=True)
        args.export_latex.write_text(tex_snippet, encoding="utf-8")
        print(f"Exported LaTeX snippet to {args.export_latex}")
    return 0


def cmd_surrogate_check(args: argparse.Namespace) -> int:
    """Run an isolated python_surrogate 1D grasp_height sanity sweep (never touches pilot_trials.*)."""
    out_dir: Path = args.out_dir
    csv_path = out_dir / "surrogate_sanity_check.csv"
    jsonl_path = out_dir / "surrogate_sanity_check.jsonl"
    init_pilot_log_files(csv_path, jsonl_path, force=True)

    ctx = BENCHMARK_TASKS["standard_transfer"]
    base = optimal_reference_params(ctx)
    sim = PhysicsSkillSimulator(noise_std=0.0, seed=0)

    stage_map = {
        None: PilotFailedStage.NONE,
        StageName.GRASP: PilotFailedStage.GRASP,
        StageName.LIFT: PilotFailedStage.LIFT,
        StageName.TRANSPORT: PilotFailedStage.TRANSPORT,
        StageName.INSERT: PilotFailedStage.INSERT,
    }

    heights_mm = [25.0, 40.0, 55.0, 68.0, 75.0, 82.0, 95.0, 115.0, 130.0]
    for idx, h_mm in enumerate(heights_mm, start=1):
        cand = optimal_reference_params(ctx)
        cand.grasp_height = h_mm / 1000.0
        res = sim.evaluate(ctx, cand)
        failed = stage_map[res.failed_stage]
        rec = PilotTrialRecord(
            trial_id=f"surrogate_1d_{idx:03d}",
            date=str(date.today()),
            source_backend=PilotSourceBackend.PYTHON_SURROGATE,
            tube_id="surrogate_standard_24mm",
            target_slot="rack_B_slot_01",
            grasp_height_mm=h_mm,
            failed_stage=failed,
            approach_ok=(failed != PilotFailedStage.APPROACH and res.stage_margins["grasp"] > -0.35),
            tube_slipped=res.dropped,
            stable_insert=res.success,
            human_time_sec=0.0,
            sim_count=1,
            action_taken=PilotActionType.SWEEP,
            raw_score=round(res.objective, 4),
            notes=(
                "Surrogate reference check ONLY; fixed non-grasp_height params from reference="
                f"{round(base.grip_width * 1000, 1)}mm"
            ),
        )
        append_pilot_trial(rec, csv_path, jsonl_path)

    records = read_pilot_trials_jsonl(jsonl_path)
    summary = summarize_pilot_trials(records, sim_backend=PilotSourceBackend.PYTHON_SURROGATE)
    print(f"Wrote isolated surrogate sanity check to {csv_path} and {jsonl_path}")
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified logger CLI for the WebAR November single-tube pilot."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize clean empty CSV + JSONL pilot log files.")
    p_init.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH)
    p_init.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL_PATH)
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init)

    p_add = sub.add_parser("add", help="Append one validated pilot trial to CSV + JSONL logs.")
    p_add.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH)
    p_add.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL_PATH)
    p_add.add_argument("--trial-id", required=True)
    p_add.add_argument("--date", default=str(date.today()))
    p_add.add_argument(
        "--source-backend",
        required=True,
        choices=[e.value for e in PilotSourceBackend],
    )
    p_add.add_argument("--tube-id", required=True)
    p_add.add_argument("--target-slot", required=True)
    p_add.add_argument("--grasp-height-mm", type=float, default=None)
    p_add.add_argument(
        "--failed-stage",
        default="none",
        choices=[e.value for e in PilotFailedStage],
    )
    p_add.add_argument("--approach-ok", type=_str_to_bool, default=True)
    p_add.add_argument("--tube-slipped", type=_str_to_bool, default=False)
    p_add.add_argument("--stable-insert", type=_str_to_bool, default=True)
    p_add.add_argument("--human-time-sec", type=float, default=0.0)
    p_add.add_argument("--sim-count", type=int, default=1)
    p_add.add_argument(
        "--action-taken",
        default="initial",
        choices=[e.value for e in PilotActionType],
    )
    p_add.add_argument("--true-height-mm", type=float, default=None)
    p_add.add_argument("--system-est-height-mm", type=float, default=None)
    p_add.add_argument("--raw-score", type=float, default=None)
    p_add.add_argument("--trajectory-path", default=None)
    p_add.add_argument("--notes", default="")
    p_add.set_defaults(func=cmd_add)

    p_sum = sub.add_parser("summarize", help="Summarize logged trials and optionally export LaTeX.")
    p_sum.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL_PATH)
    p_sum.add_argument(
        "--sim-backend",
        default=PilotSourceBackend.AUTOBIO_SIM.value,
        choices=[
            PilotSourceBackend.AUTOBIO_SIM.value,
            PilotSourceBackend.PYTHON_SURROGATE.value,
        ],
    )
    p_sum.add_argument(
        "--camera-backend",
        default=PilotSourceBackend.CAMERA_OBLIQUE.value,
        choices=[
            PilotSourceBackend.CAMERA_OBLIQUE.value,
            PilotSourceBackend.AUTOBIO_CAMERA_BENCH.value,
        ],
    )
    p_sum.add_argument("--export-latex", type=Path, default=None)
    p_sum.set_defaults(func=cmd_summarize)

    p_sur = sub.add_parser(
        "surrogate-check",
        help="Run an isolated python_surrogate 1D check (never writes to pilot_trials.*).",
    )
    p_sur.add_argument("--out-dir", type=Path, default=DEFAULT_PILOT_DIR)
    p_sur.set_defaults(func=cmd_surrogate_check)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
