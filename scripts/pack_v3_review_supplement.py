"""Build the review archive for the v3 manuscript from explicitly selected inputs."""

from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
CONTENT = (
    "experiments/remote_webar4070_v2/*_summary.json",
    "experiments/remote_webar4070_v2/*_trials.jsonl",
    "experiments/pilot_1130/sweep_1d_summary.json",
    "experiments/pilot_1130/oblique_camera_open_source.json",
    "experiments/pilot_1130/paired_recovery_2x2.json",
    "experiments/route_a_validation/diagnostic_v2_20261124/overlap80/summary.json",
    "experiments/route_a_validation/diagnostic_v2_20261124/overlap80/cases/*.json",
    "experiments/route_a_validation/diagnostic_v2_20261124/multilayout6/*.json",
    "experiments/route_a_validation/qwen38_matched_v1_20261123/summary.json",
    "experiments/offline_registration/check_stereo.py",
    "experiments/offline_registration/results.json",
    "experiments/offline_video/robocoin_formal10/manifest.json",
    "experiments/offline_video/robocoin_formal10/annotation_summary.json",
    "experiments/offline_video/robocoin_formal10/annotations_formal10.jsonl",
    "experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/manifest.json",
    "experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/*.jsonl",
    "experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/images/*.jpg",
    "experiments/stage_ii_virtual_space/eval*/stage_ii_eval_summary.json",
    "experiments/stage_ii_virtual_space/models/*_portable.*",
    "experiments/stage_ii_virtual_space/models/*_metrics.json",
    "experiments/stage_ii_virtual_space/report/stage_ii_stats.json",
    "experiments/stage_iii_agentic/suite*/stage_iii_eval_summary.json",
    "experiments/stage_iii_agentic/report/stage_iii*stats.json",
    "experiments/cap_body_audit/cap_body_audit_summary.json",
    "experiments/cumulative_tube_recovery/README.md",
    "experiments/cumulative_tube_recovery/episodes.jsonl",
    "experiments/cumulative_tube_recovery/summary.json",
    "experiments/cumulative_tube_recovery/frames/*.png",
    "experiments/external_robosuite/README.md",
    "experiments/external_robosuite/robosuite_bbo_*",
    "experiments/external_autobio_lid/README.md",
    "experiments/external_autobio_lid/autobio_lid_bbo_*",
    "experiments/external_autobio_lid/lid_smoke.json",
    "output/roadmap-20261125/body_only*/stage_iii_eval_summary.json",
    "output/roadmap-20261125/suite*/stage_iii_eval_summary.json",
    "output/roadmap-20261125/temporal_closed_loop/summary.json",
    "output/roadmap-20261125/temporal_closed_loop/layouts.jsonl",
    "output/roadmap-20261125/temporal_closed_loop/README.md",
    "output/roadmap-20261125/temporal_train/report.json",
    "output/stage-iii-4070/viser_conflict_unit_check.jsonl",
    "output/stage-iii-4070/viser_review_video_sessions.jsonl",
    "output/video/stage_iii_live_browser_review.mp4",
    "output/roadmap-20261125/web_belief.json",
    "output/roadmap-20261125/hri_capture_qa/browser_result.json",
    "output/roadmap-20261125/hri_capture_qa/hri_rehearsal.jsonl",
    "schemas/*.json",
    "src/webar_bbo/*.py",
    "scripts/analyze_stage_iii_pairs.py",
    "scripts/analyze_v3_review_evidence.py",
    "scripts/audit_cap_vs_body.py",
    "scripts/eval_cumulative_tube_recovery.py",
    "scripts/eval_stage_ii_closed_loop.py",
    "scripts/eval_stage_iii_agentic.py",
    "scripts/collect_virtual_space_dataset.py",
    "scripts/eval_robosuite_bbo.py",
    "scripts/eval_temporal_scene_closed_loop.py",
    "scripts/generate_stage_ii_report.py",
    "scripts/generate_stage_iii_report.py",
    "scripts/launch_viser_studio.py",
    "scripts/plot_cumulative_recovery.py",
    "scripts/prepare_robocoin_demo.py",
    "scripts/prepare_temporal_scene_dataset.py",
    "scripts/run_autobio_bbo_benchmark.py",
    "scripts/serve_webar_pilot.py",
    "scripts/summarize_robocoin_annotations.py",
    "scripts/train_vision_grounding.py",
    "scripts/train_world_model.py",
    "scripts/train_temporal_scene_model.py",
    "web/webar_pilot/*.html",
    "web/webar_pilot/*.js",
    "web/webar_pilot/*.mjs",
    "web/webar_pilot/*.css",
    "web/webar_pilot/*.svg",
    "web/webar_pilot/splat_runtime/package*.json",
)
ENDPOINT = re.compile(rb"(?<=://)100\.64\.\d{1,3}\.\d{1,3}(?=:)")
LOCAL_REPO = re.compile(rb"/home/[a-zA-Z0-9_.-]+/Proj/(?:My/)?VR-webAR/")


def main():
    members = {"README.md": ROOT / "paper/latex_v3/REVIEW_SUPPLEMENT.md"}
    for pattern in CONTENT:
        matches = list(ROOT.glob(pattern))
        if not matches:
            raise FileNotFoundError(pattern)
        members.update((path.relative_to(ROOT).as_posix(), path) for path in matches)
    rerun = ROOT / "experiments/cumulative_tube_recovery/editor_matched"
    if (rerun / "summary.json").is_file():
        for path in rerun.rglob("*"):
            if path.is_file():
                members[path.relative_to(ROOT).as_posix()] = path

    destination = ROOT / "dist/webar_bbo_v3_review_supplement.zip"
    destination.parent.mkdir(exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    checksums = []
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for name, path in sorted(members.items()):
            data = path.read_bytes()
            if path.suffix in {".json", ".jsonl", ".md", ".py", ".html", ".js", ".mjs"}:
                data = ENDPOINT.sub(b"127.0.0.1", LOCAL_REPO.sub(b"", data))
            checksums.append(f"{sha256(data).hexdigest()}  {name}\n")
            archive.writestr(name, data)
        archive.writestr("SHA256SUMS", "".join(checksums))
    temporary.replace(destination)
    print(f"{destination} ({len(members)} evidence files plus SHA256SUMS)")


if __name__ == "__main__":
    main()
