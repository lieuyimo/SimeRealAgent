"""Automated audit for the unified v3 Springer Nature manuscript (Stages I-III)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_v3_review_evidence import analyze  # noqa: E402
from audit_draft_1130 import check_benchmark_table, check_latex_integrity  # noqa: E402
from pack_overleaf import collect_latex_sources  # noqa: E402


EXPECTED_V3_SOURCES: list[str] = [
    "main.tex",
    "references.bib",
    "README_SPRINGER_V3.md",
    "SPRINGER_TEMPLATE.sha256",
    "figures/fig1_webar_bbo_loop.tex",
    "figures/fig2_stage_credit_and_prior.tex",
    "figures/robocoin_replay.jpg",
    "figures/belief_web.png",
    "figures/belief_viser.png",
    "figures/fig1_world_model_stage_eval.pdf",
    "figures/fig2_vision_grounding_parallax.pdf",
    "figures/fig3_closed_loop_ood_comparison.pdf",
    "figures/fig4_hidden_drift_realign.pdf",
    "figures/fig5_stage_iii_semlang_compilation.pdf",
    "figures/fig6_stage_iii_spoken_conflict_verify.pdf",
    "figures/fig7_stage_iii_ood_physics_impact.pdf",
    "figures/cumulative_tube_recovery.pdf",
]


def _fmt_frac(row: dict[str, Any]) -> str:
    return f"{int(row['successes'])}/{int(row['count'])}"


def run_v3_audit(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify v3 LaTeX integrity, frozen Stage I table parity, Stage II/III metrics, and Overleaf ZIP."""
    v3_dir = repo_root / "paper" / "latex_v3"
    main_tex = v3_dir / "main.tex"
    errors: list[str] = []

    latex_errs, latex_info = check_latex_integrity(v3_dir)
    errors.extend(latex_errs)
    if latex_info.get("bib_key_count") != 35 or latex_info.get("cited_key_count") != 35:
        errors.append(
            f"Expected 35/35 BibTeX keys cited in v3, got bib={latex_info.get('bib_key_count')} cited={latex_info.get('cited_key_count')}"
        )

    main_text = main_tex.read_text(encoding="utf-8") if main_tex.is_file() else ""
    if "webar4070" in main_text:
        errors.append("Found internal host alias 'webar4070' in paper/latex_v3/main.tex")

    corrected_dir = repo_root / "experiments" / "remote_webar4070_v2"
    for bench in ("autobio_7d_bbo", "autobio_hard_7d_bbo", "autobio_exp_a"):
        summary_path = corrected_dir / f"{bench}_summary.json"
        if not summary_path.is_file():
            errors.append(f"Missing Stage I reference summary: {summary_path}")
            continue
        rows = json.loads(summary_path.read_text(encoding="utf-8"))["rows"]
        errors.extend(check_benchmark_table(main_text, bench, rows))

    collected: list[str] = []
    try:
        collected = [p.relative_to(v3_dir).as_posix() for p in collect_latex_sources(v3_dir)]
        missing_srcs = [s for s in EXPECTED_V3_SOURCES if s not in collected]
        if missing_srcs:
            errors.append(f"Missing expected v3 LaTeX sources: {missing_srcs}")
    except Exception as exc:
        errors.append(f"collect_latex_sources failed: {exc}")

    # Stage II & Stage III numerical parity against authoritative JSON summaries
    s2 = json.loads((repo_root / "experiments/stage_ii_virtual_space/report/stage_ii_stats.json").read_text(encoding="utf-8"))
    s3 = json.loads((repo_root / "experiments/stage_iii_agentic/report/stage_iii_stats.json").read_text(encoding="utf-8"))
    s3p = json.loads((repo_root / "experiments/stage_iii_agentic/report/stage_iii_paired_stats.json").read_text(encoding="utf-8"))

    wm_ood = s2["world_model_metrics"]["stage_wm"]["ood_test"]
    vis_ood = s2["vision_grounding_metrics"]["ood_test"]
    s2_aggs = s2["suite_aggregates"]
    s3_s1 = s3["suites"]["suite1_semlang"]["aggregates"]
    s3_s2 = s3["suites"]["suite2_spoken_conflict"]["aggregates"]
    s3_s3 = s3["suites"]["suite3_ood_impact"]["aggregates"]
    s3_pool = s3["pooled_54"]

    expected_tokens = [
        f"{wm_ood['joint_pof_auroc']:.4f}",
        f"{wm_ood['stage_pof_auroc']['transport']:.4f}",
        f"{wm_ood['stage_pof_auroc']['lift']:.4f}",
        f"{vis_ood['h_grasp_mae_mm']:.3f}",
        _fmt_frac(s2_aggs["pooled_24_calibrated"]["rule_stage_wm"]),
        _fmt_frac(s2_aggs["pooled_24_calibrated"]["rule"]),
        _fmt_frac(s2_aggs["eval_multiseed_ml6_hidden_drift_4way"]["diagnostic_stage_wm"]),
        f"{s2['llm_reliability_audit']['totals']['calls']}/{s2['llm_reliability_audit']['totals']['calls']}",
        _fmt_frac(s3_s1["qwen_semlang_wm"]),
        _fmt_frac(s3_s2["qwen_verified_wm"]),
        _fmt_frac(s3_s3["qwen_impact_wm"]),
        _fmt_frac(s3_pool["full_stage_iii_qwen"]),
        f"{s3_pool['full_stage_iii_qwen']['success_rate'] * 100.0:.1f}",
        _fmt_frac(s3_pool["matched_rule_or_nolang_wm"]),
        f"{s3_pool['matched_rule_or_nolang_wm']['success_rate'] * 100.0:.1f}",
        f"{s3p['suite3_ood_impact']['rule_stage_wm_h0']['mcnemar_exact_two_sided']:.4f}",
        f"{s3p['pooled']['matched_wm']['layout_sign_flip_two_sided']:.5f}",
        r"2.98\times 10^{-6}",
        r"1.16\times 10^{-10}",
        f"{s3_pool['full_stage_iii_qwen']['total_llm_calls']}/{s3_pool['full_stage_iii_qwen']['total_llm_calls']}",
        "315/315",
    ]
    missing_tokens = [tok for tok in expected_tokens if tok not in main_text]
    if missing_tokens:
        errors.append(f"v3 manuscript missing verified stat tokens: {missing_tokens}")

    cap_audit_path = repo_root / "experiments" / "cap_body_audit" / "cap_body_audit_summary.json"
    if cap_audit_path.is_file():
        ca = json.loads(cap_audit_path.read_text(encoding="utf-8"))
        s3z = ca["historical_zone_audit"]["stage_iii_agentic"]["main_agent_first_success_zones"]
        pa = ca["constrained_pilots"]["pilot_a_strict_body_only"]["aggregates"]
        pb = ca["constrained_pilots"]["pilot_b_cluttered_wet_sub105"]["aggregates"]
        cap_tokens = [
            r"\label{tab:cap_body_audit}",
            str(s3z["body_zone"]),
            str(s3z["cap_zone"]),
            str(s3z["cap_top_envelope"]),
            f"{pa['stage_i_rule']['compliant_successes']}/{pa['stage_i_rule']['count']}",
            f"{pa['stage_ii_rule_wm']['compliant_successes']}/{pa['stage_ii_rule_wm']['count']}",
            f"{pa['stage_i_rule']['cap_pad_contact_trials']}/{pa['stage_i_rule']['total_trials']}",
            f"{pa['stage_ii_rule_wm']['cap_pad_contact_trials']}/{pa['stage_ii_rule_wm']['total_trials']}",
            f"{pb['stage_i_rule']['compliant_successes']}/{pb['stage_i_rule']['count']}",
            f"{pb['stage_ii_rule_wm']['compliant_successes']}/{pb['stage_ii_rule_wm']['count']}",
            f"{pb['stage_i_rule']['cap_pad_contact_trials']}/{pb['stage_i_rule']['total_trials']}",
            f"{pb['stage_ii_rule_wm']['cap_pad_contact_trials']}/{pb['stage_ii_rule_wm']['total_trials']}",
        ]
        missing_cap = [tok for tok in cap_tokens if tok not in main_text]
        if missing_cap:
            errors.append(f"v3 manuscript missing cap-vs-body audit tokens: {missing_cap}")

    evidence = analyze(repo_root)
    geometry = evidence["geometry"]["stage_ii_ood"]
    pooled = evidence["stage_ii"]["pooled"]
    false_alarm = evidence["spoken_conflict_actions"]["2C_misdiagnosed_fp"]
    review_tokens = [
        f"{geometry['cylinder_input_mae_mm']:.3f}",
        f"{pooled['stage_wm_vs_rule']['layout_sign_flip_two_sided']:.5f}",
        f"{s3p['pooled']['matched_wm']['layout_sign_flip_two_sided']:.5f}",
        r"\label{fig:viser_walkthrough}",
        r"\label{app:external_details}",
        r"\label{app:temporal_details}",
        f"${false_alarm['first_feedback_override_layouts']}/{false_alarm['feedback_layouts']}$",
        f"realignment at some point in ${false_alarm['realigned_layouts']}/{false_alarm['layouts']}$",
        "$48/84$",
        "$512/512$",
    ]
    if "sn-mathphys-ay" not in main_text:
        errors.append("The review manuscript must use Springer author–year style")
    missing_review = [token for token in review_tokens if token not in main_text]
    if missing_review:
        errors.append(f"Missing editorial-review checks: {missing_review}")

    cumulative_path = repo_root / "experiments" / "cumulative_tube_recovery" / "summary.json"
    if not cumulative_path.is_file():
        errors.append(f"Missing cumulative tube-transfer summary: {cumulative_path}")
    else:
        cumulative = json.loads(cumulative_path.read_text(encoding="utf-8"))
        n_layouts = len(cumulative["env_seeds"])
        for key, label in (
            ("stage_i_gp", "Stage~I core"),
            ("stage_i_ii_vision_wm", "Stage~I+II"),
            ("stage_i_ii_iii_full", "Stage~I+II+III"),
        ):
            result = cumulative["aggregates"][key]
            expected_row = (
                f"{label} & ${result['success']}/{n_layouts}$ & "
                f"{result['mean_first_success_capped_at_b_plus_1']:.2f} & {result['llm_calls']} & "
                f"{result['llm_fallbacks']} & {result['mean_episode_wall_sec']:.1f}"
            )
            if expected_row not in main_text:
                errors.append(f"Cumulative ablation row differs from summary for {label}")

    matched_path = cumulative_path.parent / "editor_matched/summary.json"
    if not matched_path.is_file():
        errors.append(f"Missing five-arm matched summary: {matched_path}")
    else:
        matched = json.loads(matched_path.read_text(encoding="utf-8"))
        matched_costs = evidence["matched_rerun"]["arms"]
        for key, label in (
            ("stage_i_gp", "Planar click + search"),
            ("stage_i_ii_cylinder_wm", "Cylinder + WM"),
            ("stage_i_ii_vision_wm", "RGB + geometry + WM"),
            ("stage_i_ii_iii_compiled_no_impact", "Compiled, no Impact"),
            ("stage_i_ii_iii_full", "Compiled + Impact"),
        ):
            result = matched["aggregates"][key]
            time = matched_costs[key]["mean_wall_sec_including_logged_compile"]
            expected_row = (
                f"{label} & ${result['success']}/{len(matched['env_seeds'])}$ & "
                f"{result['mean_first_success_capped_at_b_plus_1']:.2f} & {result['llm_calls']} & "
                f"{result['llm_fallbacks']} & {time:.1f} & {matched_costs[key]['verified_incumbents']}"
            )
            if expected_row not in main_text:
                errors.append(f"Five-arm ablation row differs from ledger for {label}")
        for field in (str(matched["rollouts"]), str(evidence["matched_rerun"]["pre_impact_matched_trials"])):
            if field not in main_text:
                errors.append(f"Five-arm ablation count missing from manuscript: {field}")

    zip_path = repo_root / "dist" / "webar_bbo_v3_overleaf.zip"
    zip_names: list[str] = []
    if not zip_path.is_file():
        errors.append(f"Missing Overleaf v3 archive: {zip_path}")
    else:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                errors.append(f"Corrupt ZIP entry in {zip_path.name}: {bad_member}")
            zip_names = zf.namelist()
            if set(zip_names) != set(EXPECTED_V3_SOURCES):
                errors.append(
                    f"Overleaf ZIP mismatch: missing={sorted(set(EXPECTED_V3_SOURCES) - set(zip_names))}, extra={sorted(set(zip_names) - set(EXPECTED_V3_SOURCES))}"
                )
            stale = [name for name in collected if name in zip_names and zf.read(name) != (v3_dir / name).read_bytes()]
            if stale:
                errors.append(f"Overleaf ZIP has stale inputs: {stale}")

    return {
        "ok": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "summary": {
            "latex": latex_info,
            "collected_sources": collected,
            "zip_member_count": len(zip_names),
            "checked_stat_tokens": len(expected_tokens) + len(review_tokens),
        },
    }


def main() -> int:
    report = run_v3_audit(REPO_ROOT)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
