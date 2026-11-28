"""Automated 11/30 Advisor First-Draft Audit: LaTeX integrity, frozen data integrity,
cross-document numerical parity, and WebAR browser prototype checks.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from webar_bbo.pilot_log import (  # noqa: E402
    PilotSourceBackend,
    read_pilot_trials_csv,
    read_pilot_trials_jsonl,
    summarize_pilot_trials,
)


def extract_command_args(text: str, command: str) -> list[str]:
    """Extract brace-balanced argument strings for all occurrences of ``command{...}``."""
    args: list[str] = []
    idx = 0
    needle = f"{command}{{"
    n = len(text)
    while idx < n:
        pos = text.find(needle, idx)
        if pos == -1:
            break
        start = pos + len(needle)
        depth = 1
        cur = start
        while cur < n and depth > 0:
            ch = text[cur]
            if ch == "\\" and cur + 1 < n and text[cur + 1] in ("{", "}", "\\"):
                cur += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            cur += 1
        if depth == 0:
            args.append(text[start : cur - 1])
        idx = cur
    return args


def strip_latex_math(text: str) -> str:
    """Remove TeX comments and math blocks/spans so non-math ``\\text{...}`` can be detected."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        # Strip unescaped % comments
        i = 0
        cut = len(line)
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                cut = i
                break
            i += 1
        cleaned_lines.append(line[:cut])
    body = "\n".join(cleaned_lines)
    # Mask LaTeX linebreaks \\ before masking escaped dollars \$, so \\$ keeps math-mode $.
    body = body.replace(r"\\", "__DBL_BACKSLASH__")
    body = body.replace(r"\$", "__ESCAPED_DOLLAR__")
    for env in ("equation", "equation*", "align", "align*", "gather", "gather*"):
        body = re.sub(
            rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}",
            " ",
            body,
            flags=re.DOTALL,
        )
    body = re.sub(r"\\\[.*?\\\]", " ", body, flags=re.DOTALL)
    body = re.sub(r"\\\(.*?\\\)", " ", body, flags=re.DOTALL)
    body = re.sub(r"\$\$.*?\$\$", " ", body, flags=re.DOTALL)
    body = re.sub(r"\$[^$\n]+\$", " ", body)
    return body


def find_unescaped_underscores_in_texttt(text: str) -> list[str]:
    bad: list[str] = []
    for arg in extract_command_args(text, r"\texttt"):
        # Strip valid escaped \_ pairs before checking remaining underscores
        scrubbed = arg.replace(r"\_", "")
        if "_" in scrubbed:
            bad.append(arg)
    return bad


def check_latex_integrity(latex_dir: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    main_tex = latex_dir / "main.tex"
    bib_file = latex_dir / "references.bib"
    fig_files = sorted((latex_dir / "figures").glob("*.tex"))

    if not main_tex.is_file():
        return [f"Missing {main_tex}"], {}
    if not bib_file.is_file():
        return [f"Missing {bib_file}"], {}

    tex_files = [main_tex] + fig_files
    all_labels: set[str] = set()
    all_refs: set[str] = set()

    for fpath in tex_files:
        content = fpath.read_text(encoding="utf-8")
        if "`" in content:
            errors.append(f"Raw backtick found in {fpath.name}")
        if not all(ord(ch) < 128 for ch in content):
            errors.append(f"Non-ASCII character found in {fpath.name}")
        if "amber" in content:
            errors.append(f"Undefined xcolor 'amber' found in {fpath.name}")
        begins = Counter(re.findall(r"\\begin\{([^}]+)\}", content))
        ends = Counter(re.findall(r"\\end\{([^}]+)\}", content))
        if begins != ends:
            errors.append(f"Unbalanced begin/end environments in {fpath.name}: {begins} != {ends}")

        bad_tt = find_unescaped_underscores_in_texttt(content)
        if bad_tt:
            errors.append(f"Unescaped underscore inside \\texttt in {fpath.name}: {bad_tt}")

        non_math = strip_latex_math(content)
        if re.search(r"\\text\{", non_math):
            errors.append(f"Found \\text{{...}} outside math mode in {fpath.name}")

        all_labels.update(re.findall(r"\\label\{([^}]+)\}", content))
        all_refs.update(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", content))

    undefined_refs = sorted(all_refs - all_labels)
    if undefined_refs:
        errors.append(f"Undefined \\ref/\\eqref labels: {undefined_refs}")

    main_content = main_tex.read_text(encoding="utf-8")
    bib_content = bib_file.read_text(encoding="utf-8")
    if re.search(r"\\usepackage\[[^\]]+\]\{(?:xcolor|hyperref)\}", main_content):
        errors.append("Found optioned xcolor/hyperref conflicting with sn-jnl")

    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib_content))
    cited_raw = re.findall(r"\\cite[pt]?\{([^}]+)\}", main_content)
    cited_keys = {k.strip() for grp in cited_raw for k in grp.split(",") if k.strip()}
    if cited_keys != bib_keys:
        errors.append(
            f"BibTeX citation parity mismatch: uncited={sorted(bib_keys - cited_keys)}, missing={sorted(cited_keys - bib_keys)}"
        )

    sec8_match = re.search(
        r"\\section\{Discussion and Limitations\}.*?\\section\{Conclusion\}",
        main_content,
        flags=re.DOTALL,
    )
    if not sec8_match:
        errors.append("Could not isolate Section 8 Discussion and Limitations")
        sec8_items = 0
    else:
        sec8_items = len(re.findall(r"\\item\b", sec8_match.group(0)))
        if "four empirical boundary conditions" in sec8_match.group(0) and sec8_items != 4:
            errors.append(f"Section 8 claims 'four empirical boundary conditions' but has {sec8_items} items")

    info = {
        "tex_file_count": len(tex_files),
        "label_count": len(all_labels),
        "ref_count": len(all_refs),
        "bib_key_count": len(bib_keys),
        "cited_key_count": len(cited_keys),
        "section8_item_count": sec8_items,
    }
    return errors, info


def check_benchmark_table(
    manuscript: str, benchmark: str, rows: list[dict[str, Any]],
) -> list[str]:
    """Compare the six displayed result cells against each keyed benchmark row."""
    order = [
        ("B1_STANDARD_CBO", "cold_start"),
        ("B2_STATIC_PRIOR_BO", "noisy_oblique"),
        ("B2_STATIC_PRIOR_BO", "misleading"),
        ("B4_INTERACTIVE_BO", "noisy_oblique"),
        ("FULL_AGENTIC_WEBAR_BBO", "noisy_oblique"),
        ("FULL_AGENTIC_WEBAR_BBO", "misleading"),
        ("ABLATION_NO_PRIOR_REV", "misleading"),
    ]
    if benchmark == "autobio_hard_7d_bbo":
        order.append(("ABLATION_NO_STAGE_CREDIT", "misleading"))
    elif benchmark == "autobio_exp_a":
        order = [
            ("ABLATION_NO_VOI_GATE", "noisy_oblique"),
            ("TRANSFER_COLD_START", "transfer_cold"),
            ("TRANSFER_NAIVE_STATIC", "transfer_naive_static"),
            ("TRANSFER_NAIVE_WITH_REV", "transfer_naive_rev"),
            ("TRANSFER_SELECTIVE_SCOPE", "transfer_selective"),
            ("MULTI_B1_STANDARD_CBO", "cold_start"),
            ("MULTI_B2_STATIC_PRIOR_BO", "misleading"),
            ("MULTI_FULL_AGENTIC_WEBAR_BBO", "noisy_oblique"),
            ("MULTI_FULL_AGENTIC_WEBAR_BBO", "misleading"),
        ]

    start = manuscript.index(r"\label{tab:" + benchmark + "}")
    end = manuscript.index(r"\bottomrule", start)
    displayed = [
        [cell.strip() for cell in line.strip().removesuffix(r"\\").split("&")][-6:]
        for line in manuscript[start:end].splitlines()
        if re.search(r"\d+/\d+ \(", line)
    ]
    indexed = {(row["label"], row["regime"]): row for row in rows}
    if len(displayed) != len(order) or set(order) != set(indexed):
        return [f"{benchmark}: manuscript and summary rows do not match"]

    errors = []
    for cells, key in zip(displayed, order):
        row = indexed[key]
        expected = [f"{row['success_count']}/{row['runs']} ({row['success_rate_pct']:.1f}\\%)"]
        for field, precision in (
            ("mean_best_feasible_obj", 4),
            ("mean_first_success_trial", 2),
            ("mean_human_queries", 2),
            ("mean_human_sec", 1),
            ("verified_rate_pct", 1),
        ):
            value = row[field]
            expected.append("---" if value is None else f"{value:.{precision}f}")
        expected[-1] += r"\%"
        if cells != expected:
            errors.append(f"{benchmark} {key}: expected {expected}, found {cells}")
    return errors


def check_frozen_data_and_parity(repo_root: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    pilot_dir = repo_root / "experiments" / "pilot_1130"
    corrected_dir = repo_root / "experiments" / "remote_webar4070_v2"
    main_text = (repo_root / "paper" / "latex" / "main.tex").read_text(encoding="utf-8")
    fig2_text = (
        repo_root / "paper" / "latex" / "figures" / "fig2_stage_credit_and_prior.tex"
    ).read_text(encoding="utf-8")
    memo_text = (repo_root / "paper" / "progress_memo_1130.md").read_text(encoding="utf-8")
    outline_text = (repo_root / "paper" / "01_outline.md").read_text(encoding="utf-8")

    csv_records = read_pilot_trials_csv(pilot_dir / "pilot_trials.csv")
    jsonl_records = read_pilot_trials_jsonl(pilot_dir / "pilot_trials.jsonl")
    if [r.trial_id for r in csv_records] != [r.trial_id for r in jsonl_records]:
        errors.append("pilot_trials.csv and pilot_trials.jsonl trial_ids differ")
    if len(csv_records) != 27:
        errors.append(f"Expected 27 frozen pilot_trials rows, got {len(csv_records)}")

    pilot_summary = summarize_pilot_trials(csv_records)
    if pilot_summary.sim_trial_count != 15 or pilot_summary.open_source_camera_trial_count != 12:
        errors.append(
            f"Unexpected pilot breakdown: sim={pilot_summary.sim_trial_count}, bench={pilot_summary.open_source_camera_trial_count}"
        )
    if pilot_summary.surrogate_trial_count != 0:
        errors.append(f"Unexpected python_surrogate rows in pilot log: {pilot_summary.surrogate_trial_count}")
    if pilot_summary.delta_h_sens_mm != 65.0:
        errors.append(f"Expected delta_h_sens_mm == 65.0, got {pilot_summary.delta_h_sens_mm}")

    open_cam = json.loads((pilot_dir / "oblique_camera_open_source.json").read_text(encoding="utf-8"))
    proj_n = int((open_cam.get("overall_initial") or {}).get("n", 0))
    if proj_n != 240:
        errors.append(f"Expected 240 open-source camera projections, got {proj_n}")

    paired = json.loads((pilot_dir / "paired_recovery_2x2.json").read_text(encoding="utf-8"))
    paired_n = int(paired.get("trial_count", 0))
    if paired_n != 12:
        errors.append(f"Expected 12 2x2 paired recovery rollouts, got {paired_n}")

    summary_files = [
        ("autobio_7d_bbo_summary.json", 210, 21),
        ("autobio_hard_7d_bbo_summary.json", 480, 40),
        ("autobio_exp_a_summary.json", 444, 37),
    ]
    total_7d_rollouts = 0
    for fname, exp_rollouts, exp_jobs in summary_files:
        data = json.loads((pilot_dir / fname).read_text(encoding="utf-8"))
        actual_rollouts = int(data.get("total_mujoco_rollouts", 0))
        actual_jobs = int(data.get("completed_jobs", 0))
        if actual_rollouts != exp_rollouts or actual_jobs != exp_jobs:
            errors.append(
                f"{fname}: expected {exp_jobs} jobs / {exp_rollouts} rollouts, got {actual_jobs} / {actual_rollouts}"
            )
        total_7d_rollouts += actual_rollouts
        for run in data.get("per_run_summaries", []):
            if int(run.get("total_llm_tokens", 0)) != 0:
                errors.append(f"{fname}: found non-zero total_llm_tokens in {run.get('label')}")

        active = corrected_dir / fname
        if not active.is_file():
            errors.append(f"Missing corrected benchmark: {fname}")
            continue
        current = json.loads(active.read_text(encoding="utf-8"))
        if (current.get("completed_jobs"), current.get("total_mujoco_rollouts")) != (
            exp_jobs, exp_rollouts,
        ):
            errors.append(f"Incomplete corrected benchmark: {fname}")

        errors.extend(check_benchmark_table(main_text, fname.removesuffix("_summary.json"), current["rows"]))

    total_mujoco_rollouts = (
        pilot_summary.sim_trial_count + paired_n + total_7d_rollouts
    )
    if total_mujoco_rollouts != 1161:
        errors.append(f"Expected 1161 total MuJoCo rollouts, got {total_mujoco_rollouts}")

    # Formula & cross-doc drift parity checks
    for token in (
        r"\alpha_t = 0.03",
        r"\alpha_t = 0.12",
        r"1.8\sigma",
        r"1{,}134",
        r"web/webar\_pilot/",
    ):
        if token not in main_text:
            errors.append(f"Expected aligned token '{token}' missing from main.tex")

    if r"1.5\sigma" in main_text:
        errors.append("Stale '1.5\\sigma' still present in main.tex")
    if r"\Delta h_{\text{obs}}" not in fig2_text or "drop bounds" not in fig2_text:
        errors.append("fig2_stage_credit_and_prior.tex missing transfer shift/drop-bounds annotation")
    if "30/30" not in outline_text:
        errors.append("paper/01_outline.md citation count out of date (expected 30/30)")

    corrected_rollouts = 0
    runtime_errors = 0
    stage_order = ["grasp", "lift", "transport", "insert"]
    for fname, expected, _ in [
        *summary_files, ("paired_recovery_3method_summary.json", 432, 36),
    ]:
        path = corrected_dir / fname.replace("_summary.json", "_trials.jsonl")
        if not path.is_file():
            errors.append(f"Missing corrected trial log: {path.name}")
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        corrected_rollouts += len(rows)
        if len(rows) != expected:
            errors.append(f"{path.name} has {len(rows)} rows, expected {expected}")
        for index, row in enumerate(rows, 1):
            record = row.get("eval_result", row)
            if float(record["objective_score"]) > 1.0:
                errors.append(f"{path.name}:{index} objective exceeds its upper bound")
            observed = record.get("executed_stages")
            failed = record.get("failed_stage")
            if record.get("runtime_error") is not None:
                runtime_errors += 1
                expected_stages = []
            elif failed in stage_order:
                expected_stages = stage_order[:stage_order.index(failed) + 1]
            elif record.get("success") and failed is None:
                expected_stages = stage_order
            else:
                errors.append(f"{path.name}:{index} has an inconsistent physical outcome")
                continue
            if observed != expected_stages:
                errors.append(f"{path.name}:{index} observed stages do not match physical outcome")

    paired_path = corrected_dir / "paired_recovery_3method_summary.json"
    if paired_path.is_file():
        paired_doc = json.loads(paired_path.read_text(encoding="utf-8"))
        if (paired_doc.get("completed_jobs"), paired_doc.get("total_mujoco_rollouts")) != (36, 432):
            errors.append("Corrected paired-recovery summary is incomplete")
        for row in paired_doc.get("by_method_overall", []):
            success = f"{row['success_count']}/{row['runs']}"
            if success not in main_text or success not in memo_text:
                errors.append(f"Paired-recovery count missing from draft: {row['method']} {success}")

    annotations = repo_root / "experiments/offline_video/robocoin_formal10/annotation_summary.json"
    annotation_doc = json.loads(annotations.read_text(encoding="utf-8"))
    if annotation_doc.get("annotated_episodes_count") != 10 or annotation_doc.get("analyzed_annotations") != 10:
        errors.append("RoboCOIN pilot summary does not contain 10 analyzed episodes")

    info = {
        "pilot_trials_rows": len(csv_records),
        "camera_oblique_count": pilot_summary.camera_trial_count,
        "open_source_projections": proj_n,
        "total_7d_rollouts": total_7d_rollouts,
        "total_mujoco_rollouts": total_mujoco_rollouts,
        "corrected_benchmark_rollouts": corrected_rollouts,
        "corrected_benchmark_runtime_errors": runtime_errors,
        "robocoin_annotated_episodes": annotation_doc.get("annotated_episodes_count"),
    }
    return errors, info


def check_webar_prototype(repo_root: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    web_dir = repo_root / "web" / "webar_pilot"
    required = ["index.html", "styles.css", "app.js", "calibration_sheet_a4.svg"]
    for name in required:
        if not (web_dir / name).is_file():
            errors.append(f"Missing WebAR prototype file: {web_dir / name}")

    svg_path = web_dir / "calibration_sheet_a4.svg"
    svg_ids: set[str] = set()
    if svg_path.is_file():
        try:
            root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
            if root.attrib.get("width") != "210mm" or root.attrib.get("height") != "297mm":
                errors.append("calibration_sheet_a4.svg does not specify 210mm x 297mm dimensions")
            svg_ids = {elem.attrib["id"] for elem in root.iter() if "id" in elem.attrib}
            for expected_id in (
                "chessboard-8x6",
                "tube-ruler-strip",
                "tube-base-reticle",
                "scale-bar-100mm",
            ):
                if expected_id not in svg_ids:
                    errors.append(f"calibration_sheet_a4.svg missing group id '{expected_id}'")
        except ET.ParseError as exc:
            errors.append(f"calibration_sheet_a4.svg invalid XML: {exc}")

    from serve_webar_pilot import build_status_payload  # noqa: E402

    status = build_status_payload(repo_root / "experiments" / "pilot_1130")
    counts = status["frozen_counts"]
    if counts["total_mujoco_rollouts"] != 1161:
        errors.append(f"WebAR status reported {counts['total_mujoco_rollouts']} rollouts != 1161")

    return errors, {"svg_ids": sorted(svg_ids), "frozen_counts": counts}


def run_audit(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Run all 11/30 advisor draft audits and return structured summary with error list."""
    latex_errors, latex_info = check_latex_integrity(repo_root / "paper" / "latex")
    parity_errors, parity_info = check_frozen_data_and_parity(repo_root)
    web_errors, web_info = check_webar_prototype(repo_root)
    all_errors = latex_errors + parity_errors + web_errors
    return {
        "ok": len(all_errors) == 0,
        "error_count": len(all_errors),
        "errors": all_errors,
        "summary": {
            "latex": latex_info,
            **parity_info,
            "webar_prototype": web_info,
        },
    }


def main() -> int:
    report = run_audit(REPO_ROOT)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
