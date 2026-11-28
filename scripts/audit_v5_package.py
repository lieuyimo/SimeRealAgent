#!/usr/bin/env python3
"""Zero-trust automated verification gate for the v5 Major Revision package.

Runs up to six deterministic checks using only the Python standard library
(plus standard system CLI tools ``pdftotext``, ``pdftoppm``, and ``git``):

  Check A — Compiled v5 PDF Text & Cross-Ref Gate
  Check B — Raw JSONL -> PDF Numerical Parity Gate (Tables 6, 7, 9)
  Check C — HRI Study Anti-Leakage & Telemetry Gate
  Check D — Frozen-Directory & SHA-256 Integrity Gate
  Check E — Optional Test & Manuscript Audit Suite (--run-tests)
  Check F — Optional Visual QA Page Renderer (--render-qa <dir>)

Exit code is 0 iff ``p0_count == 0`` (and ``p1_count == 0`` when ``--strict``).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
from http.server import ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from typing import Any
import urllib.error
import urllib.request


REPO_ROOT = Path(__file__).resolve().parents[1]

MAIN_PDF_REL = Path("output/pdf/webar_bbo_v5_advisor_review.pdf")
SUPP_PDF_REL = Path("output/pdf/webar_bbo_v5_supplement.pdf")
BRIEF_MD_REL = Path("output/pdf/ADVISOR_REVIEW_BRIEF_v5_20261128.md")

FROZEN_PREFIXES: tuple[str, ...] = (
    "paper/latex/",
    "experiments/pilot_1130/",
    "experiments/remote_webar4070_v2/",
    "third_party/AutoBio/",
)
FROZEN_BASE_REV = "e8dafcc"

SHA256_MANIFESTS: tuple[Path, ...] = (
    Path("experiments/route_a_validation/camera_oblique_real/SHA256SUMS"),
    Path("experiments/cumulative_tube_recovery/revision_20261126/SHA256SUMS"),
    Path("experiments/cumulative_tube_recovery/revision_20261126/table7_attribution/SHA256SUMS"),
    Path("experiments/recovery_action_selection/revision_20261128_unseen12/SHA256SUMS"),
    Path("paper/revision_20261126/SHA256SUMS"),
    Path("experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/SHA256SUMS"),
)

TABLE7_ARM_ORDER: tuple[str, ...] = (
    "stage_i_gp",
    "stage_i_planar_pool512",
    "stage_i_cylinder_no_wm",
    "stage_i_ii_cylinder_wm",
    "stage_i_ii_vision_wm",
    "stage_i_ii_cylinder_wm_handcrafted",
    "stage_i_ii_iii_compiled_no_impact",
    "stage_i_ii_iii_full",
)
TABLE7_EXPECTED_PLACED: tuple[int, ...] = (0, 0, 2, 11, 13, 22, 21, 23)
TABLE7_EXPECTED_BODY_ZONE: tuple[int, ...] = (0, 0, 0, 3, 4, 11, 13, 15)

TABLE9_ARM_ORDER: tuple[str, ...] = (
    "fixed_realign",
    "fixed_repick",
    "simple_rule",
    "full_policy",
)
TABLE9_EXPECTED_ACC: tuple[int, ...] = (12, 12, 23, 30)
TABLE9_EXPECTED_FALSE_REALIGN: tuple[int, ...] = (24, 0, 12, 5)
TABLE9_EXPECTED_COMPLETION: tuple[int, ...] = (28, 22, 30, 30)
TABLE9_EXPECTED_BODY_ZONE: tuple[int, ...] = (13, 7, 17, 20)


def _finding(
    findings: list[dict[str, Any]],
    *,
    fid: str,
    severity: str,
    check: str,
    message: str,
    detail: Any = None,
) -> None:
    entry: dict[str, Any] = {
        "id": fid,
        "severity": severity,
        "check": check,
        "message": message,
    }
    if detail is not None:
        entry["detail"] = detail
    findings.append(entry)


def _pdftotext(pdf_path: Path) -> str:
    proc = subprocess.run(
        ["pdftotext", str(pdf_path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_body_after_intro(main_txt: str) -> str:
    match = re.search(r"(?m)^\s*1\s+Introduction\b", main_txt)
    return main_txt[match.start() :] if match else main_txt


def _count_body_float_citations(body_txt: str, kind: str, number: int) -> tuple[int, int]:
    """Return (caption_count, body_prose_citation_count) for a Table or Figure."""
    if kind == "Table":
        cap_re = re.compile(rf"(?m)^\s*Table\s+{number}\s+[A-Z]")
        any_re = re.compile(rf"\bTable\s+{number}\b")
    else:
        cap_re = re.compile(rf"(?m)^\s*Fig\.\s*{number}\s+[A-Z]")
        any_re = re.compile(rf"\bFig(?:ure|\.)\s*{number}\b")

    caption_spans = [m.span() for m in cap_re.finditer(body_txt)]
    body_hits = 0
    for m in any_re.finditer(body_txt):
        if any(cs <= m.start() < ce for cs, ce in caption_spans):
            continue
        body_hits += 1
    return len(caption_spans), body_hits


def check_a_pdf_and_xrefs(
    repo_root: Path,
    findings: list[dict[str, Any]],
) -> tuple[dict[str, Any], str, str]:
    """Check A — Compiled v5 PDF Text & Cross-Ref Gate."""
    main_pdf = repo_root / MAIN_PDF_REL
    supp_pdf = repo_root / SUPP_PDF_REL
    brief_md = repo_root / BRIEF_MD_REL

    main_txt = ""
    supp_txt = ""

    if not main_pdf.is_file():
        _finding(findings, fid="A_MAIN_PDF_MISSING", severity="P0", check="A", message=f"Missing Main PDF: {MAIN_PDF_REL}")
    else:
        try:
            main_txt = _pdftotext(main_pdf)
        except Exception as exc:
            _finding(findings, fid="A_MAIN_PDFTOTEXT_ERR", severity="P0", check="A", message=f"pdftotext failed on Main PDF: {exc}")

    if not supp_pdf.is_file():
        _finding(findings, fid="A_SUPP_PDF_MISSING", severity="P0", check="A", message=f"Missing Supplement PDF: {SUPP_PDF_REL}")
    else:
        try:
            supp_txt = _pdftotext(supp_pdf)
        except Exception as exc:
            _finding(findings, fid="A_SUPP_PDFTOTEXT_ERR", severity="P0", check="A", message=f"pdftotext failed on Supplement PDF: {exc}")

    forbidden_rules: list[tuple[str, str, str, int]] = [
        ("unresolved_xref_??", r"\?\?", "P0", 0),
        ("unresolved_cite_[?]", r"\[\?\]", "P0", 0),
        ("do_not_submit", r"DO\s+NOT\s+SUBMIT", "P0", re.IGNORECASE),
        ("empty_pending", r"\[PENDING:\s*\]", "P0", re.IGNORECASE),
        ("stability_cliff", r"stability\s+cliff", "P1", re.IGNORECASE),
        ("decision_threshold", r"decision\s+threshold", "P1", re.IGNORECASE),
        ("negative_zero", r"(?<![0-9])[−-]0\.0(?![0-9])", "P1", 0),
        ("viewport_1280x800", r"1280\s*[x×]\s*800", "P1", re.IGNORECASE),
        ("zero_camera_trials", r"\b0\s+camera\s+trials\b", "P0", re.IGNORECASE),
        ("six_arm", r"\bsix-arm\b", "P1", re.IGNORECASE),
        ("6_arm", r"\b6-arm\b", "P1", re.IGNORECASE),
    ]

    forbidden_hits: dict[str, dict[str, int]] = {"main": {}, "supplement": {}}
    for doc_label, txt in (("main", main_txt), ("supplement", supp_txt)):
        if not txt:
            continue
        for rule_name, pattern, sev, flags in forbidden_rules:
            matches = [m.group(0) for m in re.finditer(pattern, txt, flags=flags)]
            if matches:
                forbidden_hits[doc_label][rule_name] = len(matches)
                _finding(
                    findings,
                    fid=f"A_FORBIDDEN_{doc_label.upper()}_{rule_name.upper()}",
                    severity=sev,
                    check="A",
                    message=f"Found {len(matches)} forbidden '{rule_name}' occurrence(s) in {doc_label} PDF",
                    detail=matches[:5],
                )

    # Guard (a): ZERO past-tense 'preregistered'/'pre-registered' while OSF ID is [PENDING]
    osf_pending = bool(re.search(r"OSF[^\n]{0,80}\[PENDING|\[PENDING[^\]]*OSF", main_txt, flags=re.IGNORECASE))
    past_prereg_hits: list[str] = []
    past_prereg_re = re.compile(r"(?<!will be )(?<!to be )\bpre-?registered\b", flags=re.IGNORECASE)
    if osf_pending or "[PENDING" in main_txt:
        prereg_sources: list[tuple[str, str]] = [("main_pdf", main_txt), ("supplement_pdf", supp_txt)]
        tex_root_p = repo_root / "paper/revision_20261126"
        for tp in [
            tex_root_p / "main_revised.tex",
            tex_root_p / "supplement_revised.tex",
            *sorted((tex_root_p / "sections").glob("rev_*.tex")),
            brief_md,
        ]:
            if tp.is_file():
                prereg_sources.append((tp.name, tp.read_text(encoding="utf-8")))
        for src_label, raw_txt in prereg_sources:
            if not raw_txt:
                continue
            norm_txt = re.sub(r"\s+", " ", raw_txt)
            for m in past_prereg_re.finditer(norm_txt):
                ctx = norm_txt[max(0, m.start() - 30) : min(len(norm_txt), m.end() + 30)]
                past_prereg_hits.append(f"{src_label}: ...{ctx}...")
    if past_prereg_hits:
        _finding(
            findings,
            fid="A_PAST_TENSE_PREREGISTERED",
            severity="P0",
            check="A",
            message=f"Found {len(past_prereg_hits)} past-tense 'preregistered' occurrence(s) while OSF ID is [PENDING]",
            detail=past_prereg_hits[:8],
        )

    # Guard (e): Main PDF Abstract explicitly discloses post-hoc 30/36 stage-gated rule replay
    abstract_rule_ok = False
    if main_txt:
        abs_m = re.search(r"(?s)\bAbstract\b(.*?)(?:\bKeywords\b|\n\s*1\s+Introduction\b)", main_txt)
        abs_norm = re.sub(r"\s+", " ", abs_m.group(1)) if abs_m else ""
        has_posthoc = bool(re.search(r"\bpost-?hoc\b", abs_norm, flags=re.IGNORECASE))
        has_stage_gated = bool(re.search(r"stage-?gated\s+rule", abs_norm, flags=re.IGNORECASE))
        has_30_36 = "30/36" in abs_norm
        has_5_24 = "5/24" in abs_norm
        has_zero_llm = bool(re.search(r"\b0\s+LLM\s+calls\b", abs_norm, flags=re.IGNORECASE))
        abstract_rule_ok = has_posthoc and has_stage_gated and has_30_36 and has_5_24 and has_zero_llm
        if not abstract_rule_ok:
            _finding(
                findings,
                fid="A_ABSTRACT_MISSING_POSTHOC_RULE",
                severity="P0",
                check="A",
                message="Main PDF Abstract must explicitly disclose the post-hoc 30/36 (5/24 false realigns, 0 LLM calls) stage-gated rule replay",
                detail={
                    "posthoc": has_posthoc,
                    "stage_gated": has_stage_gated,
                    "30_36": has_30_36,
                    "5_24": has_5_24,
                    "0_llm_calls": has_zero_llm,
                },
            )

    # Supplement must have 0 [PENDING
    supp_pending_count = len(re.findall(r"\[PENDING", supp_txt)) if supp_txt else 0
    if supp_pending_count > 0:
        _finding(
            findings,
            fid="A_SUPP_PENDING",
            severity="P0",
            check="A",
            message=f"Supplement PDF contains {supp_pending_count} [PENDING tag(s) (expected 0)",
        )

    # Main PDF Sections 5..8 (from Section 5 start up to Statements and Declarations) must have 0 [PENDING
    sec5_to_decl_pending = -1
    if main_txt:
        sec5_m = re.search(r"(?m)^\s*5\s+Physical\s+Calibration\b", main_txt)
        decl_m = re.search(r"(?m)^\s*Statements\s+(?:and|&)\s+Declarations\b", main_txt)
        if sec5_m is None or decl_m is None or sec5_m.start() >= decl_m.start():
            _finding(
                findings,
                fid="A_SEC5_BOUNDARY_MISSING",
                severity="P0",
                check="A",
                message="Could not locate Section 5 .. Statements and Declarations span in Main PDF",
            )
        else:
            span_txt = main_txt[sec5_m.start() : decl_m.start()]
            sec5_pending_hits = re.findall(r"\[PENDING[^\]]*\]?", span_txt)
            sec5_to_decl_pending = len(sec5_pending_hits)
            if sec5_to_decl_pending > 0:
                _finding(
                    findings,
                    fid="A_MAIN_SEC5_8_PENDING",
                    severity="P0",
                    check="A",
                    message=f"Main PDF Sections 5-8 contain {sec5_to_decl_pending} [PENDING tag(s) (expected 0)",
                    detail=sec5_pending_hits[:5],
                )

    # Every Figure 1..6 and Table 1..9 in Main PDF must have a caption AND body prose citation
    float_citations: dict[str, dict[str, int]] = {}
    if main_txt:
        body_txt = _extract_body_after_intro(main_txt)
        for fig_n in range(1, 7):
            cap_c, prose_c = _count_body_float_citations(body_txt, "Figure", fig_n)
            float_citations[f"Figure {fig_n}"] = {"captions": cap_c, "body_citations": prose_c}
            if cap_c == 0:
                _finding(findings, fid=f"A_MISSING_FIG_{fig_n}_CAPTION", severity="P0", check="A", message=f"Main PDF missing caption for Fig. {fig_n}")
            if prose_c == 0:
                _finding(findings, fid=f"A_ORPHAN_FIG_{fig_n}", severity="P1", check="A", message=f"Orphaned float: Figure {fig_n} is never cited in body prose")
        for tab_n in range(1, 10):
            cap_c, prose_c = _count_body_float_citations(body_txt, "Table", tab_n)
            float_citations[f"Table {tab_n}"] = {"captions": cap_c, "body_citations": prose_c}
            if cap_c == 0:
                _finding(findings, fid=f"A_MISSING_TAB_{tab_n}_CAPTION", severity="P0", check="A", message=f"Main PDF missing caption for Table {tab_n}")
            if prose_c == 0:
                _finding(findings, fid=f"A_ORPHAN_TAB_{tab_n}", severity="P1", check="A", message=f"Orphaned float: Table {tab_n} is never cited in body prose")

    # Guard against long unwrapped \multicolumn{...}{l} lines inside \resizebox (causes unreadable micro-tables)
    long_mc_hits: list[str] = []
    tex_root = repo_root / "paper/revision_20261126"
    for tex_path in [tex_root / "main_revised.tex", tex_root / "supplement_revised.tex", *sorted((tex_root / "sections").glob("rev_*.tex"))]:
        if not tex_path.is_file():
            continue
        tex_src = tex_path.read_text(encoding="utf-8")
        for rb in re.finditer(r"\\resizebox\{[^}]+\}\{!\}\s*\{(.*?)\\end\{tabular\}", tex_src, flags=re.DOTALL):
            for mc in re.finditer(r"\\multicolumn\{\d+\}\{[^}]*l[^}]*\}\{([^\n]{140,})\}", rb.group(1)):
                long_mc_hits.append(f"{tex_path.name}: len={len(mc.group(1))}")
    if long_mc_hits:
        _finding(
            findings,
            fid="A_RESIZEBOX_UNWRAPPED_MULTICOLUMN",
            severity="P1",
            check="A",
            message="Unwrapped long \\multicolumn{...}{l} inside \\resizebox shrinks table to unreadable font size",
            detail=long_mc_hits,
        )

    # Advisor review brief figure reference checks
    brief_ok = True
    if not brief_md.is_file():
        brief_ok = False
        _finding(findings, fid="A_BRIEF_MISSING", severity="P1", check="A", message=f"Missing Advisor Brief: {BRIEF_MD_REL}")
    else:
        brief_lines = brief_md.read_text(encoding="utf-8").splitlines()
        row_cal = next((ln for ln in brief_lines if ln.startswith("| **5** |")), "")
        row_rec = next((ln for ln in brief_lines if ln.startswith("| **4** |")), "")
        if "Fig. 4" not in row_cal or "Fig. 3" in row_cal:
            brief_ok = False
            _finding(
                findings,
                fid="A_BRIEF_CAL_FIG_REF",
                severity="P1",
                check="A",
                message="Advisor brief physical calibration row must cite Fig. 4 (and not Fig. 3)",
                detail=row_cal[:180],
            )
        if "Fig. 6" not in row_rec:
            brief_ok = False
            _finding(
                findings,
                fid="A_BRIEF_REC_FIG_REF",
                severity="P1",
                check="A",
                message="Advisor brief recovery action selection row must cite Fig. 6",
                detail=row_rec[:180],
            )

    summary = {
        "main_pages": max(0, len(main_txt.split("\x0c")) - 1) if main_txt else 0,
        "supp_pages": max(0, len(supp_txt.split("\x0c")) - 1) if supp_txt else 0,
        "forbidden_hits": forbidden_hits,
        "past_tense_preregistered_count": len(past_prereg_hits),
        "abstract_posthoc_rule_ok": abstract_rule_ok,
        "supp_pending_count": supp_pending_count,
        "main_sec5_to_8_pending_count": sec5_to_decl_pending,
        "float_citations": float_citations,
        "advisor_brief_refs_ok": brief_ok,
    }
    return summary, main_txt, supp_txt


def _exact_sign_flip_p(values: list[float]) -> tuple[float, int, int]:
    """Exact two-sided 2^n sign-flip permutation p-value (pure stdlib)."""
    n = len(values)
    total = 1 << n
    obs = abs(sum(values) / n)
    ge = 0
    for mask in range(total):
        s = 0.0
        for i in range(n):
            s += values[i] if (mask & (1 << i)) else -values[i]
        if abs(s / n) >= obs - 1e-12:
            ge += 1
    return ge / total, ge, total


def check_b_raw_jsonl_parity(
    repo_root: Path,
    main_txt: str,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check B — Raw JSONL -> PDF Numerical Parity Gate (Tables 7, 9, 6)."""
    summary: dict[str, Any] = {}

    # --- Table 7: pool_24/episodes.jsonl + table7_attribution/episodes_new_arms.jsonl ---
    p24_path = repo_root / "experiments/cumulative_tube_recovery/revision_20261126/pool_24/episodes.jsonl"
    t7_new_path = repo_root / "experiments/cumulative_tube_recovery/revision_20261126/table7_attribution/episodes_new_arms.jsonl"
    if not p24_path.is_file() or not t7_new_path.is_file():
        _finding(findings, fid="B_T7_FILES_MISSING", severity="P0", check="B", message="Missing Table 7 raw JSONL inputs")
    else:
        by_seed: dict[int, dict[str, Any]] = {}
        for ep in _read_jsonl(p24_path):
            by_seed[int(ep["env_seed"])] = dict(ep["arms"])
        for ep in _read_jsonl(t7_new_path):
            by_seed.setdefault(int(ep["env_seed"]), {}).update(ep["arms"])

        n_seeds = len(by_seed)
        placed_vec: list[int] = []
        bz_vec: list[int] = []
        bz_trial_vec: list[int] = []
        total_rollouts = 0
        total_rt_errors = 0

        for arm in TABLE7_ARM_ORDER:
            placed = 0
            bz_layout = 0
            bz_trials = 0
            for seed in sorted(by_seed):
                arm_rec = by_seed[seed].get(arm)
                if arm_rec is None:
                    _finding(findings, fid="B_T7_MISSING_ARM", severity="P0", check="B", message=f"Table 7 missing arm '{arm}' for seed {seed}")
                    continue
                total_rt_errors += int(arm_rec.get("runtime_error_count", 0))
                if arm_rec.get("final_success"):
                    placed += 1
                has_bz = False
                for tr in arm_rec.get("trials", []):
                    total_rollouts += 1
                    if tr.get("runtime_error") is not None:
                        total_rt_errors += 1
                    sc = (tr.get("telemetry") or {}).get("scalars") or {}
                    if tr.get("success") and sc.get("grasp_height_zone") == "body_zone":
                        has_bz = True
                        bz_trials += 1
                if has_bz:
                    bz_layout += 1
            placed_vec.append(placed)
            bz_vec.append(bz_layout)
            bz_trial_vec.append(bz_trials)

        if n_seeds != 24 or tuple(placed_vec) != TABLE7_EXPECTED_PLACED or tuple(bz_vec) != TABLE7_EXPECTED_BODY_ZONE:
            _finding(
                findings,
                fid="B_T7_COUNTS_MISMATCH",
                severity="P0",
                check="B",
                message="Table 7 raw JSONL counts differ from expected 8-arm vector",
                detail={"n_seeds": n_seeds, "placed": placed_vec, "body_zone": bz_vec},
            )
        if total_rt_errors != 0:
            _finding(
                findings,
                fid="B_T7_RUNTIME_ERRORS",
                severity="P0",
                check="B",
                message=f"Table 7 raw JSONL contains {total_rt_errors} runtime error(s) (expected 0)",
            )

        # Verify each exact ratio appears in Main PDF around Table 7
        t7_missing_pdf: list[str] = []
        if main_txt:
            t7_idx = main_txt.find("Table 7 Matched eight-arm attribution")
            t7_window = main_txt[t7_idx : t7_idx + 4500] if t7_idx != -1 else main_txt
            for val in set(placed_vec + bz_vec):
                tok = f"{val}/24"
                if tok not in t7_window:
                    t7_missing_pdf.append(tok)
            for val in set(bz_trial_vec):
                tok = f"{val}/288"
                if tok not in t7_window:
                    t7_missing_pdf.append(tok)
            if t7_missing_pdf:
                _finding(
                    findings,
                    fid="B_T7_PDF_PARITY",
                    severity="P0",
                    check="B",
                    message=f"Main PDF Table 7 missing raw JSONL ratio(s): {t7_missing_pdf}",
                )

        summary["table7"] = {
            "n_seeds": n_seeds,
            "total_rollouts": total_rollouts,
            "runtime_errors": total_rt_errors,
            "placed_24": placed_vec,
            "body_zone_24": bz_vec,
            "body_zone_trials_288": bz_trial_vec,
        }

    # --- Table 9: recovery_action_selection/revision_20261128_unseen12/episodes.jsonl ---
    t9_path = repo_root / "experiments/recovery_action_selection/revision_20261128_unseen12/episodes.jsonl"
    if not t9_path.is_file():
        _finding(findings, fid="B_T9_FILE_MISSING", severity="P0", check="B", message="Missing Table 9 raw JSONL input")
    else:
        rows = _read_jsonl(t9_path)
        acc_vec: list[int] = []
        fr_vec: list[int] = []
        comp_vec: list[int] = []
        bz9_vec: list[int] = []
        t9_rt_errors = 0
        t9_rollouts = 0

        for arm in TABLE9_ARM_ORDER:
            sub = [r for r in rows if r.get("arm") == arm]
            acc_vec.append(sum(1 for r in sub if r.get("first_action_correct")))
            non_drift = [r for r in sub if r.get("regime") != "true_drift"]
            fr_vec.append(sum(1 for r in non_drift if r.get("false_realign_episode")))
            comp_vec.append(sum(1 for r in sub if r.get("final_success")))
            bz9_vec.append(sum(1 for r in sub if r.get("body_compliant_success_12")))
            for r in sub:
                t9_rt_errors += int(r.get("runtime_error_count", 0))
                t9_rollouts += len(r.get("trials", []))

        fp_rows = [r for r in rows if r.get("arm") == "full_policy"]
        fp_calls = sum(int((r.get("llm_stats") or {}).get("calls", 0)) for r in fp_rows)
        fp_fallbacks = sum(int((r.get("llm_stats") or {}).get("fallback_count", 0)) for r in fp_rows)
        fp_api_errs = sum(int((r.get("llm_stats") or {}).get("api_error_count", 0)) for r in fp_rows)
        fp_downgrades = sum(int((r.get("llm_stats") or {}).get("downgrade_count", 0)) for r in fp_rows)

        # Verify false_alarm 7/7 barrier-reached vs 5/5 pre-grasp APPROACH_Z_ERR_HIGH split
        fp_fa = [r for r in fp_rows if r.get("regime") == "false_alarm"]
        fa_barrier_total = 0
        fa_barrier_refine = 0
        fa_barrier_complete = 0
        fa_pregrasp_total = 0
        fa_pregrasp_realign = 0
        for r in fp_fa:
            pre = [t for t in r.get("trials", []) if int(t.get("trial_index", 0)) < int(r.get("first_recovery_trial", 0))]
            cues_all = [c for t in pre for c in (t.get("physical_cues") or [])]
            stages = [t.get("failed_stage") for t in pre]
            if any("BARRIER_COLLISION" in c for c in cues_all) and all(s == "transport" for s in stages):
                fa_barrier_total += 1
                if r.get("first_recovery_action") == "PHYSICAL_REFINE":
                    fa_barrier_refine += 1
                if r.get("final_success"):
                    fa_barrier_complete += 1
            elif any("APPROACH_Z_ERR_HIGH" in c for c in cues_all) and all(s == "grasp" for s in stages):
                fa_pregrasp_total += 1
                if r.get("first_recovery_action") == "REALIGN":
                    fa_pregrasp_realign += 1

        if (
            tuple(acc_vec) != TABLE9_EXPECTED_ACC
            or tuple(fr_vec) != TABLE9_EXPECTED_FALSE_REALIGN
            or tuple(comp_vec) != TABLE9_EXPECTED_COMPLETION
            or tuple(bz9_vec) != TABLE9_EXPECTED_BODY_ZONE
        ):
            _finding(
                findings,
                fid="B_T9_COUNTS_MISMATCH",
                severity="P0",
                check="B",
                message="Table 9 raw JSONL counts differ from expected 4-arm vectors",
                detail={"acc": acc_vec, "false_realign": fr_vec, "completion": comp_vec, "body_zone": bz9_vec},
            )
        if t9_rt_errors != 0:
            _finding(findings, fid="B_T9_RUNTIME_ERRORS", severity="P0", check="B", message=f"Table 9 has {t9_rt_errors} runtime errors")
        if fp_calls != 36 or fp_fallbacks != 0 or fp_api_errs != 0 or fp_downgrades != 0:
            _finding(
                findings,
                fid="B_T9_LIVE_LLM_AUDIT",
                severity="P0",
                check="B",
                message="full_policy live LLM audit failed (expected 36/36 calls, 0 fallbacks/API errors/downgrades)",
                detail={"calls": fp_calls, "fallbacks": fp_fallbacks, "api_errors": fp_api_errs, "downgrades": fp_downgrades},
            )
        if not (
            fa_barrier_total == 7
            and fa_barrier_refine == 7
            and fa_barrier_complete == 7
            and fa_pregrasp_total == 5
            and fa_pregrasp_realign == 5
        ):
            _finding(
                findings,
                fid="B_T9_FALSE_ALARM_SPLIT",
                severity="P0",
                check="B",
                message="false_alarm 7/7 barrier-reached vs 5/5 pre-grasp APPROACH_Z_ERR_HIGH split mismatch",
                detail={
                    "barrier_total": fa_barrier_total,
                    "barrier_refine": fa_barrier_refine,
                    "barrier_complete": fa_barrier_complete,
                    "pregrasp_total": fa_pregrasp_total,
                    "pregrasp_realign": fa_pregrasp_realign,
                },
            )

        if main_txt:
            required_t9_tokens = [
                *(f"{v}/36" for v in set(acc_vec + comp_vec + bz9_vec)),
                *(f"{v}/24" for v in set(fr_vec)),
                "36/36",
                "7/7",
                "5/5",
            ]
            missing_t9 = [tok for tok in required_t9_tokens if tok not in main_txt]
            if missing_t9:
                _finding(findings, fid="B_T9_PDF_COUNTS", severity="P0", check="B", message=f"Main PDF missing Table 9 raw counts: {missing_t9}")

            disclosure_patterns = [
                ("approach_z_err_high", r"APPROACH[_ ]Z[_ ]ERR[_ ]HIGH"),
                ("spoken_bound_100_116", r"\[100,\s*116\]"),
                ("trust_discount_085", r"0\.85"),
                ("relax_grasp_hints", r"relax[_ ]grasp[_ ]hints[_ ]after[_ ]realign"),
            ]
            missing_disc = [name for name, pat in disclosure_patterns if not re.search(pat, main_txt)]
            if missing_disc:
                _finding(
                    findings,
                    fid="B_T9_PDF_DISCLOSURES",
                    severity="P0",
                    check="B",
                    message=f"Main PDF missing Table 9 transparency disclosure(s): {missing_disc}",
                )

        summary["table9"] = {
            "episodes": len(rows),
            "total_rollouts": t9_rollouts,
            "runtime_errors": t9_rt_errors,
            "first_action_acc_36": acc_vec,
            "false_realign_24": fr_vec,
            "completion_36": comp_vec,
            "body_zone_36": bz9_vec,
            "full_policy_live_llm": {
                "calls": fp_calls,
                "fallbacks": fp_fallbacks,
                "api_errors": fp_api_errs,
                "downgrades": fp_downgrades,
            },
            "false_alarm_split": {
                "barrier_reached_refine": f"{fa_barrier_refine}/{fa_barrier_total}",
                "barrier_reached_complete": f"{fa_barrier_complete}/{fa_barrier_total}",
                "pregrasp_realign": f"{fa_pregrasp_realign}/{fa_pregrasp_total}",
            },
        }

    # --- Table 6: camera_oblique_real/camera_oblique_trials.jsonl + camera_intrinsics.json ---
    cam_jsonl = repo_root / "experiments/route_a_validation/camera_oblique_real/camera_oblique_trials.jsonl"
    cam_intr = repo_root / "experiments/route_a_validation/camera_oblique_real/camera_intrinsics.json"
    if not cam_jsonl.is_file() or not cam_intr.is_file():
        _finding(findings, fid="B_T6_FILES_MISSING", severity="P0", check="B", message="Missing Table 6 camera calibration raw files")
    else:
        intr = json.loads(cam_intr.read_text(encoding="utf-8"))
        if intr.get("image_size_px") != [800, 600] or int(intr.get("num_images_used", 0)) != 15:
            _finding(findings, fid="B_T6_INTRINSICS_MISMATCH", severity="P0", check="B", message="camera_intrinsics.json metadata mismatch")

        raw_rows = _read_jsonl(cam_jsonl)
        # Retain last click per (view_tag, h_true_mm) for balanced N=120 primary design
        last_by_cell: dict[tuple[str, float], dict[str, Any]] = {}
        for row in raw_rows:
            last_by_cell[(str(row["view_tag"]), float(row["h_true_mm"]))] = row
        retained = list(last_by_cell.values())

        n_bal = len(retained)
        planar_mae = sum(abs(float(r["planar_mm"]) - float(r["h_true_mm"])) for r in retained) / n_bal
        cyl_mae = sum(abs(float(r["cylinder_mm"]) - float(r["h_true_mm"])) for r in retained) / n_bal

        stations: dict[str, list[float]] = defaultdict(list)
        for r in retained:
            station_key = "_".join(str(r["view_tag"]).split("_")[:3])
            d_c = abs(float(r["planar_mm"]) - float(r["h_true_mm"])) - abs(float(r["cylinder_mm"]) - float(r["h_true_mm"]))
            stations[station_key].append(d_c)
        station_means = [sum(v) / len(v) for _, v in sorted(stations.items())]
        sign_flip_p, sf_ge, sf_total = _exact_sign_flip_p(station_means)

        low_ho = [r for r in retained if float((r.get("holdout_marker") or {}).get("rms_px", 999.0)) <= 2.0]
        ho_n = len(low_ho)
        ho_cyl_over = sum(1 for r in low_ho if abs(float(r["cylinder_mm"]) - float(r["h_true_mm"])) > 2.5)
        ho_pl_over = sum(1 for r in low_ho if abs(float(r["planar_mm"]) - float(r["h_true_mm"])) > 2.5)

        if (
            n_bal != 120
            or f"{planar_mae:.2f}" != "4.28"
            or f"{cyl_mae:.2f}" != "3.23"
            or len(station_means) != 12
            or f"{sign_flip_p:.4f}" != "0.1714"
            or (ho_cyl_over, ho_pl_over, ho_n) != (40, 51, 61)
        ):
            _finding(
                findings,
                fid="B_T6_RAW_MISMATCH",
                severity="P0",
                check="B",
                message="Table 6 raw JSONL recomputation differs from expected values",
                detail={
                    "n_bal": n_bal,
                    "planar_mae": round(planar_mae, 4),
                    "cyl_mae": round(cyl_mae, 4),
                    "n_stations": len(station_means),
                    "sign_flip_p": round(sign_flip_p, 4),
                    "holdout_cyl_over": f"{ho_cyl_over}/{ho_n}",
                    "holdout_planar_over": f"{ho_pl_over}/{ho_n}",
                },
            )

        if main_txt:
            t6_idx = main_txt.find("Table 6 Physical tabletop calibration")
            t6_window = main_txt[t6_idx : t6_idx + 4000] if t6_idx != -1 else main_txt
            t6_required = [
                f"{planar_mae:.2f}",
                f"{cyl_mae:.2f}",
                f"{sign_flip_p:.4f}",
                f"{ho_cyl_over}/{ho_n}",
                f"{ho_pl_over}/{ho_n}",
                # 5-param OpenCV reversal
                "3.39",
                "4.37",
                "92/104",
                "55/104",
                "0.0771",
            ]
            missing_t6 = [tok for tok in t6_required if tok not in t6_window]
            if missing_t6:
                _finding(
                    findings,
                    fid="B_T6_PDF_PARITY",
                    severity="P0",
                    check="B",
                    message=f"Main PDF Table 6 missing expected calibration token(s): {missing_t6}",
                )

        summary["table6"] = {
            "raw_rows": len(raw_rows),
            "balanced_n": n_bal,
            "browser_pinhole_planar_mae_mm": round(planar_mae, 4),
            "browser_pinhole_cylinder_mae_mm": round(cyl_mae, 4),
            "stations": len(station_means),
            "exact_sign_flip_p": round(sign_flip_p, 4),
            "exact_sign_flip_fraction": f"{sf_ge}/{sf_total}",
            "holdout_le_2px_n": ho_n,
            "holdout_cyl_over_2_5mm": f"{ho_cyl_over}/{ho_n}",
            "holdout_planar_over_2_5mm": f"{ho_pl_over}/{ho_n}",
            "intrinsics_rms_px": round(float(intr["rms_reproj_px"]), 4),
        }

    return summary


@contextmanager
def _study_module_import(study_dir: Path):
    added = False
    study_str = str(study_dir)
    if study_str not in sys.path:
        sys.path.insert(0, study_str)
        added = True
    try:
        spec_hri = importlib.util.spec_from_file_location("v5_audit_hri_study", study_dir / "hri_study.py")
        assert spec_hri and spec_hri.loader
        hri_mod = importlib.util.module_from_spec(spec_hri)
        sys.modules["hri_study"] = hri_mod
        spec_hri.loader.exec_module(hri_mod)

        spec_srv = importlib.util.spec_from_file_location("v5_audit_hri_server", study_dir / "server.py")
        assert spec_srv and spec_srv.loader
        srv_mod = importlib.util.module_from_spec(spec_srv)
        spec_srv.loader.exec_module(srv_mod)
        yield hri_mod, srv_mod
    finally:
        if added and study_str in sys.path:
            sys.path.remove(study_str)


def check_c_hri_anti_leakage(
    repo_root: Path,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check C — HRI Study Anti-Leakage & Telemetry Gate."""
    study_dir = repo_root / "paper/revision_20261126/study"
    stimuli_dir = study_dir / "web/stimuli"
    app_js = study_dir / "web/app.js"

    forbidden_tokens = ("scenario", "vignette_id", "delta_concordance", "correct_action", "oracle")
    pre_start_withheld = (
        "stimulus_url",
        "scene",
        "feedback",
        "feedback_zh",
        "displayed_height_mm",
        "failure_stage",
        "pnp_px",
        "panel",
    )
    leak_re = re.compile(r"\bS[123]\b|_v[0-5]\b")
    opaque_url_re = re.compile(r"^/api/stimulus/([0-9a-f]{12})\.png$")

    pids = [f"P{i:03d}" for i in range(0, 12)]
    checked_rounds = 0
    sample_opaque_url = ""
    max_height_only_acc = 0
    pre_start_blinding_ok = True

    with _study_module_import(study_dir) as (hri_mod, srv_mod):
        for pid in pids:
            specs = hri_mod.assignment(pid)
            cond_conc_counts: dict[str, Counter[str]] = {"C1": Counter(), "C2": Counter()}
            height_to_actions: dict[float, list[str]] = defaultdict(list)
            s1_heights_by_cond: dict[str, set[float]] = {"C1": set(), "C2": set()}
            for spec in specs:
                checked_rounds += 1
                if spec["scored"]:
                    cond_conc_counts[spec["condition"]][spec["delta_concordance"]] += 1
                    h_val = float(spec["displayed_height_mm"])
                    height_to_actions[h_val].append(str(spec["correct_action"]))
                    if spec["scenario"] == "S1":
                        s1_heights_by_cond[spec["condition"]].add(h_val)

                # Guard (b): pre-start public_round(started=False) MUST hide stimulus/feedback/height/panel.
                pub_ready = hri_mod.public_round(spec, started=False)
                leaked_pre = [k for k in pre_start_withheld if k in pub_ready]
                if leaked_pre or pub_ready.get("started") is not False:
                    pre_start_blinding_ok = False
                    _finding(
                        findings,
                        fid="C_HRI_PRESTART_LEAK",
                        severity="P0",
                        check="C",
                        message=f"public_round({pid} r={spec['round']}, started=False) leaked pre-start content: {leaked_pre}",
                    )

                pub = hri_mod.public_round(spec, started=True)
                pub_json = json.dumps(pub, ensure_ascii=False)

                for tok in forbidden_tokens:
                    if f'"{tok}"' in pub_json or tok in pub_json.lower():
                        _finding(
                            findings,
                            fid="C_HRI_FORBIDDEN_TOKEN",
                            severity="P0",
                            check="C",
                            message=f"public_round({pid} r={spec['round']}) leaked token '{tok}'",
                        )
                        break

                if leak_re.search(pub_json):
                    _finding(
                        findings,
                        fid="C_HRI_SCENARIO_VARIANT_LEAK",
                        severity="P0",
                        check="C",
                        message=f"public_round({pid} r={spec['round']}) leaked scenario/variant token",
                        detail=leak_re.findall(pub_json),
                    )

                for url in (pub.get("stimulus_url"), (pub.get("scene") or {}).get("stimulus_url")):
                    m = opaque_url_re.fullmatch(str(url or ""))
                    if m is None:
                        _finding(
                            findings,
                            fid="C_HRI_BAD_STIMULUS_URL",
                            severity="P0",
                            check="C",
                            message=f"Invalid opaque stimulus_url for {pid} r={spec['round']}: {url!r}",
                        )
                    else:
                        if not sample_opaque_url:
                            sample_opaque_url = str(url)
                        fname = hri_mod.resolve_stimulus_token(m.group(1))
                        if not fname or not (stimuli_dir / fname).is_file():
                            _finding(
                                findings,
                                fid="C_HRI_MISSING_STIMULUS_PNG",
                                severity="P0",
                                check="C",
                                message=f"Opaque stimulus URL {url} failed to resolve to an existing PNG",
                                detail=fname,
                            )

            for cond in ("C1", "C2"):
                if cond_conc_counts[cond]["concordant"] != 3 or cond_conc_counts[cond]["conflicting"] != 3:
                    _finding(
                        findings,
                        fid="C_HRI_CONCORDANCE_IMBALANCE",
                        severity="P0",
                        check="C",
                        message=f"{pid} condition {cond} concordance balance != 3+3",
                        detail=dict(cond_conc_counts[cond]),
                    )
                if s1_heights_by_cond[cond] != {60.0, 102.0}:
                    _finding(
                        findings,
                        fid="C_HRI_S1_HEIGHT_PAIR_MISSING",
                        severity="P0",
                        check="C",
                        message=f"{pid} condition {cond} missing matched S1 {{60, 102}} mm pair",
                        detail=sorted(s1_heights_by_cond[cond]),
                    )

            # Guard (d): height-only classifier strictly < 100% (<= 8/12) and each height maps to 2 opposite Oracle actions.
            if set(height_to_actions.keys()) != {60.0, 76.0, 102.0} or any(
                len(set(acts)) < 2 for acts in height_to_actions.values()
            ):
                _finding(
                    findings,
                    fid="C_HRI_HEIGHT_COUNTERPAIR_BROKEN",
                    severity="P0",
                    check="C",
                    message=f"{pid} does not map every height {{60, 76, 102}} mm to 2 opposite Oracle actions",
                    detail={str(k): sorted(set(v)) for k, v in height_to_actions.items()},
                )
            h_acc = sum(max(acts.count(a) for a in set(acts)) for acts in height_to_actions.values())
            max_height_only_acc = max(max_height_only_acc, h_acc)
            if h_acc > 8 or h_acc >= 12:
                _finding(
                    findings,
                    fid="C_HRI_HEIGHT_SHORTCUT_CEILING",
                    severity="P0",
                    check="C",
                    message=f"{pid} height-only classifier scored {h_acc}/12 (must be <= 8/12 and < 100%)",
                )

        # Verify web/app.js sessionStorage persistence for initialChoice
        app_js_ok = False
        if not app_js.is_file():
            _finding(findings, fid="C_HRI_APPJS_MISSING", severity="P0", check="C", message=f"Missing {app_js}")
        else:
            js_txt = app_js.read_text(encoding="utf-8")
            has_set = "sessionStorage.setItem" in js_txt
            has_get = "sessionStorage.getItem" in js_txt
            has_init = "initialChoice" in js_txt and "initialChoiceTimeS" in js_txt
            has_ready_card = "renderReadyCard" in js_txt
            app_js_ok = has_set and has_get and has_init and has_ready_card
            if not app_js_ok:
                _finding(
                    findings,
                    fid="C_HRI_SESSIONSTORAGE_MISSING",
                    severity="P0",
                    check="C",
                    message="web/app.js missing sessionStorage persistence or pre-start renderReadyCard",
                )

        # Guard (c): verify server.py returns HTTP 404 on direct, URL-encoded, and dot-segment /stimuli/*
        # and verify live /api/status hides stimulus/feedback/panel before /api/start.
        blocked_probe_statuses: dict[str, int] = {}
        opaque_200_status: int | None = None
        with tempfile.TemporaryDirectory() as tmpdir:
            class _QuietHandler(srv_mod.Handler):
                def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
                    return

            sess = hri_mod.StudySession(Path(tmpdir))
            st_pre = sess.status("P000")
            leaked_status_pre = [k for k in pre_start_withheld if k in st_pre]
            if leaked_status_pre or st_pre.get("state") != "ready" or st_pre.get("started") is not False:
                pre_start_blinding_ok = False
                _finding(
                    findings,
                    fid="C_HRI_STATUS_PRESTART_LEAK",
                    severity="P0",
                    check="C",
                    message=f"StudySession.status('P000') in ready state leaked pre-start content: {leaked_status_pre}",
                )

            _QuietHandler.session = sess
            httpd = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                lambda *a, **k: _QuietHandler(*a, directory=str(study_dir / "web"), **k),
            )
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                blocked_probes = (
                    "/stimuli/",
                    "/stimuli/S1_v0.png",
                    "/%73timuli/S1_v1.png",
                    "/%73timuli/manifest.json",
                    "/./stimuli/S1_v1.png",
                    "/stimuli%2fS1_v1.png",
                )
                for path in blocked_probes:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                            code = resp.status
                    except urllib.error.HTTPError as err:
                        code = err.code
                        err.close()
                    blocked_probe_statuses[path] = code
                    if code != 404:
                        _finding(
                            findings,
                            fid="C_HRI_STIMULI_BYPASS_NOT_404",
                            severity="P0",
                            check="C",
                            message=f"server.py returned HTTP {code} on {path} (expected 404)",
                        )

                if sample_opaque_url:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}{sample_opaque_url}", timeout=5) as resp:
                            opaque_200_status = resp.status
                            ctype = resp.headers.get("Content-Type", "")
                            body = resp.read()
                            if opaque_200_status != 200 or "image/png" not in ctype or not body.startswith(b"\x89PNG"):
                                _finding(
                                    findings,
                                    fid="C_HRI_OPAQUE_ROUTE_BAD",
                                    severity="P0",
                                    check="C",
                                    message=f"Opaque route {sample_opaque_url} failed PNG delivery check",
                                )
                    except Exception as exc:
                        _finding(
                            findings,
                            fid="C_HRI_OPAQUE_ROUTE_ERR",
                            severity="P0",
                            check="C",
                            message=f"Opaque route {sample_opaque_url} request failed: {exc}",
                        )
            finally:
                httpd.shutdown()
                httpd.server_close()

    return {
        "participants_tested": len(pids),
        "rounds_checked": checked_rounds,
        "pre_start_blinding_ok": pre_start_blinding_ok,
        "max_height_only_accuracy": f"{max_height_only_acc}/12",
        "app_js_session_storage_ok": app_js_ok,
        "http_blocked_stimuli_probes": blocked_probe_statuses,
        "http_opaque_stimulus_status": opaque_200_status,
    }


def check_d_frozen_and_sha256(
    repo_root: Path,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check D — Frozen-Directory & SHA-256 Integrity Gate."""
    manifest_stats: dict[str, dict[str, Any]] = {}
    total_files_verified = 0

    for rel_manifest in SHA256_MANIFESTS:
        mpath = repo_root / rel_manifest
        mkey = rel_manifest.as_posix()
        if not mpath.is_file():
            _finding(findings, fid="D_SHA_MANIFEST_MISSING", severity="P0", check="D", message=f"Missing SHA256SUMS manifest: {mkey}")
            manifest_stats[mkey] = {"exists": False, "checked": 0, "mismatches": 0}
            continue

        base_dir = mpath.parent
        checked = 0
        mismatches: list[str] = []
        for lineno, raw_line in enumerate(mpath.read_text(encoding="utf-8").splitlines(), 1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
            if not m:
                mismatches.append(f"line {lineno}: unparseable entry")
                continue
            expected_hex, rel_target = m.group(1).lower(), m.group(2).strip()
            target_path = base_dir / rel_target
            checked += 1
            if not target_path.is_file():
                mismatches.append(f"{rel_target}: MISSING")
                continue
            actual_hex = _sha256_file(target_path)
            if actual_hex != expected_hex:
                mismatches.append(f"{rel_target}: sha256 mismatch")

        total_files_verified += checked
        manifest_stats[mkey] = {"exists": True, "checked": checked, "mismatches": len(mismatches)}
        if mismatches:
            _finding(
                findings,
                fid="D_SHA256_MISMATCH",
                severity="P0",
                check="D",
                message=f"SHA256SUMS failed for {mkey} ({len(mismatches)} mismatch(es))",
                detail=mismatches[:10],
            )

    # Check git diff e8dafcc..HEAD --name-only AND uncommitted tracked modifications
    frozen_touched: list[str] = []
    git_checked = False
    try:
        diff_proc = subprocess.run(
            ["git", "diff", f"{FROZEN_BASE_REV}..HEAD", "--name-only"],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        wt_proc = subprocess.run(
            ["git", "diff", "--name-only"],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        git_checked = True
        changed = sorted(set(diff_proc.stdout.splitlines() + wt_proc.stdout.splitlines()))
        for path_str in changed:
            if any(path_str.startswith(prefix) for prefix in FROZEN_PREFIXES):
                frozen_touched.append(path_str)
        if frozen_touched:
            _finding(
                findings,
                fid="D_FROZEN_DIR_MODIFIED",
                severity="P0",
                check="D",
                message=f"Frozen Stage I directory touched since {FROZEN_BASE_REV}: {len(frozen_touched)} file(s)",
                detail=frozen_touched[:10],
            )
    except Exception as exc:
        _finding(findings, fid="D_GIT_DIFF_FAILED", severity="P0", check="D", message=f"git diff check failed: {exc}")

    return {
        "manifests_verified": len(SHA256_MANIFESTS),
        "total_files_hashed": total_files_verified,
        "manifests": manifest_stats,
        "git_frozen_check_ran": git_checked,
        "frozen_files_touched": frozen_touched,
    }


def check_e_run_tests(
    repo_root: Path,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check E — Optional regression test and legacy manuscript audit suite."""
    env = dict(**subprocess.os.environ)
    src_str = str(repo_root / "src")
    env["PYTHONPATH"] = f"{src_str}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_str

    commands: list[tuple[str, list[str]]] = [
        ("core_tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]),
        (
            "hri_study_tests",
            [sys.executable, "-m", "unittest", "discover", "-s", "paper/revision_20261126/study", "-p", "test_*.py", "-v"],
        ),
        ("hri_api_selftest", [sys.executable, "paper/revision_20261126/study/api_selftest.py"]),
        ("audit_draft_1130", [sys.executable, "scripts/audit_draft_1130.py"]),
        ("audit_v3_manuscript", [sys.executable, "scripts/audit_v3_manuscript.py"]),
    ]

    results: dict[str, dict[str, Any]] = {}
    for name, cmd in commands:
        proc = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        ran_m = re.search(r"Ran\s+(\d+)\s+test", combined)
        entry: dict[str, Any] = {
            "returncode": proc.returncode,
            "ok": proc.returncode == 0,
        }
        if ran_m:
            entry["tests_run"] = int(ran_m.group(1))
        if proc.returncode != 0:
            tail = "\n".join(combined.strip().splitlines()[-15:])
            entry["failure_tail"] = tail
            _finding(
                findings,
                fid=f"E_SUITE_FAILED_{name.upper()}",
                severity="P0",
                check="E",
                message=f"Suite '{name}' exited with code {proc.returncode}",
                detail=tail,
            )
        results[name] = entry
    return results


def check_f_render_qa(
    repo_root: Path,
    main_txt: str,
    render_qa_dir: Path,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check F — Render key Main PDF pages (Table 5, Fig. 4, Fig. 6, Table 7, Table 9) via pdftoppm."""
    main_pdf = repo_root / MAIN_PDF_REL
    if not main_pdf.is_file() or not main_txt:
        _finding(findings, fid="F_RENDER_NO_PDF", severity="P1", check="F", message="Cannot render QA pages without Main PDF")
        return {"rendered": {}}

    render_qa_dir.mkdir(parents=True, exist_ok=True)
    pages = main_txt.split("\x0c")

    targets: list[tuple[str, str]] = [
        ("table5", r"(?m)^\s*Table\s+5\s+[A-Z]"),
        ("fig4", r"(?m)^\s*Fig\.\s*4\s+[A-Z]"),
        ("fig6", r"(?m)^\s*Fig\.\s*6\s+[A-Z]"),
        ("table7", r"(?m)^\s*Table\s+7\s+[A-Z]"),
        ("table9", r"(?m)^\s*Table\s+9\s+[A-Z]"),
    ]

    rendered: dict[str, dict[str, Any]] = {}
    for tag, pattern in targets:
        page_num: int | None = None
        for idx, page_txt in enumerate(pages, 1):
            if re.search(pattern, page_txt):
                page_num = idx
                break
        if page_num is None:
            _finding(findings, fid=f"F_PAGE_NOT_FOUND_{tag.upper()}", severity="P1", check="F", message=f"Could not locate {tag} page for QA rendering")
            continue
        prefix = render_qa_dir / f"{tag}_p{page_num}"
        try:
            subprocess.run(
                ["pdftoppm", "-png", "-r", "150", "-singlefile", "-f", str(page_num), "-l", str(page_num), str(main_pdf), str(prefix)],
                check=True,
                capture_output=True,
                text=True,
            )
            out_png = Path(f"{prefix}.png")
            rendered[tag] = {"page": page_num, "png": str(out_png), "bytes": out_png.stat().st_size}
        except Exception as exc:
            _finding(findings, fid=f"F_RENDER_FAILED_{tag.upper()}", severity="P1", check="F", message=f"pdftoppm failed for {tag} p.{page_num}: {exc}")

    return {"output_dir": str(render_qa_dir), "rendered": rendered}


def run_audit(
    repo_root: Path = REPO_ROOT,
    *,
    strict: bool = False,
    run_tests: bool = False,
    render_qa_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all configured v5 package verification gates and return structured report."""
    findings: list[dict[str, Any]] = []

    check_a, main_txt, _ = check_a_pdf_and_xrefs(repo_root, findings)
    check_b = check_b_raw_jsonl_parity(repo_root, main_txt, findings)
    check_c = check_c_hri_anti_leakage(repo_root, findings)
    check_d = check_d_frozen_and_sha256(repo_root, findings)
    check_e = check_e_run_tests(repo_root, findings) if run_tests else {"skipped": True}
    check_f = check_f_render_qa(repo_root, main_txt, render_qa_dir, findings) if render_qa_dir is not None else {"skipped": True}

    p0_count = sum(1 for f in findings if f["severity"] == "P0")
    p1_count = sum(1 for f in findings if f["severity"] == "P1")
    ok = (p0_count == 0) and (not strict or p1_count == 0)

    return {
        "ok": ok,
        "strict": strict,
        "p0_count": p0_count,
        "p1_count": p1_count,
        "findings": findings,
        "checks": {
            "A_pdf_text_and_xrefs": check_a,
            "B_raw_jsonl_parity": check_b,
            "C_hri_anti_leakage": check_c,
            "D_frozen_and_sha256": check_d,
            "E_test_suite": check_e,
            "F_render_qa": check_f,
        },
    }


def format_summary_table(report: dict[str, Any]) -> str:
    """Format a concise ASCII summary table of check verdicts."""
    by_check: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in report["findings"]:
        by_check[f["check"]].append(f)

    rows = [
        ("A", "Compiled v5 PDF Text & Cross-Refs", True),
        ("B", "Raw JSONL -> PDF Numerical Parity", True),
        ("C", "HRI Anti-Leakage & Telemetry", True),
        ("D", "Frozen Dirs & 6x SHA256SUMS", True),
        ("E", "Tests & Legacy Manuscript Audits", not report["checks"]["E_test_suite"].get("skipped", False)),
        ("F", "Visual QA Page Renderer", not report["checks"]["F_render_qa"].get("skipped", False)),
    ]

    lines = [
        "+-------+--------------------------------------+----------+------+------+",
        "| Check | Gate                                 | Status   |  P0  |  P1  |",
        "+-------+--------------------------------------+----------+------+------+",
    ]
    for code, title, ran in rows:
        if not ran:
            lines.append(f"| {code:<5} | {title:<36} | SKIPPED  |   0  |   0  |")
            continue
        p0 = sum(1 for f in by_check[code] if f["severity"] == "P0")
        p1 = sum(1 for f in by_check[code] if f["severity"] == "P1")
        status = "PASS" if (p0 == 0 and p1 == 0) else ("FAIL(P0)" if p0 > 0 else "WARN(P1)")
        lines.append(f"| {code:<5} | {title:<36} | {status:<8} | {p0:>3}  | {p1:>3}  |")
    lines.append("+-------+--------------------------------------+----------+------+------+")
    verdict = "PASS" if report["ok"] else "FAIL"
    lines.append(
        f"VERDICT: {verdict} (strict={report['strict']}, p0_count={report['p0_count']}, p1_count={report['p1_count']})"
    )
    if report["findings"]:
        lines.append("Findings:")
        for f in report["findings"]:
            lines.append(f"  - [{f['severity']}] {f['id']}: {f['message']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-trust v5 Major Revision package audit gate.")
    parser.add_argument("--strict", action="store_true", help="Fail (exit 1) on any P1 finding in addition to P0.")
    parser.add_argument("--run-tests", action="store_true", help="Also execute core tests, HRI tests/selftest, and v1/v3 audits.")
    parser.add_argument("--render-qa", type=Path, default=None, help="Render key PDF QA pages to PNGs in this directory.")
    parser.add_argument("--json-only", action="store_true", help="Print only the machine-readable JSON report to stdout.")
    args = parser.parse_args(argv)

    report = run_audit(
        REPO_ROOT,
        strict=args.strict,
        run_tests=args.run_tests,
        render_qa_dir=args.render_qa,
    )
    if args.json_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_summary_table(report))
        print("\n--- JSON REPORT ---")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
