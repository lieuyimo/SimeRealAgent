"""Unified pure-stdlib experiment logger for the 11/21-11/28 single-tube WebAR pilot."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any

from webar_bbo.protocol import SchemaValidationError


class PilotSourceBackend(str, Enum):
    AUTOBIO_SIM = "autobio_sim"
    CAMERA_OBLIQUE = "camera_oblique"
    AUTOBIO_CAMERA_BENCH = "autobio_camera_bench"
    PYTHON_SURROGATE = "python_surrogate"


class PilotFailedStage(str, Enum):
    NONE = "none"
    APPROACH = "approach"
    GRASP = "grasp"
    LIFT = "lift"
    TRANSPORT = "transport"
    INSERT = "insert"


class PilotActionType(str, Enum):
    INITIAL = "initial"
    SWEEP = "sweep"
    REVERIFY = "reverify"
    REALIGN = "realign"
    REPICK = "repick"


PILOT_CSV_COLUMNS: tuple[str, ...] = (
    "trial_id",
    "date",
    "source_backend",
    "tube_id",
    "target_slot",
    "grasp_height_mm",
    "failed_stage",
    "approach_ok",
    "tube_slipped",
    "stable_insert",
    "human_time_sec",
    "sim_count",
    "action_taken",
    "true_height_mm",
    "system_est_height_mm",
    "pointing_error_mm",
    "abs_error_mm",
    "raw_score",
    "trajectory_path",
    "notes",
)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _parse_bool(raw: Any, field_name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in {"true", "1", "yes", "y"}:
            return True
        if norm in {"false", "0", "no", "n"}:
            return False
    raise SchemaValidationError(f"Field '{field_name}' must be boolean, got {raw!r}")


def _parse_opt_float(raw: Any, field_name: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if s == "":
            return None
        try:
            val = float(s)
        except ValueError as exc:
            raise SchemaValidationError(f"Field '{field_name}' must be float or empty, got {raw!r}") from exc
    elif _is_finite_number(raw):
        val = float(raw)
    else:
        raise SchemaValidationError(f"Field '{field_name}' must be numeric, got {raw!r}")
    if not math.isfinite(val):
        raise SchemaValidationError(f"Field '{field_name}' must be finite, got {val!r}")
    return val


def _parse_opt_str(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    return s if s else None


@dataclass
class PilotTrialRecord:
    trial_id: str
    date: str
    source_backend: PilotSourceBackend
    tube_id: str
    target_slot: str
    grasp_height_mm: float | None = None
    failed_stage: PilotFailedStage = PilotFailedStage.NONE
    approach_ok: bool = True
    tube_slipped: bool = False
    stable_insert: bool = True
    human_time_sec: float = 0.0
    sim_count: int = 0
    action_taken: PilotActionType = PilotActionType.INITIAL
    true_height_mm: float | None = None
    system_est_height_mm: float | None = None
    pointing_error_mm: float | None = None
    abs_error_mm: float | None = None
    raw_score: float | None = None
    trajectory_path: str | None = None
    notes: str = ""

    @property
    def is_success(self) -> bool:
        return (
            self.failed_stage == PilotFailedStage.NONE
            and self.approach_ok
            and not self.tube_slipped
            and self.stable_insert
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "date": self.date,
            "source_backend": self.source_backend.value,
            "tube_id": self.tube_id,
            "target_slot": self.target_slot,
            "grasp_height_mm": self.grasp_height_mm,
            "failed_stage": self.failed_stage.value,
            "approach_ok": self.approach_ok,
            "tube_slipped": self.tube_slipped,
            "stable_insert": self.stable_insert,
            "human_time_sec": self.human_time_sec,
            "sim_count": self.sim_count,
            "action_taken": self.action_taken.value,
            "true_height_mm": self.true_height_mm,
            "system_est_height_mm": self.system_est_height_mm,
            "pointing_error_mm": self.pointing_error_mm,
            "abs_error_mm": self.abs_error_mm,
            "raw_score": self.raw_score,
            "trajectory_path": self.trajectory_path,
            "notes": self.notes,
        }

    def to_csv_row(self) -> dict[str, str]:
        d = self.to_dict()
        row: dict[str, str] = {}
        for col in PILOT_CSV_COLUMNS:
            val = d[col]
            if val is None:
                row[col] = ""
            elif isinstance(val, bool):
                row[col] = "true" if val else "false"
            else:
                row[col] = str(val)
        return row

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PilotTrialRecord:
        try:
            rec = cls(
                trial_id=str(data["trial_id"]).strip(),
                date=str(data["date"]).strip(),
                source_backend=PilotSourceBackend(data["source_backend"]),
                tube_id=str(data["tube_id"]).strip(),
                target_slot=str(data["target_slot"]).strip(),
                grasp_height_mm=_parse_opt_float(data.get("grasp_height_mm"), "grasp_height_mm"),
                failed_stage=PilotFailedStage(data.get("failed_stage", "none")),
                approach_ok=_parse_bool(data.get("approach_ok", True), "approach_ok"),
                tube_slipped=_parse_bool(data.get("tube_slipped", False), "tube_slipped"),
                stable_insert=_parse_bool(data.get("stable_insert", True), "stable_insert"),
                human_time_sec=float(data.get("human_time_sec", 0.0)),
                sim_count=int(data.get("sim_count", 0)),
                action_taken=PilotActionType(data.get("action_taken", "initial")),
                true_height_mm=_parse_opt_float(data.get("true_height_mm"), "true_height_mm"),
                system_est_height_mm=_parse_opt_float(
                    data.get("system_est_height_mm"), "system_est_height_mm"
                ),
                pointing_error_mm=_parse_opt_float(data.get("pointing_error_mm"), "pointing_error_mm"),
                abs_error_mm=_parse_opt_float(data.get("abs_error_mm"), "abs_error_mm"),
                raw_score=_parse_opt_float(data.get("raw_score"), "raw_score"),
                trajectory_path=_parse_opt_str(data.get("trajectory_path")),
                notes=str(data.get("notes") or ""),
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise SchemaValidationError(f"Invalid PilotTrialRecord payload: {exc}") from exc
        return validate_pilot_trial(rec)

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> PilotTrialRecord:
        return cls.from_dict(dict(row))


def validate_pilot_trial(record: PilotTrialRecord) -> PilotTrialRecord:
    """Validate pilot trial fields and compute camera pointing errors automatically."""
    if not record.trial_id or not record.trial_id.strip():
        raise SchemaValidationError("trial_id must be non-empty")
    if not record.date or not record.date.strip():
        raise SchemaValidationError("date must be non-empty")
    if not record.tube_id or not record.tube_id.strip():
        raise SchemaValidationError("tube_id must be non-empty")
    if not record.target_slot or not record.target_slot.strip():
        raise SchemaValidationError("target_slot must be non-empty")
    if not isinstance(record.source_backend, PilotSourceBackend):
        record.source_backend = PilotSourceBackend(record.source_backend)
    if not isinstance(record.failed_stage, PilotFailedStage):
        record.failed_stage = PilotFailedStage(record.failed_stage)
    if not isinstance(record.action_taken, PilotActionType):
        record.action_taken = PilotActionType(record.action_taken)

    if not _is_finite_number(record.human_time_sec) or record.human_time_sec < 0.0:
        raise SchemaValidationError(f"human_time_sec must be >= 0, got {record.human_time_sec}")
    if isinstance(record.sim_count, bool) or not isinstance(record.sim_count, int) or record.sim_count < 0:
        raise SchemaValidationError(f"sim_count must be integer >= 0, got {record.sim_count}")

    if record.source_backend in (
        PilotSourceBackend.AUTOBIO_SIM,
        PilotSourceBackend.PYTHON_SURROGATE,
    ):
        if record.grasp_height_mm is None or not _is_finite_number(record.grasp_height_mm) or record.grasp_height_mm < 0.0:
            raise SchemaValidationError(
                f"{record.source_backend.value} trials require grasp_height_mm >= 0"
            )
    elif record.grasp_height_mm is not None and (
        not _is_finite_number(record.grasp_height_mm) or record.grasp_height_mm < 0.0
    ):
        raise SchemaValidationError(f"grasp_height_mm must be >= 0 when provided, got {record.grasp_height_mm}")

    if record.source_backend in (
        PilotSourceBackend.CAMERA_OBLIQUE,
        PilotSourceBackend.AUTOBIO_CAMERA_BENCH,
    ):
        backend_lbl = record.source_backend.value
        if (
            record.true_height_mm is None
            or not _is_finite_number(record.true_height_mm)
            or record.true_height_mm < 0.0
        ):
            raise SchemaValidationError(f"{backend_lbl} trials require true_height_mm >= 0")
        if (
            record.system_est_height_mm is None
            or not _is_finite_number(record.system_est_height_mm)
            or record.system_est_height_mm < 0.0
        ):
            raise SchemaValidationError(f"{backend_lbl} trials require system_est_height_mm >= 0")
        err = round(float(record.system_est_height_mm) - float(record.true_height_mm), 4)
        record.pointing_error_mm = err
        record.abs_error_mm = round(abs(err), 4)
    elif record.true_height_mm is not None and record.system_est_height_mm is not None:
        if not _is_finite_number(record.true_height_mm) or record.true_height_mm < 0.0:
            raise SchemaValidationError(f"true_height_mm must be >= 0, got {record.true_height_mm}")
        if not _is_finite_number(record.system_est_height_mm) or record.system_est_height_mm < 0.0:
            raise SchemaValidationError(f"system_est_height_mm must be >= 0, got {record.system_est_height_mm}")
        err = round(float(record.system_est_height_mm) - float(record.true_height_mm), 4)
        record.pointing_error_mm = err
        record.abs_error_mm = round(abs(err), 4)

    if record.raw_score is not None and not _is_finite_number(record.raw_score):
        raise SchemaValidationError(f"raw_score must be finite, got {record.raw_score}")

    return record


def read_pilot_trials_jsonl(path: Path) -> list[PilotTrialRecord]:
    if not path.is_file():
        return []
    records: list[PilotTrialRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            records.append(PilotTrialRecord.from_dict(raw))
    return records


def read_pilot_trials_csv(path: Path) -> list[PilotTrialRecord]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return []
        if tuple(reader.fieldnames) != PILOT_CSV_COLUMNS:
            raise SchemaValidationError(
                f"Unexpected CSV header in {path}: {reader.fieldnames} != {list(PILOT_CSV_COLUMNS)}"
            )
        return [PilotTrialRecord.from_csv_row(row) for row in reader]


def init_pilot_log_files(csv_path: Path, jsonl_path: Path, force: bool = False) -> None:
    """Create clean header-only CSV and empty JSONL pilot log files (zero fabricated rows)."""
    if not force:
        existing_csv = read_pilot_trials_csv(csv_path) if csv_path.is_file() else []
        existing_jsonl = read_pilot_trials_jsonl(jsonl_path) if jsonl_path.is_file() else []
        if existing_csv or existing_jsonl:
            raise FileExistsError(
                f"Refusing to overwrite non-empty pilot log ({len(existing_csv)} CSV / {len(existing_jsonl)} JSONL rows); use force=True"
            )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(PILOT_CSV_COLUMNS))
        writer.writeheader()
    jsonl_path.write_text("", encoding="utf-8")


def append_pilot_trial(
    record: PilotTrialRecord,
    csv_path: Path,
    jsonl_path: Path,
) -> PilotTrialRecord:
    """Validate and append one pilot trial consistently to both CSV and JSONL logs."""
    validated = validate_pilot_trial(record)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(PILOT_CSV_COLUMNS))
            writer.writeheader()
    if not jsonl_path.is_file():
        jsonl_path.write_text("", encoding="utf-8")

    existing = read_pilot_trials_jsonl(jsonl_path)
    if any(r.trial_id == validated.trial_id for r in existing):
        raise SchemaValidationError(f"Duplicate trial_id '{validated.trial_id}' in {jsonl_path}")

    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(validated.to_dict(), sort_keys=False) + "\n")

    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(PILOT_CSV_COLUMNS))
        writer.writerow(validated.to_csv_row())

    return validated


@dataclass
class PilotSummaryReport:
    sim_backend: PilotSourceBackend
    camera_backend: PilotSourceBackend
    total_records: int
    sim_trial_count: int
    sim_success_count: int
    sim_failure_count: int
    camera_trial_count: int
    open_source_camera_trial_count: int
    surrogate_trial_count: int
    failed_stage_counts: dict[str, int]
    total_sim_count: int
    total_sim_human_time_sec: float
    feasible_min_mm: float | None
    feasible_max_mm: float | None
    delta_h_sens_mm: float | None
    nearest_fail_gap_mm: float | None
    mean_signed_error_mm: float | None
    mean_abs_error_mm: float | None
    std_abs_error_mm: float | None
    min_abs_error_mm: float | None
    max_abs_error_mm: float | None
    total_camera_human_time_sec: float
    camera_action_stats: dict[str, dict[str, float | int]]
    magnitude_ratio: float | None
    magnitude_assessment: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sim_backend"] = self.sim_backend.value
        d["camera_backend"] = self.camera_backend.value
        return d


def summarize_pilot_trials(
    records: list[PilotTrialRecord],
    sim_backend: PilotSourceBackend = PilotSourceBackend.AUTOBIO_SIM,
    camera_backend: PilotSourceBackend = PilotSourceBackend.CAMERA_OBLIQUE,
) -> PilotSummaryReport:
    """Summarize sim sensitivity width delta_h_sens vs camera error delta_click without fabrication."""
    if sim_backend not in (
        PilotSourceBackend.AUTOBIO_SIM,
        PilotSourceBackend.PYTHON_SURROGATE,
    ):
        raise SchemaValidationError("sim_backend must be autobio_sim or python_surrogate")
    if camera_backend not in (
        PilotSourceBackend.CAMERA_OBLIQUE,
        PilotSourceBackend.AUTOBIO_CAMERA_BENCH,
    ):
        raise SchemaValidationError("camera_backend must be camera_oblique or autobio_camera_bench")

    sim_records = [r for r in records if r.source_backend == sim_backend]
    cam_records = [r for r in records if r.source_backend == camera_backend]
    open_source_cam_count = sum(
        1 for r in records if r.source_backend == PilotSourceBackend.AUTOBIO_CAMERA_BENCH
    )
    surrogate_count = sum(1 for r in records if r.source_backend == PilotSourceBackend.PYTHON_SURROGATE)

    stage_counts: dict[str, int] = {}
    for r in sim_records:
        key = r.failed_stage.value
        stage_counts[key] = stage_counts.get(key, 0) + 1

    succ_heights = sorted(
        float(r.grasp_height_mm)
        for r in sim_records
        if r.is_success and r.grasp_height_mm is not None
    )
    fail_heights = sorted(
        float(r.grasp_height_mm)
        for r in sim_records
        if not r.is_success and r.grasp_height_mm is not None
    )

    sim_success_count = sum(1 for r in sim_records if r.is_success)
    sim_failure_count = len(sim_records) - sim_success_count
    total_sim_count = sum(r.sim_count for r in sim_records)
    total_sim_human_time = round(sum(r.human_time_sec for r in sim_records), 4)

    feasible_min: float | None = succ_heights[0] if succ_heights else None
    feasible_max: float | None = succ_heights[-1] if succ_heights else None
    delta_h_sens: float | None = None
    if len(succ_heights) >= 2:
        span = round(feasible_max - feasible_min, 4)  # type: ignore[operator]
        if span > 0.0:
            delta_h_sens = span

    nearest_fail_gap: float | None = None
    if succ_heights and fail_heights:
        gaps = [abs(sh - fh) for sh in succ_heights for fh in fail_heights]
        nearest_fail_gap = round(min(gaps), 4)

    signed_errs = [float(r.pointing_error_mm) for r in cam_records if r.pointing_error_mm is not None]
    abs_errs = [float(r.abs_error_mm) for r in cam_records if r.abs_error_mm is not None]
    total_cam_human_time = round(sum(r.human_time_sec for r in cam_records), 4)

    mean_signed: float | None = None
    mean_abs: float | None = None
    std_abs: float | None = None
    min_abs: float | None = None
    max_abs: float | None = None
    if abs_errs:
        mean_signed = round(sum(signed_errs) / len(signed_errs), 4)
        mean_abs = round(sum(abs_errs) / len(abs_errs), 4)
        var = sum((x - mean_abs) ** 2 for x in abs_errs) / len(abs_errs)
        std_abs = round(math.sqrt(var), 4)
        min_abs = round(min(abs_errs), 4)
        max_abs = round(max(abs_errs), 4)

    action_stats: dict[str, dict[str, float | int]] = {}
    for action_name in sorted({r.action_taken.value for r in cam_records}):
        grp = [r for r in cam_records if r.action_taken.value == action_name and r.abs_error_mm is not None]
        if grp:
            vals = [float(r.abs_error_mm) for r in grp]  # type: ignore[arg-type]
            mean_v = round(sum(vals) / len(vals), 4)
            action_stats[action_name] = {
                "count": len(vals),
                "mean_abs_error_mm": mean_v,
                "max_abs_error_mm": round(max(vals), 4),
            }

    ratio: float | None = None
    assessment = "insufficient_data"
    if mean_abs is not None and delta_h_sens is not None and delta_h_sens > 0.0:
        ratio = round(mean_abs / delta_h_sens, 3)
        if ratio < 0.25:
            assessment = "pointing_smaller_than_margin"
        elif ratio <= 4.0:
            assessment = "comparable_order"
        else:
            assessment = "pointing_exceeds_margin"

    return PilotSummaryReport(
        sim_backend=sim_backend,
        camera_backend=camera_backend,
        total_records=len(records),
        sim_trial_count=len(sim_records),
        sim_success_count=sim_success_count,
        sim_failure_count=sim_failure_count,
        camera_trial_count=len(cam_records),
        open_source_camera_trial_count=open_source_cam_count,
        surrogate_trial_count=surrogate_count,
        failed_stage_counts=stage_counts,
        total_sim_count=total_sim_count,
        total_sim_human_time_sec=total_sim_human_time,
        feasible_min_mm=feasible_min,
        feasible_max_mm=feasible_max,
        delta_h_sens_mm=delta_h_sens,
        nearest_fail_gap_mm=nearest_fail_gap,
        mean_signed_error_mm=mean_signed,
        mean_abs_error_mm=mean_abs,
        std_abs_error_mm=std_abs,
        min_abs_error_mm=min_abs,
        max_abs_error_mm=max_abs,
        total_camera_human_time_sec=total_cam_human_time,
        camera_action_stats=action_stats,
        magnitude_ratio=ratio,
        magnitude_assessment=assessment,
    )


def _tex_bool(val: bool) -> str:
    return "Yes" if val else "No"


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def render_pilot_latex_tables(
    records: list[PilotTrialRecord],
    sim_backend: PilotSourceBackend = PilotSourceBackend.AUTOBIO_SIM,
    camera_backend: PilotSourceBackend = PilotSourceBackend.CAMERA_OBLIQUE,
) -> str:
    """Render pure-ASCII Springer sn-jnl Tables 4 and 5 from logged trials without fabrication."""
    summary = summarize_pilot_trials(
        records, sim_backend=sim_backend, camera_backend=camera_backend
    )
    sim_records = sorted(
        (r for r in records if r.source_backend == sim_backend),
        key=lambda r: (float(r.grasp_height_mm or 0.0), r.trial_id),
    )

    lines: list[str] = [
        "% Auto-generated from unified pilot experiment logs (zero fabricated entries)",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Preliminary 1D \texttt{grasp\_height} Sensitivity Sweep (Single Tube, Single Target Slot)}\label{tab:pilot_sweep}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}c c c c l c c@{}}",
        r"\toprule",
        r"\texttt{grasp\_height} (mm) & Approach OK? & Tube Slipped? & Stable Insert? & \texttt{failed\_stage} & \texttt{sim\_count} & \texttt{human\_time} (s) \\",
        r"\midrule",
    ]
    if not sim_records:
        lines.append(
            r"$[$No executed trials logged$]$ & [TBD] & [TBD] & [TBD] & \texttt{[Pending]} & [TBD] & [TBD] \\"
        )
    else:
        for r in sim_records:
            gh = f"{r.grasp_height_mm:.1f}" if r.grasp_height_mm is not None else "N/A"
            lines.append(
                f"{gh} & {_tex_bool(r.approach_ok)} & {_tex_bool(r.tube_slipped)} & "
                f"{_tex_bool(r.stable_insert)} & \\texttt{{{_tex_escape(r.failed_stage.value)}}} & "
                f"{r.sim_count} & {r.human_time_sec:.1f} \\\\"
            )

    if summary.delta_h_sens_mm is not None:
        margin_txt = (
            f"[{summary.feasible_min_mm:.1f}, {summary.feasible_max_mm:.1f}] mm "
            f"(width = {summary.delta_h_sens_mm:.1f} mm"
            + (
                f", nearest fail gap = {summary.nearest_fail_gap_mm:.1f} mm)"
                if summary.nearest_fail_gap_mm is not None
                else ")"
            )
        )
    elif summary.feasible_min_mm is not None:
        margin_txt = f"Single feasible point at {summary.feasible_min_mm:.1f} mm (width pending >=2 successes)"
    else:
        margin_txt = "[Pending: fewer than 1 succeeding height]"

    lines.extend([
        r"\midrule",
        rf"\multicolumn{{7}}{{@{{}}l}}{{\textbf{{Derived sensitivity margin $\Delta h_{{\text{{sens}}}}$:}} {margin_txt}}} \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Physical Magnitude Comparison: WebAR Oblique-Camera Pointing Bias ($\delta_{\text{click}}$) vs.\ Grasp Sensitivity ($\Delta h_{\text{sens}}$)}\label{tab:pilot_magnitude}",
        r"\footnotesize",
        r"\begin{tabularx}{\textwidth}{@{}l c c c >{\raggedright\arraybackslash}X@{}}",
        r"\toprule",
        r"Measurement Item & Trials ($N$) & Mean Error / Margin (mm) & Std / Range (mm) & Pilot Status / Action Note \\",
        r"\midrule",
    ])

    if summary.camera_trial_count > 0 and summary.mean_abs_error_mm is not None:
        cam_range = (
            f"{summary.std_abs_error_mm:.2f} / [{summary.min_abs_error_mm:.2f}, {summary.max_abs_error_mm:.2f}]"
        )
        lines.append(
            f"Oblique-cam pointing $\\delta_{{\\text{{click}}}}$ & {summary.camera_trial_count} & "
            f"{summary.mean_abs_error_mm:.2f} & {cam_range} & Empty graduated tube ($|\\hat{{h}}_{{\\text{{sys}}}} - h_{{\\text{{true}}}}|$) \\\\"
        )
    else:
        lines.append(
            r"Oblique-cam pointing $\delta_{\text{click}}$ & 0 & [Pending] & [Pending] & Empty graduated tube ($|\hat{h}_{\text{sys}} - h_{\text{true}}|$) \\"
        )

    if "realign" in summary.camera_action_stats or "repick" in summary.camera_action_stats:
        parts: list[str] = []
        tot_act = 0
        for act in ("realign", "repick"):
            if act in summary.camera_action_stats:
                st = summary.camera_action_stats[act]
                tot_act += int(st["count"])
                parts.append(f"\\texttt{{{act}}}: {st['mean_abs_error_mm']:.2f} mm (n={st['count']})")
        act_note = "; ".join(parts)
        lines.append(
            f"Recovery: \\texttt{{realign}} vs.\\ \\texttt{{repick}} & {tot_act} & See notes & --- & {act_note} \\\\"
        )
    else:
        lines.append(
            r"Recovery: \texttt{realign} vs.\ \texttt{repick} & 0 & [Pending] & [Pending] & Camera re-alignment vs.\ WebAR re-pick \\"
        )

    if summary.delta_h_sens_mm is not None:
        sens_rng = f"[{summary.feasible_min_mm:.1f}, {summary.feasible_max_mm:.1f}]"
        lines.append(
            f"1D grasp sensitivity $\\Delta h_{{\\text{{sens}}}}$ & {summary.sim_trial_count} & "
            f"{summary.delta_h_sens_mm:.2f} & {sens_rng} & Succ={summary.sim_success_count}, Fail={summary.sim_failure_count} \\\\"
        )
    else:
        lines.append(
            f"1D grasp sensitivity $\\Delta h_{{\\text{{sens}}}}$ & {summary.sim_trial_count} & [Pending] & [Pending] & "
            f"Succ={summary.sim_success_count}, Fail={summary.sim_failure_count} \\\\"
        )

    ratio_str = f"{summary.magnitude_ratio:.3f}" if summary.magnitude_ratio is not None else "[Pending]"
    assess_str = _tex_escape(summary.magnitude_assessment)
    lines.extend([
        r"\midrule",
        f"Magnitude ratio $\\delta_{{\\text{{click}}}} / \\Delta h_{{\\text{{sens}}}}$ & --- & {ratio_str} & --- & Assessment: \\texttt{{{assess_str}}} \\\\",
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"
