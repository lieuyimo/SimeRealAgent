"""Core domain types for the neuro-symbolic WebAR agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any


class Checkpoint(str, Enum):
    """Observation checkpoints within a single tube-transfer episode."""

    PRE_GRASP = "pre_grasp"
    POST_RELEASE = "post_release"


class Disposition(str, Enum):
    """Discrete symbolic dispositions presented to the remote operator."""

    PROCEED_CACHED = "proceed_cached"
    UPDATE_TARGET_AND_PROCEED = "update_target_and_proceed"
    ACCEPT_COMPLETE = "accept_complete"
    FLAG_MISPLACED = "flag_misplaced"
    HANDOFF_HUMAN = "handoff_human"


@dataclass(frozen=True)
class UserOrder:
    """Immutable user-specified target slot (0-based internal, 1-based UI)."""

    rack_id: str
    row: int
    col: int

    def __post_init__(self) -> None:
        if not (0 <= self.row < 5 and 0 <= self.col < 2):
            raise ValueError(f"Slot out of 5x2 bounds: ({self.row}, {self.col})")

    @property
    def hole_label(self) -> str:
        """Return 1-based UI label such as 'R3C1'."""
        return f"R{self.row + 1}C{self.col + 1}"

    @property
    def ui_id(self) -> str:
        """Return 1-based comma-separated ID such as '3,1'."""
        return f"{self.row + 1},{self.col + 1}"

    @property
    def slot_rc(self) -> tuple[int, int]:
        """Return 0-based (row, col) tuple."""
        return (self.row, self.col)

    @classmethod
    def from_label(cls, rack_id: str, label: str) -> "UserOrder":
        """Parse 'R3C1' or '3,1' (1-based) into a 0-based UserOrder."""
        m = re.match(r"^\s*R?(\d+)\s*[,C]\s*(\d+)\s*$", label, re.IGNORECASE)
        if not m:
            raise ValueError(f"Unrecognized hole label: {label!r}")
        return cls(rack_id=rack_id, row=int(m.group(1)) - 1, col=int(m.group(2)) - 1)


@dataclass(frozen=True)
class Hypothesis:
    """Plausible world interpretation over rack pose / tube slot."""

    state_id: str
    event_type: str
    slot_rc: tuple[int, int] | None
    rack_shifted: bool
    prob: float
    optimal_disposition: Disposition
    target_slot_rc: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize hypothesis for JSONL logging."""
        return {
            "state_id": self.state_id,
            "event_type": self.event_type,
            "slot_rc": list(self.slot_rc) if self.slot_rc is not None else None,
            "rack_shifted": self.rack_shifted,
            "prob": round(float(self.prob), 6),
            "optimal_disposition": self.optimal_disposition.value,
            "target_slot_rc": list(self.target_slot_rc) if self.target_slot_rc is not None else None,
        }


@dataclass(frozen=True)
class ObservationFeatures:
    """Visual features extracted from an authorized RGB/RGB-D view."""

    view_id: str
    blue_ratio: float
    orange_ratio: float
    rack_visible: bool
    tube_visible: bool
    occluded: bool
    candidate_slots: tuple[tuple[int, int], ...] = ()
    reg_p95_mm: float | None = None
    n_pose_solutions: int = 1
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize observation summary without leaking hidden ground truth."""
        return {
            "view_id": self.view_id,
            "blue_ratio": round(float(self.blue_ratio), 6),
            "orange_ratio": round(float(self.orange_ratio), 6),
            "rack_visible": bool(self.rack_visible),
            "tube_visible": bool(self.tube_visible),
            "occluded": bool(self.occluded),
            "candidate_slots": [list(rc) for rc in self.candidate_slots],
            "reg_p95_mm": self.reg_p95_mm,
            "n_pose_solutions": int(self.n_pose_solutions),
        }


@dataclass(frozen=True)
class ViewSpec:
    """Reachable auxiliary camera view specification with dev-calibrated visibility."""

    view_id: str
    p_vis: float
    c_move: float
    reachable: bool = True


@dataclass(frozen=True)
class RelookDecision:
    """Auditable pre-reveal decision produced by an agent or baseline policy."""

    checkpoint: Checkpoint
    should_relook: bool
    chosen_view: str | None
    r_now: float
    r_after_by_view: dict[str, float]
    c_move_by_view: dict[str, float]
    net_gain_by_view: dict[str, float]
    divergent_actions: tuple[Disposition, ...]
    plausible_hypotheses: tuple[Hypothesis, ...]
    recommended_action: Disposition
    reason: str
    policy_name: str = "evoi_agent"
