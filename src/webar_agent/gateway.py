"""Information-isolated observation gateway and causal JSONL audit logger."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .types import Checkpoint, ObservationFeatures, RelookDecision, UserOrder


class BudgetExhaustedError(RuntimeError):
    """Raised when an agent attempts to buy more relooks than its episode budget."""


class CausalProtocolError(RuntimeError):
    """Raised when a view is requested before logging the pre-reveal decision."""


class ObservationGateway:
    """Enforces information isolation and causal pre-reveal audit logging."""

    def __init__(
        self,
        episode_id: str,
        user_order: UserOrder,
        initial_obs: ObservationFeatures,
        hidden_views: dict[str, ObservationFeatures],
        budget: int = 1,
        log_path: str | Path | None = None,
    ) -> None:
        self.episode_id = str(episode_id)
        self.user_order = user_order
        self._initial_obs = initial_obs
        self._hidden_views = dict(hidden_views)
        self.budget = int(budget)
        self.relooks_used = 0
        self.revealed_views: list[str] = []
        self._pre_logged_checkpoints: set[Checkpoint] = set()
        self._seq = 0
        self.log_path = Path(log_path) if log_path is not None else None
        self.records: list[dict[str, Any]] = []

    def observe_initial(self) -> ObservationFeatures:
        """Return only the initial observation (front view)."""
        return self._initial_obs

    def available_views(self) -> tuple[str, ...]:
        """Return names of auxiliary views (without revealing their contents)."""
        return tuple(self._hidden_views.keys())

    def _emit(self, payload: dict[str, Any]) -> None:
        self._seq += 1
        entry = {
            "seq": self._seq,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "episode_id": self.episode_id,
            **payload,
        }
        self.records.append(entry)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def log_decision_before_reveal(self, decision: RelookDecision) -> dict[str, Any]:
        """Log EVOI/baseline decision strictly before any hidden view is revealed."""
        self._pre_logged_checkpoints.add(decision.checkpoint)
        payload = {
            "phase": "pre_reveal",
            "policy": decision.policy_name,
            "checkpoint": decision.checkpoint.value,
            "user_target": {
                "rack_id": self.user_order.rack_id,
                "row": self.user_order.row,
                "col": self.user_order.col,
                "label": self.user_order.hole_label,
            },
            "candidates": [h.to_dict() for h in decision.plausible_hypotheses],
            "divergent_actions": [d.value for d in decision.divergent_actions],
            "r_now": round(float(decision.r_now), 6),
            "r_after_by_view": {
                k: round(float(v), 6) for k, v in decision.r_after_by_view.items()
            },
            "c_move_by_view": {
                k: round(float(v), 6) for k, v in decision.c_move_by_view.items()
            },
            "net_gain_by_view": {
                k: round(float(v), 6) for k, v in decision.net_gain_by_view.items()
            },
            "decision": "relook" if decision.should_relook else "skip",
            "approved_view": decision.chosen_view,
            "recommended_action": decision.recommended_action.value,
            "budget_before": self.budget,
            "reason": decision.reason,
        }
        self._emit(payload)
        return self.records[-1]

    def request_relook(
        self, view_id: str, decision: RelookDecision
    ) -> ObservationFeatures:
        """Reveal a single hidden view only if pre-logged and budget permits."""
        if decision.checkpoint not in self._pre_logged_checkpoints:
            raise CausalProtocolError(
                f"log_decision_before_reveal must be called before request_relook({view_id!r})"
            )
        if not decision.should_relook or decision.chosen_view != view_id:
            raise CausalProtocolError(
                f"Relook view {view_id!r} does not match logged decision ({decision.chosen_view!r})"
            )
        if self.budget <= 0:
            raise BudgetExhaustedError(
                f"Episode {self.episode_id} relook budget exhausted; cannot reveal {view_id!r}"
            )
        if view_id not in self._hidden_views:
            raise KeyError(f"Unknown auxiliary view {view_id!r}")

        self.budget -= 1
        self.relooks_used += 1
        self.revealed_views.append(view_id)
        obs = self._hidden_views[view_id]
        self._emit(
            {
                "phase": "post_reveal",
                "policy": decision.policy_name,
                "checkpoint": decision.checkpoint.value,
                "revealed_view": view_id,
                "budget_after": self.budget,
                "observation": obs.to_dict(),
            }
        )
        return obs
