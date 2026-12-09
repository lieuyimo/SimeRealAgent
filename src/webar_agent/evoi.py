"""EVOI active-disambiguation decision engine and baseline policies."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from .types import (
    Checkpoint,
    Disposition,
    Hypothesis,
    RelookDecision,
    ViewSpec,
)

DEFAULT_LOSS: dict[str, float] = {
    "correct": 0.0,
    "false_accept": 1.0,
    "wrong_slot": 0.65,
    # Must remain strictly below min_{p} Bayes risk suprema (~0.266 at PRE_GRASP, ~0.310 at POST_RELEASE)
    # so HANDOFF_HUMAN occupies a non-empty safety region instead of being mathematically dominated.
    "handoff_human": 0.24,
    "false_alarm": 0.45,
}


def shannon_entropy(hyps: Sequence[Hypothesis]) -> float:
    """Compute Shannon entropy (in bits) of hypothesis distribution."""
    h_val = 0.0
    for hyp in hyps:
        if hyp.prob > 1e-12:
            h_val -= hyp.prob * math.log2(hyp.prob)
    return float(h_val)


def disposition_loss(
    action: Disposition,
    hyp_optimal: Disposition,
    loss_cfg: Mapping[str, float] | None = None,
) -> float:
    """Evaluate asymmetric decision loss L(action, true_optimal_disposition)."""
    cfg = DEFAULT_LOSS if loss_cfg is None else loss_cfg
    if action == hyp_optimal:
        return float(cfg["correct"])
    if action == Disposition.HANDOFF_HUMAN:
        return float(cfg["handoff_human"])

    if action == Disposition.ACCEPT_COMPLETE and hyp_optimal == Disposition.FLAG_MISPLACED:
        return float(cfg["false_accept"])
    if action == Disposition.PROCEED_CACHED and hyp_optimal == Disposition.UPDATE_TARGET_AND_PROCEED:
        return float(cfg["wrong_slot"])
    if action in (Disposition.FLAG_MISPLACED, Disposition.UPDATE_TARGET_AND_PROCEED) and hyp_optimal in (
        Disposition.ACCEPT_COMPLETE,
        Disposition.PROCEED_CACHED,
    ):
        return float(cfg["false_alarm"])
    return float(cfg.get("wrong_slot", cfg["false_accept"]))


def _candidate_dispositions(hyps: Sequence[Hypothesis]) -> list[Disposition]:
    opts = {h.optimal_disposition for h in hyps}
    opts.add(Disposition.HANDOFF_HUMAN)
    return sorted(opts, key=lambda d: d.value)


def expected_risk(
    hyps: Sequence[Hypothesis],
    action: Disposition,
    loss_cfg: Mapping[str, float] | None = None,
) -> float:
    """Compute E_{h ~ b}[L(action, optimal(h))]."""
    return float(
        sum(h.prob * disposition_loss(action, h.optimal_disposition, loss_cfg) for h in hyps)
    )


def best_disposition(
    hyps: Sequence[Hypothesis],
    loss_cfg: Mapping[str, float] | None = None,
) -> tuple[Disposition, float]:
    """Select Bayes-optimal disposition minimizing expected decision risk."""
    best_act: Disposition | None = None
    best_risk = float("inf")
    for act in _candidate_dispositions(hyps):
        r = expected_risk(hyps, act, loss_cfg)
        if r < best_risk - 1e-12:
            best_risk = r
            best_act = act
    assert best_act is not None
    return best_act, float(best_risk)


def expected_post_obs_risk(
    hyps: Sequence[Hypothesis],
    p_vis: float,
    obs_error_rate: float = 0.0,
    loss_cfg: Mapping[str, float] | None = None,
) -> float:
    """Compute one-step observation-marginalized posterior Bayes risk R_after(b, v).

    Uses symmetric confusion channel P(o=j | s=i) = 1 - eps if i == j else eps / (K - 1)
    and algebraic Bayes-risk identity P(o|b) * E_{b'(.|o)}[L] = sum_s b(s) P(o|s) L(a, s).
    """
    best_act, r_now = best_disposition(hyps, loss_cfg)
    del best_act
    k_states = len(hyps)
    p_v = max(0.0, min(1.0, float(p_vis)))
    if k_states <= 1 or r_now <= 1e-12:
        return float(r_now)
    eps = max(0.0, min(1.0 - 1.0 / k_states, float(obs_error_rate)))
    if eps <= 1e-12:
        return float((1.0 - p_v) * r_now)

    p_diag = 1.0 - eps
    p_off = eps / float(k_states - 1)
    actions = _candidate_dispositions(hyps)
    e_post_risk = 0.0
    for o_idx in range(k_states):
        min_a_risk = float("inf")
        for act in actions:
            r_ao = 0.0
            for s_idx, hyp in enumerate(hyps):
                p_os = p_diag if s_idx == o_idx else p_off
                r_ao += hyp.prob * p_os * disposition_loss(act, hyp.optimal_disposition, loss_cfg)
            if r_ao < min_a_risk:
                min_a_risk = r_ao
        e_post_risk += min_a_risk
    return float((1.0 - p_v) * r_now + p_v * e_post_risk)


def compute_evoi(
    hyps: Sequence[Hypothesis],
    view_specs: Sequence[ViewSpec],
    loss_cfg: Mapping[str, float] | None = None,
    plausible_thresh: float = 0.0,
    use_plausible_gate: bool = False,
    obs_error_rate: float = 0.0,
) -> dict:
    """Compute one-step observation-marginalized Bayesian EVOI per reachable view.

    Note: Exact Eq. (2)-(3) preserve every hypothesis without hard truncation
    (`use_plausible_gate=False`); `use_plausible_gate=True` is retained strictly
    for ablating the legacy per-hypothesis threshold rule.
    """
    best_act, r_now = best_disposition(hyps, loss_cfg)
    if use_plausible_gate and plausible_thresh > 0.0:
        plausible = tuple(h for h in hyps if h.prob >= plausible_thresh)
        if not plausible:
            plausible = tuple(hyps)
    else:
        plausible = tuple(h for h in hyps if h.prob > 1e-12) or tuple(hyps)

    divergent_actions = tuple(
        sorted({h.optimal_disposition for h in plausible}, key=lambda d: d.value)
    )
    has_divergence = len(divergent_actions) > 1
    err_rate = max(0.0, min(1.0, float(obs_error_rate)))

    r_after_by_view: dict[str, float] = {}
    c_move_by_view: dict[str, float] = {}
    net_gain_by_view: dict[str, float] = {}

    for spec in view_specs:
        c_move = float(spec.c_move)
        c_move_by_view[spec.view_id] = c_move
        if not spec.reachable:
            r_after_by_view[spec.view_id] = r_now
            net_gain_by_view[spec.view_id] = float("-inf")
            continue

        if (use_plausible_gate and not has_divergence) or r_now <= 1e-12:
            # All mass shares the same Bayes-optimal disposition -> R_now == 0 -> skip move.
            r_after = r_now
        else:
            r_after = expected_post_obs_risk(hyps, spec.p_vis, err_rate, loss_cfg)
        r_after_by_view[spec.view_id] = float(r_after)
        net_gain_by_view[spec.view_id] = float(r_now - r_after - c_move)

    return {
        "best_action": best_act,
        "r_now": float(r_now),
        "plausible_hypotheses": plausible,
        "divergent_actions": divergent_actions,
        "has_divergence": has_divergence,
        "r_after_by_view": r_after_by_view,
        "c_move_by_view": c_move_by_view,
        "net_gain_by_view": net_gain_by_view,
    }


class _BaseRelookPolicy:
    policy_name: str = "base"

    def __init__(
        self,
        loss_cfg: Mapping[str, float] | None = None,
        plausible_thresh: float = 0.0,
        use_plausible_gate: bool = False,
        obs_error_rate: float = 0.0,
    ) -> None:
        self.loss_cfg = dict(DEFAULT_LOSS if loss_cfg is None else loss_cfg)
        self.plausible_thresh = float(plausible_thresh)
        self.use_plausible_gate = bool(use_plausible_gate)
        self.obs_error_rate = float(obs_error_rate)

    def _base_evoi(
        self, hyps: Sequence[Hypothesis], view_specs: Sequence[ViewSpec]
    ) -> dict:
        return compute_evoi(
            hyps,
            view_specs,
            loss_cfg=self.loss_cfg,
            plausible_thresh=self.plausible_thresh,
            use_plausible_gate=self.use_plausible_gate,
            obs_error_rate=self.obs_error_rate,
        )


class NoRelookPolicy(_BaseRelookPolicy):
    """Baseline 4: Complete method without auxiliary relook."""

    policy_name = "no_relook"

    def decide(
        self,
        checkpoint: Checkpoint,
        hyps: Sequence[Hypothesis],
        view_specs: Sequence[ViewSpec],
        budget_remaining: int,
    ) -> RelookDecision:
        del budget_remaining
        ev = self._base_evoi(hyps, view_specs)
        return RelookDecision(
            checkpoint=checkpoint,
            should_relook=False,
            chosen_view=None,
            r_now=ev["r_now"],
            r_after_by_view=ev["r_after_by_view"],
            c_move_by_view=ev["c_move_by_view"],
            net_gain_by_view=ev["net_gain_by_view"],
            divergent_actions=ev["divergent_actions"],
            plausible_hypotheses=ev["plausible_hypotheses"],
            recommended_action=ev["best_action"],
            reason="baseline_no_relook",
            policy_name=self.policy_name,
        )


class FixedRelookPolicy(_BaseRelookPolicy):
    """Baseline 3: Always relook with the fixed best reachable wrist view when budget > 0."""

    policy_name = "fixed_back"

    def __init__(
        self,
        preferred_view: str = "back",
        loss_cfg: Mapping[str, float] | None = None,
        plausible_thresh: float = 0.0,
        use_plausible_gate: bool = False,
        obs_error_rate: float = 0.0,
    ) -> None:
        super().__init__(
            loss_cfg=loss_cfg,
            plausible_thresh=plausible_thresh,
            use_plausible_gate=use_plausible_gate,
            obs_error_rate=obs_error_rate,
        )
        self.preferred_view = preferred_view

    def decide(
        self,
        checkpoint: Checkpoint,
        hyps: Sequence[Hypothesis],
        view_specs: Sequence[ViewSpec],
        budget_remaining: int,
    ) -> RelookDecision:
        ev = self._base_evoi(hyps, view_specs)
        reachable = [v for v in view_specs if v.reachable]
        chosen = None
        if budget_remaining > 0 and reachable:
            pref = [v for v in reachable if v.view_id == self.preferred_view]
            chosen = pref[0].view_id if pref else reachable[0].view_id
        return RelookDecision(
            checkpoint=checkpoint,
            should_relook=chosen is not None,
            chosen_view=chosen,
            r_now=ev["r_now"],
            r_after_by_view=ev["r_after_by_view"],
            c_move_by_view=ev["c_move_by_view"],
            net_gain_by_view=ev["net_gain_by_view"],
            divergent_actions=ev["divergent_actions"],
            plausible_hypotheses=ev["plausible_hypotheses"],
            recommended_action=ev["best_action"],
            reason="fixed_wrist_always_relook" if chosen else "budget_exhausted_or_unreachable",
            policy_name=self.policy_name,
        )


class EntropyRelookPolicy(_BaseRelookPolicy):
    """Baseline 2: Relook based on geometric/pose entropy reduction, ignoring disposition divergence."""

    policy_name = "entropy_relook"

    def __init__(
        self,
        entropy_thresh: float = 0.45,
        loss_cfg: Mapping[str, float] | None = None,
        plausible_thresh: float = 0.0,
        use_plausible_gate: bool = False,
        obs_error_rate: float = 0.0,
    ) -> None:
        super().__init__(
            loss_cfg=loss_cfg,
            plausible_thresh=plausible_thresh,
            use_plausible_gate=use_plausible_gate,
            obs_error_rate=obs_error_rate,
        )
        self.entropy_thresh = float(entropy_thresh)

    def decide(
        self,
        checkpoint: Checkpoint,
        hyps: Sequence[Hypothesis],
        view_specs: Sequence[ViewSpec],
        budget_remaining: int,
    ) -> RelookDecision:
        ev = self._base_evoi(hyps, view_specs)
        h_now = shannon_entropy(hyps)
        reachable = [v for v in view_specs if v.reachable and v.p_vis > 0.0]
        chosen = None
        if budget_remaining > 0 and h_now >= self.entropy_thresh and reachable:
            # Select view maximizing expected entropy reduction H_now * p_vis.
            best_v = max(reachable, key=lambda v: h_now * v.p_vis)
            chosen = best_v.view_id
        return RelookDecision(
            checkpoint=checkpoint,
            should_relook=chosen is not None,
            chosen_view=chosen,
            r_now=ev["r_now"],
            r_after_by_view=ev["r_after_by_view"],
            c_move_by_view=ev["c_move_by_view"],
            net_gain_by_view=ev["net_gain_by_view"],
            divergent_actions=ev["divergent_actions"],
            plausible_hypotheses=ev["plausible_hypotheses"],
            recommended_action=ev["best_action"],
            reason=(
                f"entropy_reduction(H={h_now:.3f}>={self.entropy_thresh:.2f})"
                if chosen
                else f"entropy_below_thresh_or_no_budget(H={h_now:.3f})"
            ),
            policy_name=self.policy_name,
        )


class NormalizedEntropyRelookPolicy(_BaseRelookPolicy):
    """Scale-invariant entropy baseline: compares H(b) / log2(|S|) across 2- and 10-slot checkpoints."""

    policy_name = "norm_entropy_relook"

    def __init__(
        self,
        norm_entropy_thresh: float = 0.35,
        loss_cfg: Mapping[str, float] | None = None,
        plausible_thresh: float = 0.0,
        use_plausible_gate: bool = False,
        obs_error_rate: float = 0.0,
    ) -> None:
        super().__init__(
            loss_cfg=loss_cfg,
            plausible_thresh=plausible_thresh,
            use_plausible_gate=use_plausible_gate,
            obs_error_rate=obs_error_rate,
        )
        self.norm_entropy_thresh = float(norm_entropy_thresh)

    def decide(
        self,
        checkpoint: Checkpoint,
        hyps: Sequence[Hypothesis],
        view_specs: Sequence[ViewSpec],
        budget_remaining: int,
    ) -> RelookDecision:
        ev = self._base_evoi(hyps, view_specs)
        h_now = shannon_entropy(hyps)
        h_max = math.log2(max(2, len(hyps)))
        h_norm = h_now / max(1e-9, h_max)
        reachable = [v for v in view_specs if v.reachable and v.p_vis > 0.0]
        chosen = None
        if budget_remaining > 0 and h_norm >= self.norm_entropy_thresh and reachable:
            best_v = max(reachable, key=lambda v: h_norm * v.p_vis)
            chosen = best_v.view_id
        return RelookDecision(
            checkpoint=checkpoint,
            should_relook=chosen is not None,
            chosen_view=chosen,
            r_now=ev["r_now"],
            r_after_by_view=ev["r_after_by_view"],
            c_move_by_view=ev["c_move_by_view"],
            net_gain_by_view=ev["net_gain_by_view"],
            divergent_actions=ev["divergent_actions"],
            plausible_hypotheses=ev["plausible_hypotheses"],
            recommended_action=ev["best_action"],
            reason=(
                f"norm_entropy_relook(Hn={h_norm:.3f}>={self.norm_entropy_thresh:.2f})"
                if chosen
                else f"norm_entropy_below(Hn={h_norm:.3f})"
            ),
            policy_name=self.policy_name,
        )


class ActionMarginalEntropyRelookPolicy(_BaseRelookPolicy):
    """Symmetric action-entropy baseline: Shannon entropy over marginalized dispositions (no cost asymmetry)."""

    policy_name = "action_entropy_relook"

    def __init__(
        self,
        action_entropy_thresh: float = 0.35,
        loss_cfg: Mapping[str, float] | None = None,
        plausible_thresh: float = 0.0,
        use_plausible_gate: bool = False,
        obs_error_rate: float = 0.0,
    ) -> None:
        super().__init__(
            loss_cfg=loss_cfg,
            plausible_thresh=plausible_thresh,
            use_plausible_gate=use_plausible_gate,
            obs_error_rate=obs_error_rate,
        )
        self.action_entropy_thresh = float(action_entropy_thresh)

    def decide(
        self,
        checkpoint: Checkpoint,
        hyps: Sequence[Hypothesis],
        view_specs: Sequence[ViewSpec],
        budget_remaining: int,
    ) -> RelookDecision:
        ev = self._base_evoi(hyps, view_specs)
        act_probs: dict[Disposition, float] = {}
        for h in hyps:
            act_probs[h.optimal_disposition] = act_probs.get(h.optimal_disposition, 0.0) + float(h.prob)
        h_act = 0.0
        for p in act_probs.values():
            if p > 1e-12:
                h_act -= p * math.log2(p)
        reachable = [v for v in view_specs if v.reachable and v.p_vis > 0.0]
        chosen = None
        if budget_remaining > 0 and h_act >= self.action_entropy_thresh and reachable:
            best_v = max(reachable, key=lambda v: h_act * v.p_vis)
            chosen = best_v.view_id
        return RelookDecision(
            checkpoint=checkpoint,
            should_relook=chosen is not None,
            chosen_view=chosen,
            r_now=ev["r_now"],
            r_after_by_view=ev["r_after_by_view"],
            c_move_by_view=ev["c_move_by_view"],
            net_gain_by_view=ev["net_gain_by_view"],
            divergent_actions=ev["divergent_actions"],
            plausible_hypotheses=ev["plausible_hypotheses"],
            recommended_action=ev["best_action"],
            reason=(
                f"action_entropy_relook(Ha={h_act:.3f}>={self.action_entropy_thresh:.2f})"
                if chosen
                else f"action_entropy_below(Ha={h_act:.3f})"
            ),
            policy_name=self.policy_name,
        )


class EVOIAgentPolicy(_BaseRelookPolicy):
    """Proposed neuro-symbolic EVOI agent: relook iff max NetGain(v) > 0."""

    policy_name = "evoi_agent"

    def decide(
        self,
        checkpoint: Checkpoint,
        hyps: Sequence[Hypothesis],
        view_specs: Sequence[ViewSpec],
        budget_remaining: int,
    ) -> RelookDecision:
        ev = self._base_evoi(hyps, view_specs)
        gains = ev["net_gain_by_view"]
        reachable_ids = [v.view_id for v in view_specs if v.reachable]
        chosen = None
        reason = "no_reachable_view"

        if budget_remaining <= 0:
            reason = "budget_exhausted"
        elif ev["use_plausible_gate"] if "use_plausible_gate" in ev else (self.use_plausible_gate and not ev["has_divergence"]):
            reason = "no_disposition_divergence_skip_move"
        elif not ev["has_divergence"]:
            reason = "no_disposition_divergence_skip_move"
        elif reachable_ids:
            best_vid = max(reachable_ids, key=lambda vid: gains[vid])
            if gains[best_vid] > 0.0:
                chosen = best_vid
                reason = f"evoi_positive_gain({best_vid}={gains[best_vid]:.3f})"
            else:
                reason = f"evoi_cost_exceeds_gain(max={gains[best_vid]:.3f})"

        return RelookDecision(
            checkpoint=checkpoint,
            should_relook=chosen is not None,
            chosen_view=chosen,
            r_now=ev["r_now"],
            r_after_by_view=ev["r_after_by_view"],
            c_move_by_view=ev["c_move_by_view"],
            net_gain_by_view=gains,
            divergent_actions=ev["divergent_actions"],
            plausible_hypotheses=ev["plausible_hypotheses"],
            recommended_action=ev["best_action"],
            reason=reason,
            policy_name=self.policy_name,
        )
