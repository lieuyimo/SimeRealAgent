"""Five optimization backends (B1-B4 + Full Agentic WebAR BBO), ablations, and JSONL trial logging."""

from __future__ import annotations

from abc import ABC, abstractmethod
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

from webar_bbo.gp_bo import (
    GaussianProcessRBF,
    expected_improvement,
    norm_cdf,
    sample_candidates,
)
from webar_bbo.protocol import (
    AgentActionType,
    BlackBoxEvaluator,
    HintKind,
    HumanOracle,
    MethodId,
    OptimizationTrialRecord,
    PARAM_BOUNDS,
    PARAM_NAMES,
    RunSummary,
    STAGE_PARAM_SUBSPACE,
    SkillEvalResult,
    SkillParams,
    StageName,
    TaskContext,
    TransferScope,
    WebARSpatialHint,
)
from webar_bbo.spatial_guidance import (
    compile_webar_hints_to_prior,
    prior_weight_at_point,
    transfer_hints_across_tasks,
    update_hint_reliabilities,
)


@dataclass(frozen=True)
class BBOAblationConfig:
    use_stage_credit: bool = True
    use_prior_revision: bool = True
    use_voi_ask_gate: bool = True
    use_selective_transfer: bool = True


class LLMProposalAdapter(ABC):
    """Interface for LLM-based black-box optimizers (OPRO / LLAMBO style)."""

    @abstractmethod
    def propose_candidate(
        self,
        ctx: TaskContext,
        history: list[OptimizationTrialRecord],
        rng: random.Random,
    ) -> tuple[SkillParams, int, int, float]:
        """Return (proposed_params, input_tokens, output_tokens, llm_latency_ms)."""


class DeterministicMockLLMProposalAdapter(LLMProposalAdapter):
    """Reproducible LLM optimizer mock computing exact serialized prompt/response tokens."""

    def propose_candidate(
        self,
        ctx: TaskContext,
        history: list[OptimizationTrialRecord],
        rng: random.Random,
    ) -> tuple[SkillParams, int, int, float]:
        ranked = sorted(
            history[-10:],
            key=lambda r: r.eval_result.objective_score,
            reverse=True,
        )
        prompt_obj = {
            "task_context": ctx.to_dict(),
            "param_bounds": {k: list(v) for k, v in PARAM_BOUNDS.items()},
            "recent_elite_trials": [
                {
                    "params": r.params.to_dict(),
                    "success": r.eval_result.success,
                    "failed_stage": r.eval_result.failed_stage.value if r.eval_result.failed_stage else None,
                    "obj": round(r.eval_result.objective_score, 4),
                }
                for r in ranked[:6]
            ],
        }
        prompt_str = json.dumps(prompt_obj, sort_keys=True)
        in_tok = max(96, len(prompt_str) // 4)

        if not ranked:
            vec = [
                lo + (0.45 + 0.15 * rng.random()) * (hi - lo)
                for name in PARAM_NAMES
                for lo, hi in (PARAM_BOUNDS[name],)
            ]
        else:
            best_rec = ranked[0]
            base_u = best_rec.params.to_unit()
            # Heuristic stage-agnostic elite perturbation (no GP feasibility surface)
            step = 0.18 if not best_rec.eval_result.success else 0.08
            u_new = [max(0.0, min(1.0, v + rng.gauss(0.0, step))) for v in base_u]
            vec = SkillParams.from_unit(u_new).to_vector()

        proposed = SkillParams.from_vector(vec).clamp()
        out_str = json.dumps({"candidate_params": proposed.to_dict()}, sort_keys=True)
        out_tok = max(48, len(out_str) // 4)
        latency_ms = 110.0 + 0.30 * out_tok
        return proposed, in_tok, out_tok, latency_ms


class SkillOptimizer(ABC):
    """Unified contract for B1-B4 baselines and Full Agentic WebAR BBO."""

    @property
    @abstractmethod
    def method_id(self) -> MethodId:
        """Return MethodId."""

    @abstractmethod
    def optimize(
        self,
        evaluator: BlackBoxEvaluator,
        ctx: TaskContext,
        budget: int,
        human_budget: int = 0,
        oracle: HumanOracle | None = None,
        initial_hints: list[WebARSpatialHint] | None = None,
        seed: int = 0,
        prior_regime: str = "none",
    ) -> tuple[list[OptimizationTrialRecord], RunSummary]:
        """Run black-box skill optimization under simulation & human budgets."""


def _make_summary(
    ctx: TaskContext,
    method_id: MethodId,
    prior_regime: str,
    seed: int,
    budget: int,
    human_budget: int,
    records: list[OptimizationTrialRecord],
    verified_best: bool,
) -> RunSummary:
    last = records[-1] if records else None
    best_obj = last.best_feasible_obj_so_far if last else None
    first_succ = last.first_success_trial if last else None
    return RunSummary(
        task_id=ctx.task_id,
        method_id=method_id,
        prior_regime=prior_regime,
        seed=seed,
        budget=budget,
        human_budget=human_budget,
        final_success=best_obj is not None,
        best_feasible_objective=best_obj,
        first_success_trial=first_succ,
        total_trials=len(records),
        human_queries_used=last.human_queries_used if last else 0,
        total_human_clicks=sum(r.human_clicks for r in records),
        total_human_sec=sum(r.human_interaction_sec for r in records),
        total_llm_tokens=sum(r.llm_input_tokens + r.llm_output_tokens for r in records),
        total_sim_ms=sum(r.eval_result.sim_ms for r in records),
        total_optimizer_ms=sum(r.optimizer_overhead_ms for r in records),
        verified_best=verified_best,
    )


def _hint_conf_snapshot(hints: list[WebARSpatialHint]) -> dict[str, float]:
    return {h.hint_id: round(float(h.confidence), 4) for h in hints}


def _seed_center_from_hints(hints: list[WebARSpatialHint]) -> list[float] | None:
    if not hints:
        return None
    u = [0.5] * len(PARAM_NAMES)
    weights = [0.0] * len(PARAM_NAMES)
    for h in hints:
        if h.confidence <= 0.1:
            continue
        for pname, cval in h.prior_center.items():
            idx = PARAM_NAMES.index(pname)
            lo, hi = PARAM_BOUNDS[pname]
            u_val = max(0.0, min(1.0, (cval - lo) / (hi - lo)))
            if weights[idx] == 0.0:
                u[idx] = u_val
                weights[idx] = h.confidence
            else:
                tot = weights[idx] + h.confidence
                u[idx] = (u[idx] * weights[idx] + u_val * h.confidence) / tot
                weights[idx] = tot
    return u if any(w > 0 for w in weights) else None


class StandardCBOOptimizer(SkillOptimizer):
    """B1: Standard constrained Bayesian optimization (no user priors, no queries, aggregate PoF)."""

    @property
    def method_id(self) -> MethodId:
        return MethodId.B1_STANDARD_CBO

    def optimize(
        self,
        evaluator: BlackBoxEvaluator,
        ctx: TaskContext,
        budget: int,
        human_budget: int = 0,
        oracle: HumanOracle | None = None,
        initial_hints: list[WebARSpatialHint] | None = None,
        seed: int = 0,
        prior_regime: str = "none",
    ) -> tuple[list[OptimizationTrialRecord], RunSummary]:
        rng = random.Random(seed)
        dim = len(PARAM_NAMES)
        X: list[list[float]] = []
        y_obj: list[float] = []
        y_feas: list[float] = []
        records: list[OptimizationTrialRecord] = []
        best_feas_obj: float | None = None
        first_succ: int | None = None

        warmup = min(4, budget)
        init_pool = sample_candidates(warmup, dim, rng)

        for t in range(1, budget + 1):
            t0 = time.perf_counter()
            if t <= warmup or len(X) < 2:
                u_next = init_pool[min(t - 1, len(init_pool) - 1)]
            else:
                gp_y = GaussianProcessRBF(lengthscale=0.38, noise_var=1e-3)
                gp_y.fit(X, y_obj)
                gp_f = GaussianProcessRBF(lengthscale=0.38, noise_var=1e-3)
                gp_f.fit(X, y_feas)
                centers = [X[i] for i, yf in enumerate(y_feas) if yf > 0]
                cands = sample_candidates(72, dim, rng, local_centers=centers or None)
                best_y = best_feas_obj if best_feas_obj is not None else max(y_obj)
                best_acq = -1.0
                u_next = cands[0]
                for u in cands:
                    m_y, s_y = gp_y.predict(u)
                    m_f, s_f = gp_f.predict(u)
                    pof = norm_cdf(m_f / max(1e-6, s_f))
                    if best_feas_obj is None:
                        acq = pof
                    else:
                        acq = (expected_improvement(m_y, s_y, best_y) + 1e-4) * pof
                    if acq > best_acq:
                        best_acq = acq
                        u_next = u

            opt_ms = (time.perf_counter() - t0) * 1000.0
            params = SkillParams.from_unit(u_next)
            res = evaluator.evaluate(ctx, params)
            if res.runtime_error is None:
                X.append(u_next)
                y_obj.append(res.objective_score)
                obs_stages = res.executed_stages if res.executed_stages else list(StageName)
                y_feas.append(min(res.stage_margins[st] for st in obs_stages))
            if res.success:
                if first_succ is None:
                    first_succ = t
                if best_feas_obj is None or res.objective_score > best_feas_obj:
                    best_feas_obj = res.objective_score

            records.append(
                OptimizationTrialRecord(
                    task_id=ctx.task_id,
                    method_id=self.method_id,
                    trial_index=t,
                    action_type=AgentActionType.EXPLORE,
                    params=params,
                    eval_result=res,
                    best_feasible_obj_so_far=best_feas_obj,
                    first_success_trial=first_succ,
                    human_queries_used=0,
                    human_clicks=0,
                    human_interaction_sec=0.0,
                    llm_input_tokens=0,
                    llm_output_tokens=0,
                    optimizer_overhead_ms=opt_ms,
                )
            )

        return records, _make_summary(
            ctx, self.method_id, prior_regime, seed, budget, human_budget, records, False
        )


class StaticPriorBOOptimizer(SkillOptimizer):
    """B2: piBO-style static user prior decay without online revision, stage credit, or asking."""

    def __init__(self, beta: float = 4.0) -> None:
        self.beta = beta

    @property
    def method_id(self) -> MethodId:
        return MethodId.B2_STATIC_PRIOR_BO

    def optimize(
        self,
        evaluator: BlackBoxEvaluator,
        ctx: TaskContext,
        budget: int,
        human_budget: int = 0,
        oracle: HumanOracle | None = None,
        initial_hints: list[WebARSpatialHint] | None = None,
        seed: int = 0,
        prior_regime: str = "accurate",
    ) -> tuple[list[OptimizationTrialRecord], RunSummary]:
        rng = random.Random(seed)
        dim = len(PARAM_NAMES)
        hints = copy.deepcopy(initial_hints) if initial_hints else []
        # Static bounds & static priors (never discounted)
        bounds, active_hints = compile_webar_hints_to_prior(hints, min_confidence_for_hard_bounds=0.0)
        seed_center = _seed_center_from_hints(active_hints)

        X: list[list[float]] = []
        y_obj: list[float] = []
        y_feas: list[float] = []
        records: list[OptimizationTrialRecord] = []
        best_feas_obj: float | None = None
        first_succ: int | None = None

        for t in range(1, budget + 1):
            t0 = time.perf_counter()
            if t <= 3 or len(X) < 2:
                cands = sample_candidates(
                    36,
                    dim,
                    rng,
                    bounds_dict=bounds,
                    local_centers=[seed_center] if seed_center else None,
                )
                u_next = max(cands, key=lambda u: prior_weight_at_point(u, active_hints))
            else:
                gp_y = GaussianProcessRBF(lengthscale=0.38, noise_var=1e-3)
                gp_y.fit(X, y_obj)
                gp_f = GaussianProcessRBF(lengthscale=0.38, noise_var=1e-3)
                gp_f.fit(X, y_feas)
                centers = [X[i] for i, yf in enumerate(y_feas) if yf > 0]
                if not centers and seed_center:
                    centers = [seed_center]
                cands = sample_candidates(72, dim, rng, bounds_dict=bounds, local_centers=centers or None)
                best_y = best_feas_obj if best_feas_obj is not None else max(y_obj)
                best_acq = -1.0
                u_next = cands[0]
                decay = self.beta / t
                for u in cands:
                    m_y, s_y = gp_y.predict(u)
                    m_f, s_f = gp_f.predict(u)
                    pof = norm_cdf(m_f / max(1e-6, s_f))
                    pw = prior_weight_at_point(u, active_hints) ** decay
                    base = pof if best_feas_obj is None else (expected_improvement(m_y, s_y, best_y) + 1e-4) * pof
                    acq = base * pw
                    if acq > best_acq:
                        best_acq = acq
                        u_next = u

            opt_ms = (time.perf_counter() - t0) * 1000.0
            params = SkillParams.from_unit(u_next)
            res = evaluator.evaluate(ctx, params)
            if res.runtime_error is None:
                X.append(u_next)
                y_obj.append(res.objective_score)
                obs_stages = res.executed_stages if res.executed_stages else list(StageName)
                y_feas.append(min(res.stage_margins[st] for st in obs_stages))
            if res.success:
                if first_succ is None:
                    first_succ = t
                if best_feas_obj is None or res.objective_score > best_feas_obj:
                    best_feas_obj = res.objective_score

            records.append(
                OptimizationTrialRecord(
                    task_id=ctx.task_id,
                    method_id=self.method_id,
                    trial_index=t,
                    action_type=AgentActionType.EXPLORE,
                    params=params,
                    eval_result=res,
                    best_feasible_obj_so_far=best_feas_obj,
                    first_success_trial=first_succ,
                    human_queries_used=0,
                    human_clicks=4 if t == 1 and hints else 0,
                    human_interaction_sec=8.5 if t == 1 and hints else 0.0,
                    llm_input_tokens=0,
                    llm_output_tokens=0,
                    optimizer_overhead_ms=opt_ms,
                    active_hint_confidences=_hint_conf_snapshot(active_hints),
                )
            )

        return records, _make_summary(
            ctx, self.method_id, prior_regime, seed, budget, human_budget, records, False
        )


class GenericLLMBBOOptimizer(SkillOptimizer):
    """B3: OPRO/LLAMBO-style generic LLM black-box optimizer over serialized trial history."""

    def __init__(self, llm_adapter: LLMProposalAdapter | None = None) -> None:
        self.llm_adapter = llm_adapter or DeterministicMockLLMProposalAdapter()

    @property
    def method_id(self) -> MethodId:
        return MethodId.B3_GENERIC_LLM_BBO

    def optimize(
        self,
        evaluator: BlackBoxEvaluator,
        ctx: TaskContext,
        budget: int,
        human_budget: int = 0,
        oracle: HumanOracle | None = None,
        initial_hints: list[WebARSpatialHint] | None = None,
        seed: int = 0,
        prior_regime: str = "none",
    ) -> tuple[list[OptimizationTrialRecord], RunSummary]:
        rng = random.Random(seed)
        records: list[OptimizationTrialRecord] = []
        best_feas_obj: float | None = None
        first_succ: int | None = None

        for t in range(1, budget + 1):
            t0 = time.perf_counter()
            params, in_tok, out_tok, lat_ms = self.llm_adapter.propose_candidate(
                ctx, records, rng
            )
            opt_ms = (time.perf_counter() - t0) * 1000.0 + lat_ms
            res = evaluator.evaluate(ctx, params)
            if res.success:
                if first_succ is None:
                    first_succ = t
                if best_feas_obj is None or res.objective_score > best_feas_obj:
                    best_feas_obj = res.objective_score

            records.append(
                OptimizationTrialRecord(
                    task_id=ctx.task_id,
                    method_id=self.method_id,
                    trial_index=t,
                    action_type=AgentActionType.EXPLORE,
                    params=params,
                    eval_result=res,
                    best_feasible_obj_so_far=best_feas_obj,
                    first_success_trial=first_succ,
                    human_queries_used=0,
                    human_clicks=0,
                    human_interaction_sec=0.0,
                    llm_input_tokens=in_tok,
                    llm_output_tokens=out_tok,
                    optimizer_overhead_ms=opt_ms,
                )
            )

        return records, _make_summary(
            ctx, self.method_id, prior_regime, seed, budget, human_budget, records, False
        )


class InteractiveBOOptimizer(SkillOptimizer):
    """B4: Cold-start fixed-cadence untargeted Interactive BO (no initial spatial prior, stage localization, revision, or VoI gating)."""

    @property
    def method_id(self) -> MethodId:
        return MethodId.B4_INTERACTIVE_BO

    def optimize(
        self,
        evaluator: BlackBoxEvaluator,
        ctx: TaskContext,
        budget: int,
        human_budget: int = 2,
        oracle: HumanOracle | None = None,
        initial_hints: list[WebARSpatialHint] | None = None,
        seed: int = 0,
        prior_regime: str = "accurate",
    ) -> tuple[list[OptimizationTrialRecord], RunSummary]:
        rng = random.Random(seed)
        dim = len(PARAM_NAMES)
        active_hints: list[WebARSpatialHint] = []
        X: list[list[float]] = []
        y_obj: list[float] = []
        y_feas: list[float] = []
        records: list[OptimizationTrialRecord] = []
        best_feas_obj: float | None = None
        first_succ: int | None = None
        queries_used = 0
        query_steps = {4, 8, 12, 16}

        for t in range(1, budget + 1):
            t0 = time.perf_counter()
            clicks = 0
            sec = 0.0
            action = AgentActionType.EXPLORE

            if oracle is not None and queries_used < human_budget and t in query_steps:
                last_res = next(
                    (r.eval_result for r in reversed(records) if r.eval_result.runtime_error is None),
                    None,
                )
                hint, clicks, sec = oracle.answer_query(ctx, stage=None, last_result=last_res)
                active_hints.append(hint)
                queries_used += 1
                action = AgentActionType.ASK_HUMAN

            if t <= 3 or len(X) < 2:
                u_next = sample_candidates(1, dim, rng)[0]
            else:
                gp_y = GaussianProcessRBF(lengthscale=0.38, noise_var=1e-3)
                gp_y.fit(X, y_obj)
                gp_f = GaussianProcessRBF(lengthscale=0.38, noise_var=1e-3)
                gp_f.fit(X, y_feas)
                centers = [X[i] for i, yf in enumerate(y_feas) if yf > 0]
                seed_c = _seed_center_from_hints(active_hints)
                if not centers and seed_c:
                    centers = [seed_c]
                cands = sample_candidates(72, dim, rng, local_centers=centers or None)
                best_y = best_feas_obj if best_feas_obj is not None else max(y_obj)
                best_acq = -1.0
                u_next = cands[0]
                for u in cands:
                    m_y, s_y = gp_y.predict(u)
                    m_f, s_f = gp_f.predict(u)
                    pof = norm_cdf(m_f / max(1e-6, s_f))
                    pw = prior_weight_at_point(u, active_hints) ** (2.5 / t) if active_hints else 1.0
                    base = pof if best_feas_obj is None else (expected_improvement(m_y, s_y, best_y) + 1e-4) * pof
                    acq = base * pw
                    if acq > best_acq:
                        best_acq = acq
                        u_next = u

            opt_ms = (time.perf_counter() - t0) * 1000.0
            params = SkillParams.from_unit(u_next)
            res = evaluator.evaluate(ctx, params)
            if res.runtime_error is None:
                X.append(u_next)
                y_obj.append(res.objective_score)
                obs_stages = res.executed_stages if res.executed_stages else list(StageName)
                y_feas.append(min(res.stage_margins[st] for st in obs_stages))
            if res.success:
                if first_succ is None:
                    first_succ = t
                if best_feas_obj is None or res.objective_score > best_feas_obj:
                    best_feas_obj = res.objective_score

            records.append(
                OptimizationTrialRecord(
                    task_id=ctx.task_id,
                    method_id=self.method_id,
                    trial_index=t,
                    action_type=action,
                    params=params,
                    eval_result=res,
                    best_feasible_obj_so_far=best_feas_obj,
                    first_success_trial=first_succ,
                    human_queries_used=queries_used,
                    human_clicks=clicks,
                    human_interaction_sec=sec,
                    llm_input_tokens=0,
                    llm_output_tokens=0,
                    optimizer_overhead_ms=opt_ms,
                    active_hint_confidences=_hint_conf_snapshot(active_hints),
                )
            )

        return records, _make_summary(
            ctx, self.method_id, prior_regime, seed, budget, human_budget, records, False
        )


class FullAgenticWebARBBOOptimizer(SkillOptimizer):
    """Proposed Full Method: WebAR priors + 4-stage GPs + per-hint revision + VoI Ask + Verify."""

    def __init__(self, ablation: BBOAblationConfig | None = None) -> None:
        self.ablation = ablation or BBOAblationConfig()

    @property
    def method_id(self) -> MethodId:
        return MethodId.FULL_AGENTIC_WEBAR_BBO

    def prepare_transferred_hints(
        self,
        prev_ctx: TaskContext,
        new_ctx: TaskContext,
        prev_hints: list[WebARSpatialHint],
    ) -> list[WebARSpatialHint]:
        if self.ablation.use_selective_transfer:
            return transfer_hints_across_tasks(prev_ctx, new_ctx, prev_hints)
        return copy.deepcopy(prev_hints)

    @staticmethod
    def _identify_bottleneck_stage(
        records: list[OptimizationTrialRecord],
        stage_gps: dict[StageName, GaussianProcessRBF | None] | None,
        incumbent_u: list[float] | None,
    ) -> StageName | None:
        phys_records = [r for r in records if r.eval_result.runtime_error is None]
        recent = phys_records[-4:]
        fail_counts: dict[StageName, int] = {}
        for r in recent:
            if r.eval_result.failed_stage is not None:
                st = r.eval_result.failed_stage
                fail_counts[st] = fail_counts.get(st, 0) + 1
        if fail_counts:
            return max(fail_counts.items(), key=lambda kv: kv[1])[0]
        if stage_gps and incumbent_u is not None:
            worst_st = None
            worst_pof = 1.0
            for st, gp in stage_gps.items():
                if gp is None:
                    continue
                m, s = gp.predict(incumbent_u)
                pof = norm_cdf(m / max(1e-6, s))
                if pof < worst_pof:
                    worst_pof = pof
                    worst_st = st
            return worst_st
        return None

    def optimize(
        self,
        evaluator: BlackBoxEvaluator,
        ctx: TaskContext,
        budget: int,
        human_budget: int = 3,
        oracle: HumanOracle | None = None,
        initial_hints: list[WebARSpatialHint] | None = None,
        seed: int = 0,
        prior_regime: str = "accurate",
    ) -> tuple[list[OptimizationTrialRecord], RunSummary]:
        rng = random.Random(seed)
        dim = len(PARAM_NAMES)
        active_hints = copy.deepcopy(initial_hints) if initial_hints else []

        X: list[list[float]] = []
        y_obj: list[float] = []
        X_stages: dict[StageName, list[list[float]]] = {st: [] for st in StageName}
        y_stages: dict[StageName, list[float]] = {st: [] for st in StageName}
        y_agg_feas: list[float] = []
        records: list[OptimizationTrialRecord] = []

        best_feas_obj: float | None = None
        best_feas_u: list[float] | None = None
        verified_best = False
        first_succ: int | None = None
        queries_used = 0
        asked_stages: set[StageName] = set()

        for t in range(1, budget + 1):
            t0 = time.perf_counter()
            clicks = 4 if t == 1 and initial_hints else 0
            sec = 8.5 if t == 1 and initial_hints else 0.0
            action = AgentActionType.EXPLORE
            is_verify = False

            bounds, valid_hints = compile_webar_hints_to_prior(
                active_hints,
                min_confidence_for_hard_bounds=0.35 if self.ablation.use_prior_revision else 0.0,
            )
            seed_center = _seed_center_from_hints(valid_hints)

            if t <= 3 or len(X) < 2:
                cands = sample_candidates(
                    36,
                    dim,
                    rng,
                    bounds_dict=bounds,
                    local_centers=[seed_center] if seed_center else None,
                )
                if valid_hints:
                    u_next = max(
                        cands,
                        key=lambda u: prior_weight_at_point(u, valid_hints) + 0.05 * rng.random(),
                    )
                else:
                    u_next = cands[0]
            else:
                gp_y = GaussianProcessRBF(lengthscale=0.36, noise_var=1e-3)
                gp_y.fit(X, y_obj)

                stage_gps: dict[StageName, GaussianProcessRBF | None] | None = None
                gp_agg: GaussianProcessRBF | None = None
                if self.ablation.use_stage_credit:
                    stage_gps = {}
                    for st in StageName:
                        # Only fit each stage GP on trials that actually executed stage `st`.
                        if len(X_stages[st]) >= 2:
                            gp_s = GaussianProcessRBF(lengthscale=0.24, noise_var=1e-3)
                            gp_s.fit(X_stages[st], y_stages[st])
                            stage_gps[st] = gp_s
                        else:
                            stage_gps[st] = None
                else:
                    gp_agg = GaussianProcessRBF(lengthscale=0.36, noise_var=1e-3)
                    gp_agg.fit(X, y_agg_feas)

                bottleneck = self._identify_bottleneck_stage(records, stage_gps, best_feas_u)

                # Agentic VoI ASK_HUMAN decision
                phys_records = [r for r in records if r.eval_result.runtime_error is None]
                recent_fails = sum(1 for r in phys_records[-3:] if not r.eval_result.success)
                stagnating = (best_feas_obj is None and recent_fails >= 2) or (recent_fails == 3)
                should_ask = False
                if oracle is not None and queries_used < human_budget:
                    if self.ablation.use_voi_ask_gate:
                        target_q = bottleneck
                        already_asked = target_q in asked_stages if target_q else False
                        if stagnating and t >= 4 and not already_asked:
                            should_ask = True
                    else:
                        if t in (4, 8, 12):
                            should_ask = True

                if should_ask and oracle is not None:
                    q_stage = bottleneck if self.ablation.use_stage_credit else None
                    new_hint, q_clicks, q_sec = oracle.answer_query(
                        ctx,
                        stage=q_stage,
                        last_result=phys_records[-1].eval_result if phys_records else None,
                    )
                    active_hints.append(new_hint)
                    if q_stage is not None:
                        asked_stages.add(q_stage)
                    queries_used += 1
                    clicks += q_clicks
                    sec += q_sec
                    action = AgentActionType.ASK_HUMAN
                    bounds, valid_hints = compile_webar_hints_to_prior(
                        active_hints,
                        min_confidence_for_hard_bounds=0.35 if self.ablation.use_prior_revision else 0.0,
                    )
                    seed_center = _seed_center_from_hints(valid_hints)

                    # Immediately test the composite candidate patching the queried stage parameters
                    best_idx = max(range(len(y_agg_feas)), key=lambda i: y_agg_feas[i])
                    base_u = list(best_feas_u) if best_feas_u is not None else list(X[best_idx])
                    for pname, pval in new_hint.prior_center.items():
                        pidx = PARAM_NAMES.index(pname)
                        lo, hi = PARAM_BOUNDS[pname]
                        base_u[pidx] = max(0.0, min(1.0, (pval - lo) / (hi - lo)))
                    u_next = base_u

                # Agentic VERIFY decision near budget end if incumbent exists and unverified
                elif (
                    best_feas_u is not None
                    and not verified_best
                    and t == budget
                ):
                    u_next = list(best_feas_u)
                    action = AgentActionType.VERIFY
                    is_verify = True
                else:
                    local_centers: list[list[float]] = []
                    if best_feas_u is not None:
                        local_centers.append(best_feas_u)
                    else:
                        best_inf_idx = max(range(len(y_agg_feas)), key=lambda i: y_agg_feas[i])
                        local_centers.append(X[best_inf_idx])
                    if seed_center is not None:
                        local_centers.append(seed_center)
                    sub_indices = (
                        [PARAM_NAMES.index(p) for p in STAGE_PARAM_SUBSPACE[bottleneck]]
                        if (self.ablation.use_stage_credit and bottleneck is not None)
                        else None
                    )
                    cands = sample_candidates(
                        84,
                        dim,
                        rng,
                        bounds_dict=bounds,
                        local_centers=local_centers or None,
                        subspace_indices=sub_indices,
                    )
                    best_y = best_feas_obj if best_feas_obj is not None else max(y_obj)
                    best_acq = -1.0
                    u_next = cands[0]
                    beta_decay = 2.4 / max(1, t - 2)
                    for u in cands:
                        m_y, s_y = gp_y.predict(u)
                        if stage_gps is not None:
                            joint_pof = 1.0
                            for gp_s in stage_gps.values():
                                if gp_s is None:
                                    joint_pof *= 0.5
                                else:
                                    ms, ss = gp_s.predict(u)
                                    joint_pof *= norm_cdf(ms / max(1e-6, ss))
                        else:
                            assert gp_agg is not None
                            mf, sf = gp_agg.predict(u)
                            joint_pof = norm_cdf(mf / max(1e-6, sf))

                        pw = (
                            prior_weight_at_point(u, valid_hints) ** beta_decay
                            if valid_hints
                            else 1.0
                        )
                        if best_feas_obj is None:
                            acq = joint_pof * (0.25 + 0.75 * pw)
                        else:
                            acq = (expected_improvement(m_y, s_y, best_y) + 1e-4) * joint_pof * pw
                        if acq > best_acq:
                            best_acq = acq
                            u_next = u

            opt_ms = (time.perf_counter() - t0) * 1000.0
            params = SkillParams.from_unit(u_next)
            res = evaluator.evaluate(ctx, params, is_verification=is_verify)

            if res.runtime_error is None:
                X.append(u_next)
                y_obj.append(res.objective_score)
                obs_stages = res.executed_stages if res.executed_stages else list(StageName)
                for st in obs_stages:
                    X_stages[st].append(u_next)
                    y_stages[st].append(res.stage_margins[st])
                y_agg_feas.append(min(res.stage_margins[st] for st in obs_stages))

                if self.ablation.use_prior_revision and active_hints:
                    active_hints = update_hint_reliabilities(active_hints, params, res)

            if res.success:
                if first_succ is None:
                    first_succ = t
                if best_feas_obj is None or res.objective_score > best_feas_obj:
                    best_feas_obj = res.objective_score
                    best_feas_u = list(u_next)
                    verified_best = is_verify
                elif is_verify:
                    verified_best = True

            records.append(
                OptimizationTrialRecord(
                    task_id=ctx.task_id,
                    method_id=self.method_id,
                    trial_index=t,
                    action_type=action,
                    params=params,
                    eval_result=res,
                    best_feasible_obj_so_far=best_feas_obj,
                    first_success_trial=first_succ,
                    human_queries_used=queries_used,
                    human_clicks=clicks,
                    human_interaction_sec=sec,
                    llm_input_tokens=0,
                    llm_output_tokens=0,
                    optimizer_overhead_ms=opt_ms,
                    active_hint_confidences=_hint_conf_snapshot(active_hints),
                )
            )

        return records, _make_summary(
            ctx, self.method_id, prior_regime, seed, budget, human_budget, records, verified_best
        )


def create_optimizer(
    method_id: MethodId,
    ablation: BBOAblationConfig | None = None,
    llm_adapter: LLMProposalAdapter | None = None,
) -> SkillOptimizer:
    """Instantiate one of the 5 evaluated optimization backends."""
    if method_id == MethodId.B1_STANDARD_CBO:
        return StandardCBOOptimizer()
    if method_id == MethodId.B2_STATIC_PRIOR_BO:
        return StaticPriorBOOptimizer()
    if method_id == MethodId.B3_GENERIC_LLM_BBO:
        return GenericLLMBBOOptimizer(llm_adapter=llm_adapter)
    if method_id == MethodId.B4_INTERACTIVE_BO:
        return InteractiveBOOptimizer()
    if method_id == MethodId.FULL_AGENTIC_WEBAR_BBO:
        return FullAgenticWebARBBOOptimizer(ablation=ablation)
    raise ValueError(f"Unsupported MethodId: {method_id}")


class JsonlTrialLogger:
    """Write and read OptimizationTrialRecord streams as JSONL."""

    @staticmethod
    def write_trials(path: Path, records: list[OptimizationTrialRecord]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    @staticmethod
    def read_trials(path: Path) -> list[OptimizationTrialRecord]:
        records: list[OptimizationTrialRecord] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    records.append(OptimizationTrialRecord.from_dict(json.loads(s)))
        return records
