from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
stage = root / 'src/webar_bbo/stage_iii_agent.py'
evaluator = root / 'scripts/eval_cumulative_tube_recovery.py'

def apply(text, old, new, label):
    if old not in text:
        print('MISSING:', label)
        sys.exit(2)
    print('ok:', label)
    return text.replace(old, new, 1)

s = stage.read_text()
(stage.with_suffix('.py.orig')).write_text(s)

s = apply(s, "    budget: int = 12,\n    human_budget: int = 0,",
"    budget: int = 12,\n    human_budget: int = 0,\n    proposal_pool: int | None = None,", 'stage signature')

s = apply(s, """            else:
                cands = sample_candidates(48, len(PARAM_NAMES), rng, bounds_dict=eff_bounds, local_centers=[seed_center] if seed_center else None)""",
"""            else:
                if proposal_pool is not None:
                    in_box = sample_candidates(
                        384, len(PARAM_NAMES), rng, bounds_dict=eff_bounds,
                        local_centers=[seed_center] if seed_center else None,
                    )
                    glo_box = sample_candidates(128, len(PARAM_NAMES), rng, bounds_dict=global_bounds)
                    cands = in_box + glo_box
                else:
                    cands = sample_candidates(48, len(PARAM_NAMES), rng, bounds_dict=eff_bounds, local_centers=[seed_center] if seed_center else None)""", 'warm-up pool')

s = apply(s, "                    512 if wm is not None else 84,\n",
"                    proposal_pool if proposal_pool is not None else (512 if wm is not None else 84),\n", 'later pool size')

s = apply(s, """    top_k: int = 64,
) -> tuple[list[list[float]], list[WorldModelPrediction | None]]:""",
"""    top_k: int = 64,
    rank_prior: bool = False,
) -> tuple[list[list[float]], list[WorldModelPrediction | None]]:""", 'rank signature')

s = apply(s, """    if wm is None:
        return cands[:top_k], [None] * min(len(cands), top_k)""",
"""    if wm is None:
        if rank_prior:
            ranked = sorted(cands, key=lambda u: prior_weight_at_point(u, valid_hints), reverse=True)
            return ranked[:top_k], [None] * min(len(cands), top_k)
        return cands[:top_k], [None] * min(len(cands), top_k)""", 'rank body')

s = apply(s, """                    has_feasible=best_feas_obj is not None,
                    top_k=64,""",
"""                    has_feasible=best_feas_obj is not None,
                    top_k=64,
                    rank_prior=(proposal_pool is not None and wm is None),""", 'rank call')

s = apply(s, """    if mode not in valid_modes:
        raise ValueError(f"Unsupported Stage III mode '{mode}', expected one of {sorted(valid_modes)}")""",
"""    if mode not in valid_modes:
        raise ValueError(f"Unsupported Stage III mode '{mode}', expected one of {sorted(valid_modes)}")
    if proposal_pool is not None and (not isinstance(proposal_pool, int) or proposal_pool < 1):
        raise ValueError("proposal_pool must be a positive integer or None")""", 'proposal validation')

anchor = "# ---------------------------------------------------------------------------\n# Shared Live Qwen JSON Client"
generic = '''IMPACT_RESCUE_SYSTEM_PROMPT_GENERIC = """You are an Interaction-to-Impact Physical World-Model Mismatch Agent steering 7D continuous robot skill optimization (H = 0 additional human queries allowed).

You receive recent_trials with 50 Hz telemetry cues, exact parameter vectors, failed_param_summary, and wm_mismatch_cues comparing WM predictions against real MuJoCo telemetry.

TASK:
1. Identify mismatched_stages: stages where real telemetry contradicts WM predictions.
2. Propose 1 to 3 diverse, concrete 7D search region hypotheses as bound_adjustments, constrained within param_bounds. Each proposed interval must cover at least 12% of the global parameter span.
3. When execution evidence shows that some parameters already produced a solid grasp or a stable phase, keep those parameters anchored near their demonstrated values in at least one hypothesis.
4. Do not prescribe task-specific numeric intervals; derive each region from the observed mismatch and the bounds.
Keep physical_diagnosis and each rationale concise (<= 20 words). Output strict JSON only."""


'''
s = apply(s, anchor, generic + anchor, 'generic prompt')

init_old = """    def __init__(self, **client_kwargs: Any) -> None:
        self.client = _QwenJsonClient(**client_kwargs)"""
init_new = """    def __init__(self, *, prompt_variant: str = "specific", **client_kwargs: Any) -> None:
        if prompt_variant not in ("specific", "generic"):
            raise ValueError("prompt_variant must be 'specific' or 'generic'")
        self.prompt_variant = prompt_variant
        self.client = _QwenJsonClient(**client_kwargs)"""
head, tail = s.split("class ImpactWorldModelAgent:", 1)
s = apply(head + "class ImpactWorldModelAgent:" + tail, init_old, init_new, 'impact init') if False else s
if init_old not in tail:
    print('MISSING: impact init'); sys.exit(2)
tail = tail.replace(init_old, init_new, 1)
print('ok: impact init')
s = head + "class ImpactWorldModelAgent:" + tail

s = apply(s, "            system_prompt=IMPACT_RESCUE_SYSTEM_PROMPT,",
"""            system_prompt=(
                IMPACT_RESCUE_SYSTEM_PROMPT_GENERIC
                if self.prompt_variant == "generic"
                else IMPACT_RESCUE_SYSTEM_PROMPT
            ),""", 'system prompt switch')
stage.write_text(s)

e = evaluator.read_text()
(evaluator.with_suffix('.py.orig')).write_text(e)
e = apply(e, 'NO_IMPACT_ARM = "stage_i_ii_iii_compiled_no_impact"',
'NO_IMPACT_ARM = "stage_i_ii_iii_compiled_no_impact"\nPLANAR_512_ARM = "stage_i_planar_pool512"', 'planar arm const')
e = apply(e, "def _run_layout(seed: int, autobio_dir: Path, frames_dir: Path, matched_controls: bool) -> dict:",
"def _run_layout(seed: int, autobio_dir: Path, frames_dir: Path, matched_controls: bool, pool_control: bool, impact_prompt: str) -> dict:", 'run layout signature')
e = apply(e, "            impact_agent=ImpactWorldModelAgent(seed=841 + seed, timeout_sec=25.0),",
"            impact_agent=ImpactWorldModelAgent(seed=841 + seed, timeout_sec=25.0, prompt_variant=impact_prompt),", 'impact prompt')
needle = """            arms[NO_IMPACT_ARM] = run_stage_iii_agentic_episode(
                **common, initial_hints=hints, initial_llm_trust=trust, wm=wm,
                mode="qwen_impact_wm", initial_llm_stats=compiler.client.stats(),
            )
"""
# fall back to the exact local needle if the remote variable name differs
if needle not in e:
    needle = """            arms[NO_IMPACT_ARM] = run_stage_iii_agentic_episode(
                **common, initial_hints=hints, initial_wm_trust=trust, wm=wm,
                mode="qwen_impact_wm", initial_llm_stats=compiler.client.stats(),
            )
"""
addition = needle + """        if pool_control:
            arms[PLANAR_512_ARM] = run_stage_iii_agentic_episode(
                **common, initial_hints=default_weak_click_hints(planar_height),
                wm=None, mode="rule_stage_wm_h0", proposal_pool=512,
            )
"""
e = apply(e, needle, addition, 'pool arm')
e = apply(e, '''    parser.add_argument("--matched-controls", action="store_true", help="Add cylinder input and shared-compile/no-Impact arms")''',
'''    parser.add_argument("--matched-controls", action="store_true", help="Add cylinder input and shared-compile/no-Impact arms")
    parser.add_argument("--pool-control", action="store_true", help="Add planar arm with the same 512-candidate pool")
    parser.add_argument("--impact-prompt", choices=("specific", "generic"), default="specific")''', 'cli flags')
e = apply(e, "pool.submit(_run_layout, seed, args.autobio_dir.resolve(), frames_dir, args.matched_controls)",
"pool.submit(_run_layout, seed, args.autobio_dir.resolve(), frames_dir, args.matched_controls, args.pool_control, args.impact_prompt)", 'run call')
e = apply(e, "def _summarize(rows: list[dict], overlap: dict) -> dict:",
"def _summarize(rows: list[dict], overlap: dict, design: dict) -> dict:", 'summarize signature')
e = apply(e, """    if NO_IMPACT_ARM in aggregates:
        comparisons.extend(((CYLINDER_ARM, ARMS[1]), (ARMS[1], NO_IMPACT_ARM), (NO_IMPACT_ARM, ARMS[2])))""",
"""    if NO_IMPACT_ARM in aggregates:
        comparisons.extend(((CYLINDER_ARM, ARMS[1]), (ARMS[1], NO_IMPACT_ARM), (NO_IMPACT_ARM, ARMS[2])))
    if PLANAR_512_ARM in aggregates:
        comparisons.append((ARMS[0], PLANAR_512_ARM))""", 'pool comparison')
e = apply(e, '''        "checkpoint_sha256": {
            path.name: _sha256(path) for path in (DEFAULT_STAGE_WM, DEFAULT_VISION_NPZ)
        },''',
'''        "checkpoint_sha256": {
            path.name: _sha256(path) for path in (DEFAULT_STAGE_WM, DEFAULT_VISION_NPZ)
        },
        "design": design,''', 'summary design')
e = apply(e, '''            "arms": arms,
        }''',
'''            "arms": arms,
            "design": {
                "matched_controls": matched_controls,
                "pool_control": pool_control,
                "impact_prompt": impact_prompt,
            },
        }''', 'row design')
e = apply(e, "summary = _summarize(rows, overlap)",
'''summary = _summarize(rows, overlap, {
        "matched_controls": args.matched_controls,
        "pool_control": args.pool_control,
        "impact_prompt": args.impact_prompt,
        "workers": args.workers,
        "env_seeds": seeds,
    })''', 'summary call')
evaluator.write_text(e)
print('ALL PATCHES APPLIED')
