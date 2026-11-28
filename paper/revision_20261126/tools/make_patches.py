from pathlib import Path

repo = Path('/home/yimo/Proj/My/VR-webAR')
out = Path('/tmp/webar_revision/patches')

# ---------------- stage_iii_agent.py ----------------
s = (repo/'src/webar_bbo/stage_iii_agent.py').read_text()
orig = s

sig_old = "    budget: int = 12,\n    human_budget: int = 0,"
sig_new = "    budget: int = 12,\n    human_budget: int = 0,\n    proposal_pool: int | None = None,"
assert sig_old in s
s = s.replace(sig_old, sig_new, 1)

warm_old = """            else:
                cands = sample_candidates(48, len(PARAM_NAMES), rng, bounds_dict=eff_bounds, local_centers=[seed_center] if seed_center else None)"""
warm_new = """            else:
                if proposal_pool is not None:
                    in_box = sample_candidates(
                        384, len(PARAM_NAMES), rng, bounds_dict=eff_bounds,
                        local_centers=[seed_center] if seed_center else None,
                    )
                    glo_box = sample_candidates(128, len(PARAM_NAMES), rng, bounds_dict=global_bounds)
                    cands = in_box + glo_box
                else:
                    cands = sample_candidates(48, len(PARAM_NAMES), rng, bounds_dict=eff_bounds, local_centers=[seed_center] if seed_center else None)"""
assert warm_old in s
s = s.replace(warm_old, warm_new, 1)

pool_old = "                    512 if wm is not None else 84,"
pool_new = "                    proposal_pool if proposal_pool is not None else (512 if wm is not None else 84),"
assert pool_old in s
s = s.replace(pool_old, pool_new, 1)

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
assert anchor in s
s = s.replace(anchor, generic + anchor, 1)

init_old = """    def __init__(self, **client_kwargs: Any) -> None:
        self.client = _QwenJsonClient(**client_kwargs)"""
init_new = """    def __init__(self, *, prompt_variant: str = "specific", **client_kwargs: Any) -> None:
        self.prompt_variant = prompt_variant
        self.client = _QwenJsonClient(**client_kwargs)"""
head, tail = s.split("class ImpactWorldModelAgent:", 1)
assert init_old in tail
tail = tail.replace(init_old, init_new, 1)
s = head + "class ImpactWorldModelAgent:" + tail

sys_old = "            system_prompt=IMPACT_RESCUE_SYSTEM_PROMPT,"
sys_new = """            system_prompt=(
                IMPACT_RESCUE_SYSTEM_PROMPT_GENERIC
                if self.prompt_variant == "generic"
                else IMPACT_RESCUE_SYSTEM_PROMPT
            ),"""
assert sys_old in s
s = s.replace(sys_old, sys_new, 1)

(out/'stage_iii_agent.py').write_text(s)
import difflib
(out/'stage_iii_agent.py.diff').write_text(''.join(difflib.unified_diff(
    orig.splitlines(keepends=True), s.splitlines(keepends=True),
    fromfile='a/src/webar_bbo/stage_iii_agent.py', tofile='b/src/webar_bbo/stage_iii_agent.py')))

# ---------------- eval_cumulative_tube_recovery.py ----------------
e = (repo/'scripts/eval_cumulative_tube_recovery.py').read_text()
eorig = e

arm_old = 'NO_IMPACT_ARM = "stage_i_ii_iii_compiled_no_impact"'
arm_new = 'NO_IMPACT_ARM = "stage_i_ii_iii_compiled_no_impact"\nPLANAR_512_ARM = "stage_i_planar_pool512"'
assert arm_old in e
e = e.replace(arm_old, arm_new, 1)

sig_old = "def _run_layout(seed: int, autobio_dir: Path, frames_dir: Path, matched_controls: bool) -> dict:"
sig_new = "def _run_layout(seed: int, autobio_dir: Path, frames_dir: Path, matched_controls: bool, pool_control: bool, impact_prompt: str) -> dict:"
assert sig_old in e
e = e.replace(sig_old, sig_new, 1)

imp_old = "            impact_agent=ImpactWorldModelAgent(seed=841 + seed, timeout_sec=25.0),"
imp_new = "            impact_agent=ImpactWorldModelAgent(seed=841 + seed, timeout_sec=25.0, prompt_variant=impact_prompt),"
assert imp_old in e
e = e.replace(imp_old, imp_new, 1)

# add pool-control arm after the matched-controls block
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
assert needle in e
e = e.replace(needle, addition, 1)

cli_old = """    parser.add_argument("--matched-controls", action="store_true", help="Add cylinder input and shared-compile/no-Impact arms")"""
cli_new = """    parser.add_argument("--matched-controls", action="store_true", help="Add cylinder input and shared-compile/no-Impact arms")
    parser.add_argument("--pool-control", action="store_true", help="Add planar arm with the same 512-candidate pool")
    parser.add_argument("--impact-prompt", choices=("specific", "generic"), default="specific")"""
assert cli_old in e
e = e.replace(cli_old, cli_new, 1)

call_old = "pool.submit(_run_layout, seed, args.autobio_dir.resolve(), frames_dir, args.matched_controls)"
call_new = "pool.submit(_run_layout, seed, args.autobio_dir.resolve(), frames_dir, args.matched_controls, args.pool_control, args.impact_prompt)"
assert call_old in e
e = e.replace(call_old, call_new, 1)

(out/'eval_cumulative_tube_recovery.py').write_text(e)
(out/'eval_cumulative_tube_recovery.py.diff').write_text(''.join(difflib.unified_diff(
    eorig.splitlines(keepends=True), e.splitlines(keepends=True),
    fromfile='a/scripts/eval_cumulative_tube_recovery.py', tofile='b/scripts/eval_cumulative_tube_recovery.py')))

print('wrote patches')
