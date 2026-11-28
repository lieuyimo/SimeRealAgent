from pathlib import Path
import difflib

repo = Path('/home/yimo/Proj/My/VR-webAR')
out = Path('/tmp/webar_revision/patches')

def apply(text, old, new, label, count=1):
    if old not in text:
        print('MISSING:', label)
        return text
    print('ok:', label)
    return text.replace(old, new, count)

# ---------------- stage_iii_agent.py ----------------
s = (out/'stage_iii_agent.py').read_text()
orig = (repo/'src/webar_bbo/stage_iii_agent.py').read_text()

s = apply(s, '''    top_k: int = 64,
) -> tuple[list[list[float]], list[WorldModelPrediction | None]]:''',
'''    top_k: int = 64,
    rank_prior: bool = False,
) -> tuple[list[list[float]], list[WorldModelPrediction | None]]:''', 'rank signature')

s = apply(s, '''    if wm is None:
        return cands[:top_k], [None] * min(len(cands), top_k)''',
'''    if wm is None:
        if rank_prior:
            ranked = sorted(cands, key=lambda u: prior_weight_at_point(u, valid_hints), reverse=True)
            return ranked[:top_k], [None] * min(len(cands), top_k)
        return cands[:top_k], [None] * min(len(cands), top_k)''', 'rank body')

s = apply(s, '''                    has_feasible=best_feas_obj is not None,
                    top_k=64,''',
'''                    has_feasible=best_feas_obj is not None,
                    top_k=64,
                    rank_prior=(proposal_pool is not None and wm is None),''', 'rank call')

s = apply(s, '''    if mode not in valid_modes:
        raise ValueError(f"Unsupported Stage III mode '{mode}', expected one of {sorted(valid_modes)}")''',
'''    if mode not in valid_modes:
        raise ValueError(f"Unsupported Stage III mode '{mode}', expected one of {sorted(valid_modes)}")
    if proposal_pool is not None and (not isinstance(proposal_pool, int) or proposal_pool < 1):
        raise ValueError("proposal_pool must be a positive integer or None")''', 'proposal validation')

s = apply(s, '''    def __init__(self, *, prompt_variant: str = "specific", **client_kwargs: Any) -> None:
        self.prompt_variant = prompt_variant
        self.client = _QwenJsonClient(**client_kwargs)''',
'''    def __init__(self, *, prompt_variant: str = "specific", **client_kwargs: Any) -> None:
        if prompt_variant not in ("specific", "generic"):
            raise ValueError("prompt_variant must be 'specific' or 'generic'")
        self.prompt_variant = prompt_variant
        self.client = _QwenJsonClient(**client_kwargs)''', 'prompt validation')

(out/'stage_iii_agent.py').write_text(s)
(out/'stage_iii_agent.py.diff').write_text(''.join(difflib.unified_diff(
    orig.splitlines(keepends=True), s.splitlines(keepends=True),
    fromfile='a/src/webar_bbo/stage_iii_agent.py', tofile='b/src/webar_bbo/stage_iii_agent.py')))

# ---------------- eval_cumulative_tube_recovery.py ----------------
e = (out/'eval_cumulative_tube_recovery.py').read_text()
eorig = (repo/'scripts/eval_cumulative_tube_recovery.py').read_text()

e = apply(e, 'def _summarize(rows: list[dict], overlap: dict) -> dict:',
              'def _summarize(rows: list[dict], overlap: dict, design: dict) -> dict:', 'summarize signature')

e = apply(e, '''    if NO_IMPACT_ARM in aggregates:
        comparisons.extend(((CYLINDER_ARM, ARMS[1]), (ARMS[1], NO_IMPACT_ARM), (NO_IMPACT_ARM, ARMS[2])))''',
'''    if NO_IMPACT_ARM in aggregates:
        comparisons.extend(((CYLINDER_ARM, ARMS[1]), (ARMS[1], NO_IMPACT_ARM), (NO_IMPACT_ARM, ARMS[2])))
    if PLANAR_512_ARM in aggregates:
        comparisons.append((ARMS[0], PLANAR_512_ARM))''', 'pool comparison')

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

e = apply(e, 'summary = _summarize(rows, overlap)',
'''summary = _summarize(rows, overlap, {
        "matched_controls": args.matched_controls,
        "pool_control": args.pool_control,
        "impact_prompt": args.impact_prompt,
        "workers": args.workers,
        "env_seeds": seeds,
    })''', 'summary call')

(out/'eval_cumulative_tube_recovery.py').write_text(e)
(out/'eval_cumulative_tube_recovery.py.diff').write_text(''.join(difflib.unified_diff(
    eorig.splitlines(keepends=True), e.splitlines(keepends=True),
    fromfile='a/scripts/eval_cumulative_tube_recovery.py', tofile='b/scripts/eval_cumulative_tube_recovery.py')))

print('done')
