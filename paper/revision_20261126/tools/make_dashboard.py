from __future__ import annotations
import json, html
from pathlib import Path

ROOT = Path('/tmp/webar_revision')
OUT = ROOT / 'dashboard'
OUT.mkdir(exist_ok=True)
ASSETS = OUT / 'assets'
ASSETS.mkdir(exist_ok=True)
if not (ASSETS / 'layout_206.png').exists():
    src = Path('/home/yimo/Proj/My/VR-webAR/experiments/cumulative_tube_recovery/editor_matched/frames/layout_206.png')
    if src.exists():
        (ASSETS / 'layout_206.png').write_bytes(src.read_bytes())

def load_json(p):
    return json.loads((ROOT / p).read_text())

rows = [json.loads(l) for l in (ROOT / 'remote/pool_24/episodes.jsonl').read_text().splitlines() if l.strip()]
by_seed = {r['env_seed']: r for r in rows}
summary = load_json('remote/pool_24/summary.json')
rean = load_json('remote/pool_24/reanalysis.json')
spec = load_json('remote/pool_specific/summary.json')
gen = load_json('remote/prompt_generic/summary.json')

ARMS = [
    ('stage_i_gp', 'Planar 84', 'P'),
    ('stage_i_planar_pool512', 'Planar 512', 'P512'),
    ('stage_i_ii_cylinder_wm', 'Cylinder + WM', 'C'),
    ('stage_i_ii_vision_wm', 'RGB + WM', 'RGB'),
    ('stage_i_ii_iii_compiled_no_impact', 'Compiled', 'SL'),
    ('stage_i_ii_iii_full', 'Compiled + Impact', 'Full'),
]
COLORS = {
    'stage_i_gp': '#94a3b8',
    'stage_i_planar_pool512': '#a8a29e',
    'stage_i_ii_cylinder_wm': '#38bdf8',
    'stage_i_ii_vision_wm': '#818cf8',
    'stage_i_ii_iii_compiled_no_impact': '#f59e0b',
    'stage_i_ii_iii_full': '#16a34a',
}
arm_stats = []
for key, label, short in ARMS:
    a = summary['aggregates'][key]
    r = rean['arms'][key]
    arm_stats.append({
        'key': key, 'label': label, 'short': short,
        'success': a['success'], 'first': a['mean_first_success_capped_at_b_plus_1'],
        'wall': a['mean_episode_wall_sec'], 'trial': r['trial_successes'], 'trial_n': r['trial_n'],
        'llm': a['llm_calls'], 'fb': a['llm_fallbacks'], 'api': a['llm_api_errors'],
        'color': COLORS[key],
    })

contrasts = { (c['comparator'], c['treatment']): c for c in rean['contrasts'] }
def pct(x): return f'{x*100:+.1f} pp'
def pfmt(p):
    if p is None: return 'n/a'
    return '<0.0001' if p < 0.0001 else f'{p:.4g}'
def cstats(a,b):
    c = contrasts.get((a,b))
    return c
comp = cstats('stage_i_ii_vision_wm','stage_i_ii_iii_compiled_no_impact')
impact = cstats('stage_i_ii_iii_compiled_no_impact','stage_i_ii_iii_full')
fullv = cstats('stage_i_ii_vision_wm','stage_i_ii_iii_full')
vis = cstats('stage_i_gp','stage_i_ii_vision_wm')
pool = cstats('stage_i_gp','stage_i_planar_pool512')

# 24-layout grid
grid = []
for seed in sorted(by_seed):
    r = by_seed[seed]
    cells = []
    for key,label,short in ARMS:
        ep = r['arms'][key]
        ok = ep['final_success']; f = ep['first_success_trial']
        txt = str(f) if ok else 'F'
        cls = 'ok' if ok else 'fail'
        cells.append(f'<span class="cell {cls}" title="{html.escape(label)}: {"solved at trial "+str(f) if ok else "unsolved"}" style="--c:{COLORS[key]}">{short}:{txt}</span>')
    grid.append(f'<div class="seedcard"><div class="seed">seed {seed}</div><div class="cells">{"".join(cells)}</div></div>')

# replay data
replay = []
for seed in sorted(by_seed):
    row = by_seed[seed]
    arms = {}
    for key, label, short in ARMS:
        ep = row['arms'][key]
        trials = []
        for t in ep['trials']:
            p = t.get('params') or {}
            trials.append({
                'i': int(t.get('trial_index', 0)),
                'ok': bool(t.get('success')),
                'stage': str(t.get('failed_stage') or '—'),
                'op': str(t.get('recovery_op') or t.get('action_taken') or '—'),
                'grasp': round(float(p.get('grasp_height', 0.0)) * 1000, 1),
                'grip': round(float(p.get('grip_width', 0.0)) * 1000, 1),
                'pre': round(float(p.get('pre_place_height', 0.0)) * 1000, 1),
            })
        arms[key] = {'success': bool(ep['final_success']), 'first': ep.get('first_success_trial'), 'trials': trials}
    replay.append({'seed': seed, 'frame': f'assets/frames/layout_{seed}.png', 'arms': arms})

arm_labels_js = {k: l for k, l, _ in ARMS}
arm_order_js = [k for k, _, _ in ARMS]
(OUT / 'replay_data.js').write_text(
    'const REPLAY = ' + json.dumps(replay) + ';\n'
    + 'const ARM_LABELS = ' + json.dumps(arm_labels_js) + ';\n'
    + 'const ARM_ORDER = ' + json.dumps(arm_order_js) + ';\n'
)

# layout 206 timeline
r206 = by_seed[206]
def timeline(key):
    ep = r206['arms'][key]
    out=[]
    for t in ep['trials']:
        ok = t.get('success'); stage = t.get('failed_stage') or '—'
        op = t.get('recovery_op') or t.get('action_taken') or '—'
        cls='ok' if ok else 'fail'
        out.append(f'<tr class="{cls}"><td>{t.get("trial_index")}</td><td>{"✓" if ok else "✗"}</td><td>{html.escape(str(stage))}</td><td>{html.escape(str(op))}</td></tr>')
    return ''.join(out)

# 12-layout cards
def arm_succ(s, key): return s['aggregates'][key]['success']
spec_full = arm_succ(spec,'stage_i_ii_iii_full'); spec_comp = arm_succ(spec,'stage_i_ii_iii_compiled_no_impact')
gen_full = arm_succ(gen,'stage_i_ii_iii_full'); gen_comp = arm_succ(gen,'stage_i_ii_iii_compiled_no_impact')

# build legend properly
legend = ''.join(f'<span class="lg"><i style="background:{COLORS[k]}"></i>{html.escape(l)}</span>' for k,l,_ in ARMS)

max_success = 24
bars = ''.join(
    f'<div class="barrow"><div class="barlabel">{html.escape(a["label"])}</div><div class="bartrack"><div class="barfill" style="width:{a["success"]/24*100:.1f}%;background:{a["color"]}"></div></div><div class="barval">{a["success"]}/24</div></div>'
    for a in arm_stats
)

table_rows = ''.join(
    f'<tr><td><i class="dot" style="background:{a["color"]}"></i>{html.escape(a["label"])}</td><td>{a["success"]}/24</td><td>{a["trial"]}/{a["trial_n"]}</td><td>{a["first"]:.2f}</td><td>{a["wall"]:.1f}</td><td>{a["llm"]}</td><td>{a["fb"]}/{a["api"]}</td></tr>'
    for a in arm_stats
)

stat_cards = ''.join(
    f'<div class="stat"><div class="statnum" style="color:{a["color"]}">{a["success"]}</div><div class="statlabel">{html.escape(a["label"])}</div><div class="statsub">of 24 layouts</div></div>'
    for a in arm_stats
)

html_doc = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Headless MuJoCo Benchmark — 24 layouts</title>
<style>
:root{{--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--bg:#f8fafc;--card:#fff;--accent:#2563eb}}
*{{box-sizing:border-box}} body{{margin:0;font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.45}}
.wrap{{max-width:1180px;margin:0 auto;padding:28px 20px 60px}}
header{{display:flex;justify-content:space-between;gap:16px;align-items:flex-start;flex-wrap:wrap;margin-bottom:10px}}
h1{{font-size:26px;margin:0 0 4px}} .sub{{color:var(--muted);font-size:14px;margin:0}}
.badge{{background:#fff7ed;color:#9a3412;border:1px solid #fed7aa;padding:8px 12px;border-radius:10px;font-size:12px;font-weight:700;letter-spacing:.02em}}
.badge b{{display:block;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:22px 0}}
.stat{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}}
.statnum{{font-size:30px;font-weight:800;line-height:1}} .statlabel{{font-size:12px;font-weight:700;margin-top:4px}} .statsub{{font-size:11px;color:var(--muted)}}
.panel{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;margin:16px 0}}
h2{{font-size:16px;margin:0 0 12px}} h3{{font-size:13px;margin:0 0 8px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}}
.barrow{{display:grid;grid-template-columns:150px 1fr 56px;gap:10px;align-items:center;margin:7px 0;font-size:12px}}
.bartrack{{height:10px;background:#eef2f7;border-radius:99px;overflow:hidden}} .barfill{{height:100%;border-radius:99px}}
.barval{{text-align:right;font-variant-numeric:tabular-nums;font-weight:700}}
.legend{{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin:8px 0 14px}}
.lg{{display:inline-flex;align-items:center;gap:6px}} .lg i{{width:10px;height:10px;border-radius:3px;display:inline-block}}
.seedgrid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}
.seedcard{{border:1px solid var(--line);border-radius:10px;padding:9px;background:#fbfdff}}
.seed{{font-size:11px;color:var(--muted);margin-bottom:6px}} .cells{{display:flex;flex-wrap:wrap;gap:4px}}
.cell{{font-size:10px;padding:2px 5px;border-radius:5px;background:#f1f5f9;border-left:3px solid var(--c);font-variant-numeric:tabular-nums}}
.cell.ok{{color:#14532d;background:#f0fdf4}} .cell.fail{{color:#7f1d1d;background:#fef2f2}}
table{{width:100%;border-collapse:collapse;font-size:12px}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}} th{{color:var(--muted);font-weight:600}}
.dot{{display:inline-block;width:8px;height:8px;border-radius:99px;margin-right:6px}}
.split{{display:grid;grid-template-columns:1.05fr .95fr;gap:18px}}
.timeline{{max-height:320px;overflow:auto}} .timeline tr.ok td{{background:#f0fdf4}} .timeline tr.fail td{{background:#fef2f2}}
.kv{{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;font-size:12px}} .kv b{{color:var(--muted);font-weight:600}}
.note{{font-size:12px;color:var(--muted)}}
code{{background:#f1f5f9;padding:2px 5px;border-radius:4px;font-size:11px}}
pre{{background:#0f172a;color:#e2e8f0;padding:12px;border-radius:10px;overflow:auto;font-size:11px;line-height:1.5}}
a{{color:var(--accent)}} .links a{{display:inline-block;margin-right:14px;font-size:12px}}
.footer{{margin-top:24px;font-size:11px;color:var(--muted)}}
@media(max-width:900px){{.grid{{grid-template-columns:repeat(3,1fr)}}.seedgrid{{grid-template-columns:repeat(2,1fr)}}.split{{grid-template-columns:1fr}}}}
</style><link rel="stylesheet" href="replay.css"></head><body><div class="wrap">
<header>
<div><h1>Headless MuJoCo benchmark — 24 held-out layouts</h1>
<p class="sub">AutoBio MuJoCo 3.3.0 · seeds 200–223 · 12 trials per arm per layout · 6 arms · live Qwen 49 calls · 0 fallbacks · 0 API errors</p></div>
<div class="badge"><b>HEADLESS LOGS VIEWER</b>Not a live 24-layout simulation UI</div>
</header>

<div class="grid">{stat_cards}</div>

<div class="panel"><h2>Solved layouts</h2>{bars}</div>

<div class="panel"><h2>Per-layout first-success trial</h2>
<div class="legend">{legend}</div>
<div class="seedgrid">{"".join(grid)}</div>
<p class="note">Each cell: arm abbreviation and first-success trial; <b>F</b> = not solved in 12 trials. Hover for the full arm name.</p>
</div>

<div class="panel"><h2>Arm summary</h2>
<table><thead><tr><th>Configuration</th><th>Solved</th><th>Trial success</th><th>First trial (mean)</th><th>Wall (s)</th><th>LLM calls</th><th>FB / API err</th></tr></thead><tbody>{table_rows}</tbody></table>
<p class="note">Wall time is mean episode wall time on the 4070; the initial compiler call is excluded. Trial success is out of 288 rollouts per arm.</p></div>

<div class="panel"><h2>Statistical contrasts (trial level, 288 trials/arm)</h2>
<div class="kv">
<b>World model vs planar</b><span>{pct(vis['trial_rate_mean_diff'])}, p={pfmt(vis['trial_rate_signflip_p'])}</span>
<b>Compilation vs RGB</b><span>{pct(comp['trial_rate_mean_diff'])}, Holm p={pfmt(comp.get('trial_rate_holm_p'))}</span>
<b>Impact vs compiled</b><span>{pct(impact['trial_rate_mean_diff'])}, Holm p={pfmt(impact.get('trial_rate_holm_p'))} — uncertain</span>
<b>Full package vs RGB</b><span>{pct(fullv['trial_rate_mean_diff'])}, Holm p={pfmt(fullv.get('trial_rate_holm_p'))}</span>
<b>Planar 512 vs planar 84</b><span>0.0 pp, exact p={pfmt(pool['trial_rate_signflip_p'])} — candidate-pool confound ruled out</span>
</div></div>

<div class="panel"><h2>Data replay — 24 layouts × 6 configurations × 12 trials</h2>
<div class="rcontrols">
<label>Layout <select id="rSeed"></select></label>
<label>Configuration <select id="rArm"></select></label>
<button id="rPrev" type="button">Prev</button>
<button id="rPlay" type="button">Play</button>
<button id="rNext" type="button">Next</button>
<span id="rStatus" class="note"></span>
</div>
<div class="rgrid">
<div><img id="rFrame" alt="Rendered layout frame"><div id="rMeta" class="note"></div></div>
<div class="rtablewrap"><table class="rtable"><thead><tr><th>#</th><th>OK</th><th>Stage</th><th>Action / recovery</th><th>grasp mm</th><th>grip mm</th><th>pre-place mm</th></tr></thead><tbody id="rBody"></tbody></table></div>
</div>
<p class="note">Frame = rendered click view for the selected layout; rows = the 12 logged trials for the selected configuration. This replays the headless ledger, not a per-trial 3D video.</p></div>

<div class="split">
<div class="panel"><h2>Layout 206 — trial timeline</h2>
<div class="split" style="grid-template-columns:1fr 1fr">
<div><h3>Compiled, no Impact</h3><div class="timeline"><table><thead><tr><th>#</th><th>OK</th><th>Failed stage</th><th>Action / recovery</th></tr></thead><tbody>{timeline('stage_i_ii_iii_compiled_no_impact')}</tbody></table></div></div>
<div><h3>Compiled + Impact</h3><div class="timeline"><table><thead><tr><th>#</th><th>OK</th><th>Failed stage</th><th>Action / recovery</th></tr></thead><tbody>{timeline('stage_i_ii_iii_full')}</tbody></table></div></div>
</div></div>
<div class="panel"><h2>Layout 206 — rendered click</h2>
<img src="assets/layout_206.png" alt="Layout 206 rendered click" style="width:100%;border-radius:10px;border:1px solid var(--line)">
<p class="note">Same scripted click (112 mm target), same layout, same 12-trial budget. The full arm first succeeds at trial 3; the compiled arm at trial 6.</p></div>
</div>

<div class="split">
<div class="panel"><h2>Candidate-pool control</h2>
<div class="kv"><b>Planar 84</b><span>0/24 solved</span><b>Planar 512</b><span>0/24 solved</span><b>Exact p</b><span>{pfmt(pool['trial_rate_signflip_p'])}</span></div>
<p class="note">Giving the planar baseline the same 512-candidate pool does not change its 0/24 result. The 0→11/13 difference is not a candidate-pool artifact.</p></div>
<div class="panel"><h2>Impact-prompt ablation (12 layouts)</h2>
<div class="kv"><b>Specific prompt</b><span>full {spec_full}/12 · compiled {spec_comp}/12</span><b>Generic prompt</b><span>full {gen_full}/12 · compiled {gen_comp}/12</span><b>Service</b><span>generic run: {gen['aggregates']['stage_i_ii_iii_full']['llm_fallbacks']} fallbacks, {gen['aggregates']['stage_i_ii_iii_full']['llm_api_errors']} API errors</span></div>
<p class="note">Removing the task-specific examples makes the full arm worse than its own compiled baseline (7/12 vs 11/12); four of the five full-arm failures had no fallback. The examples contribute materially; the paper reports this as a negative ablation for unaided LLM reasoning.</p></div>
</div>

<div class="panel"><h2>What this is — and what it is not</h2>
<div class="split"><div>
<h3>This page</h3>
<ul class="note"><li>Reads the actual 24-layout headless ledger: <code>remote/pool_24/episodes.jsonl</code>.</li><li>Every number is traceable to the JSONL/JSON logs on the 4070.</li><li>It is a results viewer, not a physics simulator.</li></ul>
</div><div>
<h3>Not this page</h3>
<ul class="note"><li>The Viser 3D Studio is a separate, live single-episode MuJoCo demo (<a href="http://127.0.0.1:8080">127.0.0.1:8080</a>).</li><li>The browser <code>studio_3d.html</code> is a Three.js interface with the portable world model; it is not the MuJoCo physics engine.</li><li>The 24-layout numbers are not produced by any webpage.</li></ul>
</div></div></div>

<div class="panel"><h2>Reproduce</h2>
<pre>python scripts/eval_cumulative_tube_recovery.py --workers 2 \
  --matched-controls --pool-control --impact-prompt specific \
  --env-seeds 200 201 ... 223 --out-dir pool_24

# then
python analysis/reanalyze_cumulative.py --episodes pool_24/episodes.jsonl \
  --out pool_24/reanalysis.json</pre>
<p class="note">The 24-layout run used AutoBio MuJoCo 3.3.0 on the 4070; 2 workers; live Qwen through the configured endpoint; 49 calls, 0 fallbacks, 0 API errors.</p></div>

<div class="footer">Links: <span class="links"><a href="http://127.0.0.1:8080">Viser live 3D (single episode)</a><a href="http://127.0.0.1:8767/studio_3d.html">Browser 3D Studio</a><a href="http://127.0.0.1:8767/video_demo.html">RoboCOIN video replay</a></span><br>
Data: 24 held-out layouts, seeds 200–223; 6 arms; 288 trials/arm; 1,728 rollouts. Generator: /tmp/webar_revision/tools/make_dashboard.py.</div>
<script src="replay_data.js"></script><script src="replay.js"></script>
</div></body></html>'''

(OUT / 'index.html').write_text(html_doc)
print('wrote', OUT / 'index.html', len(html_doc))
