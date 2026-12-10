#!/usr/bin/env python3
"""把同样的汇报内容生成为单文件 HTML 幻灯片。"""
import html, pathlib

def e(t): return html.escape(t, quote=False)

def rich(text):
    """**粗体** -> <b>"""
    out = []
    for i, part in enumerate(text.split("**")):
        if part:
            out.append(f"<b>{e(part)}</b>" if i % 2 else e(part))
    return "".join(out).replace("`", "")

SLIDES = []

def cover(kicker, title, sub, meta):
    SLIDES.append(f'''<section class="slide cover" data-kind="cover">
  <div class="cover-inner">
    <p class="kick">{e(kicker)}</p>
    <h1>{e(title)}</h1>
    <p class="sub">{e(sub)}</p>
  </div>
  <p class="meta">{e(meta)}</p>
</section>''')

def slide(num, title, items, note=None):
    body = []
    for it in items:
        lvl, txt = it if isinstance(it, tuple) else (0, it)
        body.append(f'<li class="l{lvl}">{rich(txt)}</li>')
    notehtml = f'<p class="note">{rich(note)}</p>' if note else ""
    SLIDES.append(f'''<section class="slide">
  <header><span class="num">{e(num)}</span><h2>{e(title)}</h2></header>
  <div class="body"><ul>{''.join(body)}</ul>{notehtml}</div>
</section>''')

def kpi(num, title, cards, closing=None):
    cells = "".join(
        f'<div class="card"><p class="big">{e(big)}</p><p class="lab">{e(lab)}</p>'
        f'<p class="det">{e(det).replace(chr(10), "<br>")}</p></div>'
        for big, lab, det in cards)
    clo = ""
    if closing:
        clo = '<ul class="closing">' + "".join(f"<li>{rich(t)}</li>" for t in closing) + "</ul>"
    SLIDES.append(f'''<section class="slide">
  <header><span class="num">{e(num)}</span><h2>{e(title)}</h2></header>
  <div class="body"><div class="cards c{len(cards)}">{cells}</div>{clo}</div>
</section>''')

# ================= 内容 =================
cover("进度汇报 · 2026-12-10",
      "自 12/09 基线以来的进展",
      "Innov26.WebAR · 面向机器人试管转运的神经符号 WebAR 智能体",
      "基线 docs/STATUS-brief-20261209-offline-crc.md　·　证据 runs/ 与论文私有库")

kpi("00", "一页总览：三条线，两种走势",
    [("4 → 0", "人因技术前置", "P7 相机帧 + P8 调度\n从阻塞到清零"),
     ("0 / 60", "Shadow 外测", "全部无有效测量\n已定位两条根因"),
     ("41 → 54", "论文审计项", "逐字核对指标\n33 页 0 错误"),
     ("2", "硬件真缺口", "试管与试管架\n夹爪制作中")],
    ["**算法与写作**大幅超前：仿真已做到排期 12/24 的检查 08，论文写到指南写作顺序第 4 周。",
     "**硬件与人因**由「零进展」转为「只差试管与试管架」；人因技术前置 P7/P8 已清零。",
     "**Shadow 外测**从「前视迁移成功 600/600」撤回为「视觉端未启动」，两条根因已定位并写入论文。",
     "**修掉 3 个真 bug**（含回放路径必崩的 NameError）；文档与证据链全部可核查。"])

slide("01", "人因前置：P7 / P8 补齐，招募的技术前置清零",
 ["**P7（PRE 相机帧）**：数据集只有 post 帧，PRE 阶段一张画面都没有。查证发现 PRE 帧在生成时已渲染、只是从未写盘 ⇒ 加 `--save-pre-frames`，不消耗随机数。",
  "**封板核验**：117 条重叠、87 条逐字段一致；其余 30 条仅差 `Rc_back[1][0]` 的 **1e-6 舍入**（GPU 原子操作落在舍入边界）。结论如实记录：**1e-6 级可复现，不是位级**。",
  "**P8（拉丁方调度）**：36 条 = 3 块 × 12，三块 regime 组成完全相同；Williams 六序列逐项校验通过；工作台新增 `/api/schedule`。",
  "**端到端**：36 条 × 2 阶段 = **72/72 请求成功**；144 帧落于 `study_assets/`（不进论文库）。",
  "**意义**：协议原写明「P7/P8 未完成前不得开始招募」，该前置现已解除。"],
 "⚠ 顺带查出协议 §2.1 一处数字矛盾：称每 episode 每条件出现 3 次（N=18）/ 4 次（N=24），按其自身块结构实为 2 次每序列、N=18 累计 6 次。设计成立，仅该句需改写后再冻结。")

slide("02", "Shadow 外测：结论改了三次，最后落在「根本没测成」",
 ["**第一版**：前视迁移成功 **600/600**、腕视失败。",
  "**第二版**：核查数据后发现 **600/600 是空计数** —— `in_frame` 由全零的 `est_holes_w` 投影，数的是「世界原点是否在画内」。**撤回**。",
  "**第三版**：60 条**全部** `n_sol = 0`、`res_mm = Infinity`、`visible_ratio = 0`，前视自始至终未产生有效测量。",
  "**今天的定位**：不是「方法不迁移」，而是**检测前端在目标域不启动**。下游配准、信念、门控是**未测**，不是被证伪。",
  "**已写入论文**：§5.1 跨域段落，Limitations 第 4 条改为带实测数字。"],
 "四层独立缺陷各可单独致命：零动作 DifferentialIK 把臂甩离锚点（Shadow 0.3–1 m，XHand 仅 1–3 cm）、obs_buf 读取不刷新、Shadow 无眼在手标定、配准在前视也 0/60。")

slide("03", "Shadow 两条根因：都是门限，不是方法的错",
 ["**根因一 · 硬编码世界坐标门限**：`extract_target_rack_cloud` 写死 `z_band=(0.002,0.085)` 与 `xy_bounds`，编码的是 XHand 世界系（台面 z=0.006 m）。Shadow 台面在 **z=0.83 m** ⇒ 245 个采样点**全部被拒**（XHand 是 3351 中 3193 通过）。",
  "**根因二 · 蓝架掩码的绝对 RGB 上限**：判据含 `r<115`、`g<155`（原为排除青色机器人外壳）。Shadow 架子中位 RGB **(119,159,239)** vs XHand **(59,89,169)** ⇒ 两个上限直接拒掉 **72–85%** 架子像素，残余被 3×3 开运算抹掉。",
  "**分辨率被证伪**：按官方 640×480 声明传感器，包围盒从 19×4 增到 36×7 像素，**掩码在架上仍是 0 命中**。",
  "**为什么不能修**：改阈值 = 改方法，违反「冻结方法、只适配标定/接口」；改场景材质 = 抹掉外测要检验的变化。",
  "**结论**：记为阻塞、保留补测。这正是表 2 问的「失败发生在视觉端」。"])

slide("04", "论文：补上两处指南要求，审计 41 → 54 项",
 ["**表 1 · 任务、数据与权限**：七列，含三行官方数据（38,336 / 43,231 帧、357 步）、三行派生数据、一行**仅评分**明确「合成槽位、真实移架、逐槽遮挡标签永不进 Agent」。",
  "**新增 Discussion 一节**：瓶颈在通道不在规则；EVOI 与重调阈值同为阈值规则、保留的是免重调与标定鲁棒性而非更高准确率；分视角温度改善各自 ECE 却恶化合并值。",
  "**新增 §5.1 溯源 + 表 2**：13 类结果的分母与计数约定。点明配对比较在**父布局层**重采样（40 个父布局 = 40 个重采样单元，不是 120）。",
  "**审计扩展**：41 → **54 项**逐字核对，新增官方数据规模、`left never read`、两个新 label 的存在性断言。",
  "**现状**：33 页、0 error、0 未定义引用、0 overfull、摘要 245 词、0 禁用词。"],
 "放置过程修了三处：resizebox 与 p 列在本类下编译失败 → 改普通 tabular；表放章末时漂到 Discussion/Conclusion 之后（读序全乱）→ 锚回首次引用处；caption 引号触发审计反引号规则 → 改 emph。")

slide("05", "一条可报告的方法学限制：绝对 RGB 上限",
 ["**发现**：论文原写「数字孪生与实机实时流都用 HSV 分割」。核查代码后是**两条不同的前端**：",
  (1, "数字孪生：`segment_rack_blue_mask` —— **绝对 RGB 通道上限**"),
  (1, "实机实时流：`segment_rack_hsv_mask` —— **真 HSV**（OpenCV inRange，色相 97–125）"),
  "**已更正**为分别陈述；消融表的「HSV Heuristic」不动（`hsv_cap_pseudo_probs` 确是 HSV 判据）。",
  "**意义**：这不是配置事故，而是方法前端的**稳健性边界** —— 同域通过率 89.7%，跨域只有 15.5–25.0%。对实机部署是直接警示：真机光照变化比仿真更大。",
  "**下一步**：相机已到，可先量真实场景下的掩码通过率；试管到货后再量橙色管盖深度有效率。"])

kpi("06", "硬件：相机与两个底座全部到位",
    [("D435i", "固定前视 RGB-D", "内参 607.08 / 606.44\n必须固定安装"),
     ("500W UVC", "腕载相机", "2.8 mm；内参未知\n需 A4 靶标标定"),
     ("2 个底座", "俯览支架 + 腕部夹具", "两项外参标定的前提"),
     ("A4 靶标", "标定板", "ArUco id0–3 + 8×6 棋盘\n已导出 PDF 可直接打印")],
    ["**可立即开工**（不依赖试管）：前视内参核验、`T_base^front`、UVC 内参、`T_ee^wrist`、深度尺度校验、桌面平面拟合。",
     "**calibration.yaml 现状**：全部为仿真值，实机外参一格都还没有。"])

slide("07", "硬件账目修正：一个底座用途、一台相机身份都被我说反过",
 ["**更正一**：我原先把 D435i 归到腕载。查代码后是 **D435 = 固定前视**（`parent_body = table/vention table`，内参 607.08），**D405 才是腕载**；而实机计划自始就用 500W UVC，D405 只是仿真替身。",
  "**更正二**：我把「俯览支架」说成侧向用途。文档明写它是 **`T_base^front` 标定的前提**，用户最初的理解是对的。",
  "**更正三**：我曾断言「UVC 模组 / 盲评相机 / 腕部夹具 / 俯览支架在项目里查不到、无法核实」并删掉页面内容 —— 它们全写在 `experiments/realsense_camera_20261208/CALIB-20261208-d435i.md`。**我只搜了 docs/ 与 runs/，漏了 experiments/**。",
  "**教训**：断言「不存在」之前必须把搜索范围说清楚，否则就是在制造假阻塞。"])

slide("08", "修掉的真 bug：两个在生产路径上，一个在我自己的工具里",
 ["**`evaluate_scene` 中 `pol` 未定义** —— 定义的是 `pol_post`，调用写 `pol` ⇒ 回放模式下**任何 episode 都会抛 NameError**。已修，并保留实时路径与 PRE 块各自的 `pol`。",
  "**`clear_skip_demo_sample.json` 复用 `episode_id: p096_test_moved`**，且在试次池之后合并，把该试次的图悄悄换成 demo 的。已把池子改为最后合并（它是这 36 条的权威来源）。",
  "**证据页分隔符与内容撞车** —— 用 `§` 分隔条目，而说明里本身就写 `REPORT.md §一 交付清单`，路径被切碎后发出去 ⇒ 大量 `bad_request`。改用控制字符并从源映射重建。",
  "**目录被当文件读** —— 20 条证据是目录，`read()` 拒绝。改为 `list()`，按钮文案区分「查看 / 列出」。",
  "**一次替换静默失败却打印成功** —— 模式用双引号、文件是单引号。现所有脚本化替换**必须断言匹配数**。"],
 "全量扫测：48 项 / 101 个按钮 / 101 次点击 / 48 次文件调用（32 读 + 16 列目录）/ 畸形路径 0 / 异常 0。")

slide("09", "文档与可视化：写作组三份交付物 + 可核查的路线图",
 ["**`docs/DATA-DICTIONARY-AND-METRICS.md`**：数据字典（11 种数据的规模/来源/可见性 + 三层字段）、指标对照表（指南四图两表 → 论文实物）、种子表（`cfg.seed`、`10000+pid`、抖动范围、2 mm 噪声、20×8 网格、池种子）。",
  "**写作组状态更正**：检查 01/03/04 由「未开始」改为「部分」——指标对照表、ARTHUR 与选视文献、数据字典与种子表其实都已交付。检查 02/05 仍未开始，并写明卡点。",
  "**路线图页面**：roadmap.sh 风格，48 个工作项，**每项挂可核查证据**（文件路径 + 该处断言）；文件可点开看内容、图片直接显示、目录可列、hover 出预览。",
  "**进度口径**：48 项中 **34 项**有实质产出（71%），阻塞由 7 降到 5。"])

slide("10", "仍未完成与下一步",
 ["**硬件阻塞**：试管与试管架未到（阻塞检查 07 实臂闭环、检查 10 全部、橙色管盖深度、`seat_z` 重标定）；夹爪制作中；盲评相机无（可用独立观察员替代）。",
  "**人因**：技术前置已清，剩伦理手续与协议文字裁定；之后 5 人预试 → 招募。",
  "**论文**：图 4（操作员首次处置）需人因数据，N=0 时无法产出；**表 2（域迁移/关系/实物）仍缺**，仅 Shadow-Tube 一格有数据。",
  "**可立即做**：实机标定脚本（内参核验 + 两个眼在手 + 深度尺度 + 桌面平面），试管到货即接上；检查 09 的失败台账。",
  "**不可解除**：母文表 II 的学习策略复刻（无 checkpoint、V100 不支持 CUDA 13/bf16），只能引用不复现。"])

slide("11", "需要 PI 裁定的三件事",
 ["**① 协议 §2.1 的数字**：称每 episode 每条件 3 次 / 4 次，按其块结构应为 2 次每序列（N=18 累计 6 次、N=24 为 8 次）。设计成立，请裁定改写措辞后冻结。",
  "**② Shadow 外测的写法**：按「域未就绪 + 两条实测根因 + 视觉端失败」定稿（当前处理），还是投入时间改掉世界系与掩码上限再做第二条件（违反冻结约束，需授权）。",
  "**③ 检查 03 裁定单签收**：`docs/CHECK03-RULING-20261211.md` 末尾三规则与二选一仍待签。"],
 "另：指南表 2 的其余格子（离心机关系探针、实机建议 / 执行 / 终孔）在试管架子到货前无法填。")

# ================= 输出 =================
total = len(SLIDES)
body = "\n".join(
    s.replace('class="slide', f'data-i="{i}" class="slide', 1) if i else s
    for i, s in enumerate(SLIDES))
# 给每页加页脚与计数
pages = []
for i, s in enumerate(SLIDES):
    marker = "</section>"
    foot = (f'<footer><span>Innov26.WebAR · 进度汇报 · 2026-12-10</span>'
            f'<span class="pg">{i + 1} / {total}</span></footer>' if i else "")
    pages.append(s.replace(marker, foot + marker, 1))
body = "\n".join(pages)

doc = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>进度汇报 · 2026-12-10</title>
<style>
:root {{
  --dark:#12141a; --ink:#1b1f27; --dim:#5c6470; --line:#dfe3e8;
  --accent:#2f6fd0; --gold:#f0b429; --note:#8a4b00; --notebg:#fff4e5;
  --page:#e9ebef;
}}
* {{ box-sizing: border-box; }}
html, body {{ height: 100%; margin: 0; }}
body {{
  background: var(--page); color: var(--ink);
  font: 400 16px/1.5 system-ui, -apple-system, "Noto Sans CJK SC", "PingFang SC", sans-serif;
  display: grid; place-items: center; padding: 18px;
}}

/* ---------- 舞台：固定 16:9，内部用容器单位缩放 ---------- */
.stage {{
  width: min(100%, calc((100dvh - 96px) * 16 / 9));
  aspect-ratio: 16 / 9;
  container-type: size;
  position: relative;
  background: #fff;
  border-radius: 10px;
  box-shadow: 0 10px 40px rgba(12,16,24,.18);
  overflow: hidden;
}}
.slide {{ display: none; position: absolute; inset: 0; padding: 4cqw 4.4cqw 3.4cqw; }}
.slide.active {{ display: flex; flex-direction: column; }}

/* ---------- 封面 ---------- */
.cover {{ background: var(--dark); color: #fff; display: none; }}
.cover.active {{ display: flex; flex-direction: column; justify-content: center; }}
.cover .kick {{ color: var(--gold); font-size: 1.35cqw; letter-spacing: .06em; margin: 0 0 1.2cqw; }}
.cover h1 {{ font-size: 4.6cqw; line-height: 1.15; margin: 0 0 2.4cqw; font-weight: 800; letter-spacing: -.01em; }}
.cover .sub {{ color: #b9c0cc; font-size: 1.75cqw; margin: 0; }}
.cover .meta {{ position: absolute; left: 4.4cqw; right: 4.4cqw; bottom: 3.4cqw; color: #7c8798; font-size: 1.15cqw; }}

/* ---------- 内容页 ---------- */
header {{ flex: none; display: flex; align-items: center; gap: 1.6cqw; background: var(--dark);
  margin: -4cqw -4.4cqw 0; padding: 2.1cqw 4.4cqw; }}
header .num {{ color: var(--gold); font-weight: 800; font-size: 2.1cqw; font-variant-numeric: tabular-nums; }}
header h2 {{ color: #fff; font-size: 2.3cqw; margin: 0; font-weight: 700; letter-spacing: -.005em; }}

.body {{ flex: 1; min-height: 0; display: flex; flex-direction: column; justify-content: center; margin-top: 1.2cqw; }}
ul {{ list-style: none; margin: 0; padding: 0; }}
li {{ position: relative; padding-left: 1.5cqw; margin-bottom: 1.05cqw; font-size: 1.55cqw; line-height: 1.66; }}
li::before {{ content: "▪"; position: absolute; left: 0; color: var(--accent); }}
li.l1 {{ margin-left: 1.5cqw; font-size: 1.34cqw; color: var(--dim); }}
li.l1::before {{ content: "–"; color: #9aa3b0; }}
b {{ color: var(--accent); font-weight: 700; }}

.note {{ margin: 1.8cqw 0 0; background: var(--notebg); color: var(--note);
  border-radius: .6cqw; padding: 1.15cqw 1.4cqw; font-size: 1.25cqw; line-height: 1.6; }}
.note b, .closing b {{ color: var(--note); }}
.closing b {{ color: var(--accent); }}

/* ---------- KPI ---------- */
.cards {{ display: grid; gap: 1.3cqw; }}
.cards.c4 {{ grid-template-columns: repeat(4, 1fr); }}
.cards.c3 {{ grid-template-columns: repeat(3, 1fr); }}
.card {{ background: #f2f4f7; border-radius: .7cqw; padding: 1.5cqw 1.4cqw; }}
.card .big {{ color: var(--accent); font-size: 3.2cqw; font-weight: 800; margin: 0 0 1.5cqw;
  font-variant-numeric: tabular-nums; line-height: 1.1; }}
.card .lab {{ font-weight: 700; font-size: 1.42cqw; margin: 0 0 .7cqw; }}
.card .det {{ color: var(--dim); font-size: 1.15cqw; margin: 0; line-height: 1.55; }}
.closing {{ margin-top: 2.1cqw; }}
.closing li {{ font-size: 1.52cqw; }}

/* ---------- 页脚 ---------- */
footer {{ position: absolute; left: 4.4cqw; right: 4.4cqw; bottom: 2.1cqw;
  display: flex; justify-content: space-between; color: #8a93a0; font-size: 1cqw;
  border-top: 1px solid var(--line); padding-top: .8cqw; }}

/* ---------- 控制条 ---------- */
.controls {{ position: fixed; right: 20px; bottom: 16px; display: flex; align-items: center; gap: 10px;
  background: rgba(255,255,255,.94); border: 1px solid var(--line); border-radius: 999px;
  padding: 6px 10px; box-shadow: 0 6px 20px rgba(12,16,24,.12); }}
.controls button {{ font: inherit; font-size: 14px; width: 34px; height: 34px; border-radius: 50%;
  border: 1px solid var(--line); background: #fff; color: var(--ink); cursor: pointer; }}
.controls button:hover {{ border-color: var(--accent); color: var(--accent); }}
.controls button:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
.controls .count {{ font-size: 13px; color: var(--dim); font-variant-numeric: tabular-nums; padding: 0 4px; }}
.bar {{ position: fixed; left: 0; right: 0; bottom: 0; height: 3px; background: #d8dce3; }}
.bar i {{ display: block; height: 100%; width: 0; background: var(--accent); transition: width .18s ease; }}
@media (prefers-reduced-motion: reduce) {{ .bar i {{ transition: none; }} }}

/* ---------- 打印：一页一张 ---------- */
@media print {{
  @page {{ size: 33.87cm 19.05cm; margin: 0; }}
  body {{ display: block; padding: 0; background: #fff; }}
  .stage {{ width: 100%; aspect-ratio: auto; box-shadow: none; border-radius: 0; }}
  .slide {{ display: block; position: relative; inset: auto; height: 19.05cm;
    page-break-after: always; break-after: page; }}
  .slide:not(.active) {{ display: block; }}
  .cover {{ display: flex !important; }}
  .controls, .bar {{ display: none; }}
}}
</style>
</head>
<body>
<main class="stage" id="stage">
{body}
</main>

<nav class="controls" aria-label="翻页">
  <button type="button" id="prev" aria-label="上一页">‹</button>
  <span class="count" id="count" aria-live="polite">1 / {total}</span>
  <button type="button" id="next" aria-label="下一页">›</button>
</nav>
<div class="bar" aria-hidden="true"><i id="bar"></i></div>

<script>
(function () {{
  var slides = Array.prototype.slice.call(document.querySelectorAll('.slide'));
  var count = document.getElementById('count');
  var bar = document.getElementById('bar');
  var i = 0;
  function show(n) {{
    i = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach(function (s, k) {{ s.classList.toggle('active', k === i); }});
    count.textContent = (i + 1) + ' / ' + slides.length;
    bar.style.width = ((i + 1) / slides.length * 100) + '%';
    if (history.replaceState) history.replaceState(null, '', '#' + (i + 1));
  }}
  document.getElementById('prev').addEventListener('click', function () {{ show(i - 1); }});
  document.getElementById('next').addEventListener('click', function () {{ show(i + 1); }});
  document.addEventListener('keydown', function (ev) {{
    if (ev.key === 'ArrowRight' || ev.key === 'PageDown' || ev.key === ' ') {{ ev.preventDefault(); show(i + 1); }}
    else if (ev.key === 'ArrowLeft' || ev.key === 'PageUp') {{ ev.preventDefault(); show(i - 1); }}
    else if (ev.key === 'Home') {{ ev.preventDefault(); show(0); }}
    else if (ev.key === 'End') {{ ev.preventDefault(); show(slides.length - 1); }}
  }});
  var start = parseInt((location.hash || '').replace('#', ''), 10);
  show(isFinite(start) && start > 0 ? start - 1 : 0);
}})();
</script>
</body>
</html>
'''
out = pathlib.Path("progress-20261210.html")
out.write_text(doc, encoding="utf-8")
print(f"写出 {out}：{total} 页、{out.stat().st_size//1024} KB")
