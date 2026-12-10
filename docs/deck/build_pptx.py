#!/usr/bin/env python3
"""直接生成 PPTX（OOXML），不依赖 python-pptx。"""
import zipfile, html, pathlib

W, H = 33.87, 19.05                 # cm
EMU = 360000                        # 1 cm
SW, SH = int(W*EMU), int(H*EMU)
DARK, ACCENT, GOLD = "12141A", "2F6FD0", "F0B429"
FONT = "Noto Sans CJK SC"

def e(t): return html.escape(t, quote=False)
def C(v): return int(float(v)*EMU)
def inch(v): return int(v)

_sid = [1]
def nid():
    _sid[0] += 1
    return _sid[0]

def run(text, sz, color, bold=False, italic=False):
    text = text.replace("`", "")
    sz = int(sz*100)
    props = f'lang="zh-CN" sz="{sz}"' + (' b="1"' if bold else "") + (' i="1"' if italic else "")
    return (f'<a:r><a:rPr {props} dirty="0"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="{FONT}"/><a:ea typeface="{FONT}"/></a:rPr><a:t>{e(text)}</a:t></a:r>')

def para(segs, sz=13, color="1B1F27", bold=False, bullet=None, marL=0, indent=0, space_before=0, algn="l", accent_bold=False):
    """segs: str 或 [(text, bold)]"""
    if isinstance(segs, str):
        segs = [(segs, bold)]
    ppr = f'<a:pPr algn="{algn}"'
    if marL or indent:
        ppr += f' marL="{C(marL)}" indent="{C(indent)}"'
    if space_before:
        ppr += f'><a:spcBef><a:spcPts val="{int(space_before*100)}"/></a:spcBef>'
        ppr += (f'<a:buFont typeface="Arial"/><a:buChar char="{bullet}"/>' if bullet else '<a:buNone/>')
        ppr += '</a:pPr>'
    else:
        ppr += '>'
        ppr += (f'<a:buFont typeface="Arial"/><a:buChar char="{bullet}"/>' if bullet else '<a:buNone/>')
        ppr += '</a:pPr>'
    body = "".join(run(t, sz, ACCENT if (b and accent_bold) else color, b, False) for t, b in segs)
    return f'<a:p>{ppr}{body}</a:p>'

def split_bold(text):
    out = []
    for i, part in enumerate(text.split("**")):
        if part:
            out.append((part, i % 2 == 1))
    return out

def textbox(x, y, w, h, paras, anchor="t", inset=0.25):
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{nid()}" name="tb"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{C(x)}" y="{C(y)}"/><a:ext cx="{C(w)}" cy="{C(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="{C(inset)}" rIns="{C(inset)}" tIns="{C(0.1)}" bIns="{C(0.1)}" anchor="{anchor}"><a:normAutofit/></a:bodyPr>'
            f'<a:lstStyle/>{"".join(paras)}</p:txBody></p:sp>')

def shade(x, y, w, h, color):
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{nid()}" name="bg"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{C(x)}" y="{C(y)}"/><a:ext cx="{C(w)}" cy="{C(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody></p:sp>')

slides = []

def title_slide(kicker, title, sub, meta):
    slides.append([
        shade(0, 0, W, H, DARK),
        textbox(2.6, 5.0, 28.5, 1.2, [para(kicker, 13, GOLD, True)]),
        textbox(2.6, 6.2, 28.5, 3.6, [para(title, 32, "FFFFFF", True)]),
        textbox(2.6, 10.2, 28.5, 2.0, [para(sub, 14, "B9C0CC")]),
        textbox(2.6, 15.4, 28.5, 2.2, [para(meta, 10.5, "7C8798")]),
    ])

def content(num, title, items, note=None):
    body = []
    for it in items:
        lvl, txt = it if isinstance(it, tuple) else (0, it)
        if lvl == 0:
            body.append(para(split_bold(txt), sz=16, bullet="▪", marL=0.65, indent=-0.65, space_before=0.42, accent_bold=True))
        else:
            body.append(para(split_bold(txt), sz=13, color="4B5563", bullet="–", marL=1.7, indent=-0.55, space_before=0.08, accent_bold=True))
    top = [
        shade(0, 0, W, 2.75, DARK),
        textbox(1.4, 0.45, 2.6, 1.8, [para(num, 19, GOLD, True)], anchor="ctr"),
        textbox(3.6, 0.35, 28.6, 2.0, [para(title, 20, "FFFFFF", True)], anchor="ctr"),
        textbox(1.6, 3.1, 30.6, (12.2 if note else 14.6), body, anchor="ctr"),
    ]
    if note:
        top.append(shade(1.6, 15.55, 30.6, 1.75, "FFF4E5"))
        top.append(textbox(1.75, 15.62, 30.3, 1.62, [para(split_bold(note), 11.5, "8A4B00", accent_bold=True)]))
    slides.append(top)

def kpi(num, title, blocks, closing=None):
    body = [
        shade(0, 0, W, 2.75, DARK),
        textbox(1.4, 0.45, 2.6, 1.8, [para(num, 19, GOLD, True)], anchor="ctr"),
        textbox(3.6, 0.35, 28.6, 2.0, [para(title, 20, "FFFFFF", True)], anchor="ctr"),
    ]
    n = len(blocks); cw = 30.6 / n
    for i, (big, lab, det) in enumerate(blocks):
        x = 1.6 + i*cw
        body.append(shade(x+0.15, 3.35, cw-0.5, 7.7, "F2F4F7"))
        body.append(textbox(x+0.28, 3.6, cw-0.9, 2.2, [para(big, 30, ACCENT, True)]))
        body.append(textbox(x+0.28, 6.7, cw-0.9, 1.4, [para(lab, 13, "1B1F27", True)]))
        body.append(textbox(x+0.28, 8.1, cw-0.9, 2.7, [para(l, 10.5, "5C6470") for l in det.split("\n")]))
    if closing:
        body.append(textbox(1.6, 11.9, 30.6, 5.2,
                            [para(split_bold(t), sz=14.5, bullet="▪", marL=0.6, indent=-0.6,
                                  space_before=0.34, accent_bold=True) for t in closing]))
    slides.append(body)

# ================= 内容 =================
title_slide("进度汇报 · 2026-12-10",
            "自 12/09 基线以来的进展",
            "Innov26.WebAR · 面向机器人试管转运的神经符号 WebAR 智能体",
            "基线：docs/STATUS-brief-20261209-offline-crc.md　证据：runs/ 与论文私有库")

kpi("00", "一页总览：三条线，两种走势",
    [("4 → 0", "人因技术前置", "P7 相机帧 + P8 调度\n从阻塞到清零"),
     ("0 / 60", "Shadow 外测", "全部无有效测量\n已定位两条根因"),
     ("41 → 54", "论文审计项", "逐字核对指标\n33 页 0 错误"),
     ("2", "硬件真缺口", "试管与试管架\n夹爪制作中")],
    ["**算法与写作**大幅超前：仿真已做到排期 12/24 的检查 08，论文写到指南写作顺序第 4 周。",
     "**硬件与人因**由「零进展」转为「只差试管与试管架」；人因技术前置 P7/P8 已清零。",
     "**Shadow 外测**从「前视迁移成功 600/600」撤回为「视觉端未启动」，两条根因已定位并写入论文。",
     "**修掉 3 个真 bug**（含回放路径必崩的 NameError）；文档与证据链全部可核查。"])

content("01", "人因前置：P7 / P8 补齐，招募的技术前置清零",
 ["**P7（PRE 相机帧）**：数据集只有 post 帧，PRE 阶段一张画面都没有。查证发现 PRE 帧在生成时已渲染、只是从未写盘 ⇒ 加 `--save-pre-frames`，不消耗随机数。",
  "**封板核验**：117 条重叠、87 条逐字段一致；其余 30 条仅差 `Rc_back[1][0]` 的 **1e-6 舍入**（GPU 原子操作落在舍入边界）。结论如实记录：**1e-6 级可复现，不是位级**。",
  "**P8（拉丁方调度）**：36 条 = 3 块 × 12，三块 regime 组成完全相同；Williams 六序列逐项校验通过；工作台新增 `/api/schedule`。",
  "**端到端**：36 条 × 2 阶段 = **72/72 请求成功**；144 帧落于 `study_assets/`（不进论文库）。",
  "**意义**：协议原写明「P7/P8 未完成前不得开始招募」，该前置现已解除。"],
 "⚠ 顺带查出协议 §2.1 一处数字矛盾：称每 episode 每条件出现 3 次（N=18）/ 4 次（N=24），按其自身块结构实为 2 次每序列、N=18 累计 6 次。设计成立，仅该句需改写后再冻结。")

content("02", "Shadow 外测：结论改了三次，最后落在「根本没测成」",
 ["**第一版**：前视迁移成功 **600/600**、腕视失败。",
  "**第二版**：核查数据后发现 **600/600 是空计数** —— `in_frame` 由全零的 `est_holes_w` 投影，数的是「世界原点是否在画内」。**撤回**。",
  "**第三版**：60 条**全部** `n_sol = 0`、`res_mm = Infinity`、`visible_ratio = 0`，前视自始至终未产生有效测量。",
  "**今天的定位**：不是「方法不迁移」，而是**检测前端在目标域不启动**。下游配准、信念、门控是**未测**，不是被证伪。",
  "**已写入论文**：§5.1 跨域段落，Limitations 第 4 条改为带实测数字。"],
 "四层独立缺陷各可单独致命：零动作 DifferentialIK 把臂甩离锚点（Shadow 0.3–1 m，XHand 仅 1–3 cm）、obs_buf 读取不刷新、Shadow 无眼在手标定、配准在前视也 0/60。")

content("03", "Shadow 两条根因：都是门限，不是方法的错",
 ["**根因一 · 硬编码世界坐标门限**：`extract_target_rack_cloud` 写死 `z_band=(0.002,0.085)` 与 `xy_bounds`，编码的是 XHand 世界系（台面 z=0.006 m）。Shadow 台面在 **z=0.83 m** ⇒ 245 个采样点**全部被拒**（XHand 是 3351 中 3193 通过）。",
  "**根因二 · 蓝架掩码的绝对 RGB 上限**：判据含 `r<115`、`g<155`（原为排除青色机器人外壳）。Shadow 架子中位 RGB **(119,159,239)** vs XHand **(59,89,169)** ⇒ 两个上限直接拒掉 **72–85%** 架子像素，残余被 3×3 开运算抹掉。",
  "**分辨率被证伪**：按官方 640×480 声明传感器，包围盒从 19×4 增到 36×7 像素，**掩码在架上仍是 0 命中**。",
  "**为什么不能修**：改阈值 = 改方法，违反「冻结方法、只适配标定/接口」；改场景材质 = 抹掉外测要检验的变化。",
  "**结论**：记为阻塞、保留补测。这正是表 2 问的「失败发生在视觉端」。"],
 None)

content("04", "论文：补上两处指南要求，审计 41 → 54 项",
 ["**表 1 · 任务、数据与权限**：七列，含三行官方数据（38,336 / 43,231 帧、357 步）、三行派生数据、一行**仅评分**明确「合成槽位、真实移架、逐槽遮挡标签永不进 Agent」。",
  "**新增 Discussion 一节**：瓶颈在通道不在规则；EVOI 与重调阈值同为阈值规则、保留的是免重调与标定鲁棒性而非更高准确率；分视角温度改善各自 ECE 却恶化合并值；跨域失败给部署的教训。",
  "**新增 §5.1 溯源 + 表 2**：13 类结果的分母与计数约定。点明配对比较在**父布局层**重采样（40 个父布局 = 40 个重采样单元，不是 120）。",
  "**审计扩展**：41 → **54 项**逐字核对，新增官方数据规模、`left never read`、两个新 label 的存在性断言。",
  "**现状**：33 页、0 error、0 未定义引用、0 overfull、摘要 245 词、0 禁用词。"],
 "放置过程修了三处：resizebox 与 p 列在本类下编译失败 → 改普通 tabular；表放章末时漂到 Discussion/Conclusion 之后（读序全乱）→ 锚回首次引用处；caption 引号触发审计反引号规则 → 改 emph。")

content("05", "一条可报告的方法学限制：绝对 RGB 上限",
 ["**发现**：论文原写「数字孪生与实机实时流都用 HSV 分割」。核查代码后是**两条不同的前端**：",
  (1, "数字孪生：`segment_rack_blue_mask` —— **绝对 RGB 通道上限**"),
  (1, "实机实时流：`segment_rack_hsv_mask` —— **真 HSV**（OpenCV inRange，色相 97–125）"),
  "**已更正**为分别陈述；消融表的「HSV Heuristic」不动（`hsv_cap_pseudo_probs` 确是 HSV 判据）。",
  "**意义**：这不是配置事故，而是方法前端的**稳健性边界** —— 同域通过率 89.7%，跨域只有 15.5–25.0%。对实机部署是直接警示：真机光照变化比仿真更大。",
  "**下一步**：相机已到，可先量真实场景下的掩码通过率；试管到货后再量橙色管盖深度有效率。"],
 None)

kpi("06", "硬件：相机与两个底座全部到位",
    [("D435i", "固定前视 RGB-D", "内参 607.08 / 606.44\n必须固定安装"),
     ("500W UVC", "腕载相机", "2.8 mm；内参未知\n需 A4 靶标标定"),
     ("2 个底座", "俯览支架 + 腕部夹具", "两项外参标定的前提"),
     ("A4 靶标", "标定板", "ArUco id0–3 + 8×6 棋盘\n已导出 PDF 可直接打印")],
    ["**可立即开工**（不依赖试管）：前视内参核验、`T_base^front`、UVC 内参、`T_ee^wrist`、深度尺度校验、桌面平面拟合。",
     "**calibration.yaml 现状**：全部为仿真值，实机外参一格都还没有。"])

content("07", "硬件账目修正：一个底座用途、一台相机身份都被我说反过",
 ["**更正一**：我原先把 D435i 归到腕载。查代码后是 **D435 = 固定前视**（`parent_body = table/vention table`，内参 607.08），**D405 才是腕载**；而实机计划自始就用 500W UVC，D405 只是仿真替身。",
  "**更正二**：我把「俯览支架」说成侧向用途。文档明写它是 **`T_base^front` 标定的前提**，用户最初的理解是对的。",
  "**更正三**：我曾断言「UVC 模组 / 盲评相机 / 腕部夹具 / 俯览支架在项目里查不到、无法核实」并删掉页面内容 —— 它们全写在 `experiments/realsense_camera_20261208/CALIB-20261208-d435i.md`。**我只搜了 docs/ 与 runs/，漏了 experiments/**。",
  "**教训**：断言「不存在」之前必须把搜索范围说清楚，否则就是在制造假阻塞。"],
 None)

content("08", "修掉的真 bug：两个在生产路径上，一个在我自己的工具里",
 ["**`evaluate_scene` 中 `pol` 未定义** —— 定义的是 `pol_post`，调用写 `pol` ⇒ 回放模式下**任何 episode 都会抛 NameError**。已修，并保留实时路径与 PRE 块各自的 `pol`。",
  "**`clear_skip_demo_sample.json` 复用 `episode_id: p096_test_moved`**，且在试次池之后合并，把该试次的图悄悄换成 demo 的。已把池子改为最后合并（它是这 36 条的权威来源）。",
  "**证据页分隔符与内容撞车** —— 用 `§` 分隔条目，而说明里本身就写 `REPORT.md §一 交付清单`，路径被切碎后发出去 ⇒ 大量 `bad_request`。改用控制字符并从源映射重建。",
  "**目录被当文件读** —— 20 条证据是目录，`read()` 拒绝。改为 `list()`，按钮文案区分「查看 / 列出」。",
  "**一次替换静默失败却打印成功** —— 模式用双引号、文件是单引号。现所有脚本化替换**必须断言匹配数**。"],
 "全量扫测：48 项 / 101 个按钮 / 101 次点击 / 48 次文件调用（32 读 + 16 列目录）/ 畸形路径 0 / 异常 0。")

content("09", "文档与可视化：写作组三份交付物 + 可核查的路线图",
 ["**`docs/DATA-DICTIONARY-AND-METRICS.md`**：数据字典（11 种数据的规模/来源/可见性 + 三层字段）、指标对照表（指南四图两表 → 论文实物）、种子表（`cfg.seed`、`10000+pid`、抖动范围、2 mm 噪声、20×8 网格、池种子）。",
  "**写作组状态更正**：检查 01/03/04 由「未开始」改为「部分」——指标对照表、ARTHUR 与选视文献、数据字典与种子表其实都已交付。检查 02/05 仍未开始，并写明卡点。",
  "**路线图页面**：roadmap.sh 风格，48 个工作项，**每项挂可核查证据**（文件路径 + 该处断言）；文件可点开看内容、图片直接显示、目录可列、hover 出预览。",
  "**进度口径**：48 项中 **34 项**有实质产出（71%），阻塞由 7 降到 5。"],
 None)

content("10", "仍未完成与下一步",
 ["**硬件阻塞**：试管与试管架未到（阻塞检查 07 实臂闭环、检查 10 全部、橙色管盖深度、`seat_z` 重标定）；夹爪制作中；盲评相机无（可用独立观察员替代）。",
  "**人因**：技术前置已清，剩伦理手续与协议文字裁定；之后 5 人预试 → 招募。",
  "**论文**：图 4（操作员首次处置）需人因数据，N=0 时无法产出；**表 2（域迁移/关系/实物）仍缺**，仅 Shadow-Tube 一格有数据。",
  "**可立即做**：实机标定脚本（内参核验 + 两个眼在手 + 深度尺度 + 桌面平面），试管到货即接上；检查 09 的失败台账。",
  "**不可解除**：母文表 II 的学习策略复刻（无 checkpoint、V100 不支持 CUDA 13/bf16），只能引用不复现。"],
 None)

content("11", "需要 PI 裁定的三件事",
 ["**① 协议 §2.1 的数字**：称每 episode 每条件 3 次 / 4 次，按其块结构应为 2 次每序列（N=18 累计 6 次、N=24 为 8 次）。设计成立，请裁定改写措辞后冻结。",
  "**② Shadow 外测的写法**：按「域未就绪 + 两条实测根因 + 视觉端失败」定稿（当前处理），还是投入时间改掉世界系与掩码上限再做第二条件（违反冻结约束，需授权）。",
  "**③ 检查 03 裁定单签收**：`docs/CHECK03-RULING-20261211.md` 末尾三规则与二选一仍待签。"],
 "另：指南表 2 的其余格子（离心机关系探针、实机建议 / 执行 / 终孔）在试管架子到货前无法填。")

# ================= 打包 PPTX =================
def footer(num, total):
    return [
        shade(1.6, 17.55, 30.6, 0.03, "D8DCE3"),
        textbox(1.6, 17.7, 20, 1.0, [para("Innov26.WebAR · 进度汇报 · 2026-12-10", 9, "8A93A0")]),
        textbox(26.0, 17.7, 6.2, 1.0, [para(f"{num} / {total}", 9, "8A93A0", algn="r")]),
    ]

def slide_xml(shapes):
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
            '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            + "".join(shapes) +
            '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>')

BLANK_LAYOUT = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
 '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">'
 '<p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
 '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
 '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')

MASTER = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
 '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
 '<p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
 '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
 '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
 '</p:spTree></p:cSld>'
 '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" '
 'accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
 '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
 '<p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>')

THEME = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
 '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="T">'
 '<a:themeElements><a:clrScheme name="C">'
 '<a:dk1><a:srgbClr val="000000"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
 '<a:dk2><a:srgbClr val="12141A"/></a:dk2><a:lt2><a:srgbClr val="F2F4F7"/></a:lt2>'
 '<a:accent1><a:srgbClr val="2F6FD0"/></a:accent1><a:accent2><a:srgbClr val="F0B429"/></a:accent2>'
 '<a:accent3><a:srgbClr val="1F7A4D"/></a:accent3><a:accent4><a:srgbClr val="B3261E"/></a:accent4>'
 '<a:accent5><a:srgbClr val="5C6470"/></a:accent5><a:accent6><a:srgbClr val="8A4B00"/></a:accent6>'
 '<a:hlink><a:srgbClr val="2F6FD0"/></a:hlink><a:folHlink><a:srgbClr val="5C6470"/></a:folHlink>'
 '</a:clrScheme><a:fontScheme name="F"><a:majorFont><a:latin typeface="' + FONT + '"/>'
 '<a:ea typeface="' + FONT + '"/><a:cs typeface=""/></a:majorFont>'
 '<a:minorFont><a:latin typeface="' + FONT + '"/><a:ea typeface="' + FONT + '"/><a:cs typeface=""/></a:minorFont>'
 '</a:fontScheme><a:fmtScheme name="F"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
 '</a:fillStyleLst><a:lnStyleLst><a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
 '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
 '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>'
 '</a:fmtScheme></a:themeElements></a:theme>')

NS_P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
NS_R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'

for i, sl in enumerate(slides):
    if i > 0:
        sl.extend(footer(i, len(slides)))

n = len(slides)
sld_ids = "".join(f'<p:sldId id="{256+i}" r:id="rId{i+2}"/>' for i in range(n))
pres = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
 f'<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="{NS_R}" xmlns:p="{NS_P}">'
 '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
 f'<p:sldIdLst>{sld_ids}</p:sldIdLst>'
 f'<p:sldSz cx="{SW}" cy="{SH}"/><p:notesSz cx="6858000" cy="9144000"/>'
 '</p:presentation>')

pres_rels = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
 '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
 '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>']
for i in range(n):
    pres_rels.append(f'<Relationship Id="rId{i+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i+1}.xml"/>')
pres_rels.append('</Relationships>')
pres_rels = "".join(pres_rels)

master_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
 '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
 '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
 '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
 '</Relationships>')

layout_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
 '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
 '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
 '</Relationships>')

def slide_rels(i):
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
     '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
     '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
     '</Relationships>')

ct = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
 '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
 '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
 '<Default Extension="xml" ContentType="application/xml"/>'
 '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
 '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>'
 '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
 '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>']
for i in range(n):
    ct.append(f'<Override PartName="/ppt/slides/slide{i+1}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>')
ct.append('</Types>')
ct = "".join(ct)

root_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
 '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
 '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
 '</Relationships>')

out = pathlib.Path("progress-20261210.pptx")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", ct)
    z.writestr("_rels/.rels", root_rels)
    z.writestr("ppt/presentation.xml", pres)
    z.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
    z.writestr("ppt/slideMasters/slideMaster1.xml", MASTER)
    z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", master_rels)
    z.writestr("ppt/slideLayouts/slideLayout1.xml", BLANK_LAYOUT)
    z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", layout_rels)
    z.writestr("ppt/theme/theme1.xml", THEME)
    for i, sh in enumerate(slides):
        z.writestr(f"ppt/slides/slide{i+1}.xml", slide_xml(sh))
        z.writestr(f"ppt/slides/_rels/slide{i+1}.xml.rels", slide_rels(i))
print(f"写出 {out}：{n} 页、{out.stat().st_size//1024} KB")
