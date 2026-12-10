#!/usr/bin/env python3
"""把 deck/content.py 渲染成单文件 HTML 幻灯片。

用法：python3 build.py          生成 ../PROGRESS-20261210.html
      python3 build.py --out x   指定输出
"""
from __future__ import annotations

import argparse
import html
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from content import SLIDES  # noqa: E402

TITLE = "进度汇报 · 2026-12-10"
FOOT = "Innov26.WebAR · 进度汇报 · 2026-12-10"

# ---------------------------------------------------------------- 文本处理

def esc(text: str) -> str:
    return html.escape(text, quote=True)


def rich(text: str) -> str:
    """**加粗** → <b>；反引号在幻灯片里去掉了，代码标记不该出现在版面上。"""
    text = text.replace("`", "")
    out = []
    for i, chunk in enumerate(text.split("**")):
        if chunk:
            out.append(f"<b>{esc(chunk)}</b>" if i % 2 else esc(chunk))
    return "".join(out)


# ---------------------------------------------------------------- 片段

def head(num: str, title: str) -> str:
    return (f'<header class="s-head"><span class="s-idx">{esc(num)}</span>'
            f'<h2 class="s-title">{esc(title)}</h2></header>')


def foot(pos: int, total: int) -> str:
    return (f'<footer class="s-foot"><span>{esc(FOOT)}</span>'
            f'<span class="s-pos">{pos} / {total}</span></footer>')


def points(items) -> str:
    lis = []
    for level, text in items:
        cls = "p-sub" if level else "p-main"
        lis.append(f'<li class="{cls}">{rich(text)}</li>')
    return '<ul class="points">' + "".join(lis) + "</ul>"


def aside(note) -> str:
    return f'<p class="aside">{rich(note)}</p>' if note else ""


# ---------------------------------------------------------------- 页面

def render_cover(kicker, title, sub, meta, pos, total) -> str:
    return f'''<section class="slide s-cover" data-kind="cover" aria-roledescription="幻灯片" aria-label="{pos} / {total}：{esc(title)}">
  <div class="cover-block">
    <p class="cover-kick">{esc(kicker)}</p>
    <h1 class="cover-title">{esc(title)}</h1>
    <p class="cover-sub">{esc(sub)}</p>
  </div>
  <p class="cover-meta">{esc(meta)}</p>
</section>'''


def render_kpi(num, title, cards, closing, pos, total) -> str:
    cells = "".join(
        f'<li class="kpi"><p class="kpi-big">{esc(big)}</p>'
        f'<p class="kpi-lab">{esc(lab)}</p>'
        f'<p class="kpi-det">{esc(det).replace(chr(10), "<br>")}</p></li>'
        for big, lab, det in cards)
    closing_html = ""
    if closing:
        closing_html = '<ul class="points closing">' + "".join(
            f'<li class="p-main">{rich(t)}</li>' for t in closing) + "</ul>"
    return f'''<section class="slide" data-kind="kpi" aria-roledescription="幻灯片" aria-label="{pos} / {total}：{esc(title)}">
  {head(num, title)}
  <div class="s-body">
    <ul class="kpis c{len(cards)}">{cells}</ul>
    {closing_html}
  </div>
  {foot(pos, total)}
</section>'''


def render_bullets(num, title, items, note, pos, total) -> str:
    return f'''<section class="slide" data-kind="bullets" aria-roledescription="幻灯片" aria-label="{pos} / {total}：{esc(title)}">
  {head(num, title)}
  <div class="s-body">
    {points(items)}
    {aside(note)}
  </div>
  {foot(pos, total)}
</section>'''


def render_slide(spec, pos, total) -> str:
    kind = spec[0]
    if kind == "cover":
        return render_cover(*spec[1:], pos, total)
    if kind == "kpi":
        return render_kpi(*spec[1:], pos, total)
    if kind == "bullets":
        return render_bullets(*spec[1:], pos, total)
    raise ValueError(f"未知页型：{kind}")


# ---------------------------------------------------------------- 样式

CSS = """
/* 设计令牌：版面按 16:9 舞台的容器单位缩放，字号随舞台等比变化 */
:root {
  --band: #12141a;
  --ink: #1b1f27;
  --dim: #5c6470;
  --faint: #8a93a0;
  --line: #dfe3e8;
  --accent: #2f6fd0;
  --gold: #f0b429;
  --note-ink: #8a4b00;
  --note-bg: #fff4e5;
  --card: #f2f4f7;
  --desk: #e9ebef;

  --gap-page: 4.4cqw;
  --gap-block: 1.2cqw;
  --band-h: 2.1cqw;

  --fs-title: 2.3cqw;
  --fs-body: 1.55cqw;
  --fs-sub: 1.34cqw;
  --fs-aside: 1.25cqw;
  --fs-foot: 1cqw;
}

* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body {
  background: var(--desk);
  color: var(--ink);
  font: 400 16px/1.5 system-ui, -apple-system, "Noto Sans CJK SC", "PingFang SC", sans-serif;
  display: grid;
  place-items: center;
  padding: 18px;
}

/* ---------------- 舞台 ---------------- */
.stage {
  width: min(100%, calc((100dvh - 96px) * 16 / 9));
  aspect-ratio: 16 / 9;
  container-type: size;
  position: relative;
  overflow: hidden;
  border-radius: 10px;
  background: #fff;
  box-shadow: 0 10px 40px rgb(12 16 24 / 18%);
}

.slide {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  padding: 4cqw var(--gap-page) 3.4cqw;
  background: #fff;
}
.slide[hidden] { display: none; }

/* ---------------- 页头 ---------------- */
.s-head {
  flex: none;
  display: flex;
  align-items: center;
  gap: 1.6cqw;
  margin: -4cqw calc(var(--gap-page) * -1) 0;
  padding: var(--band-h) var(--gap-page);
  background: var(--band);
}
.s-idx {
  color: var(--gold);
  font-size: 2.1cqw;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}
.s-title {
  margin: 0;
  color: #fff;
  font-size: var(--fs-title);
  font-weight: 700;
  letter-spacing: -0.005em;
}

/* ---------------- 正文 ---------------- */
.s-body {
  flex: 1;
  min-height: 0;
  display: flex;
  flex-direction: column;
  justify-content: center;
  margin-top: var(--gap-block);
}

.points { margin: 0; padding: 0; list-style: none; }
.points li {
  position: relative;
  margin-bottom: 1.05cqw;
  padding-left: 1.5cqw;
  font-size: var(--fs-body);
  line-height: 1.66;
}
.points li::before {
  content: "▪";
  position: absolute;
  left: 0;
  color: var(--accent);
}
.points .p-sub {
  margin-left: 1.5cqw;
  color: var(--dim);
  font-size: var(--fs-sub);
}
.points .p-sub::before { content: "–"; color: #9aa3b0; }
.points b { color: var(--accent); font-weight: 700; }

.aside {
  margin: 1.8cqw 0 0;
  padding: 1.15cqw 1.4cqw;
  border-radius: 0.6cqw;
  background: var(--note-bg);
  color: var(--note-ink);
  font-size: var(--fs-aside);
  line-height: 1.6;
}
.aside b { color: var(--note-ink); }

/* ---------------- KPI 卡片 ---------------- */
.kpis {
  display: grid;
  gap: 1.3cqw;
  margin: 0;
  padding: 0;
  list-style: none;
}
.kpis.c4 { grid-template-columns: repeat(4, 1fr); }
.kpis.c3 { grid-template-columns: repeat(3, 1fr); }
.kpi {
  padding: 1.5cqw 1.4cqw;
  border-radius: 0.7cqw;
  background: var(--card);
}
.kpi-big {
  margin: 0 0 1.5cqw;
  color: var(--accent);
  font-size: 3.2cqw;
  font-weight: 800;
  line-height: 1.1;
  font-variant-numeric: tabular-nums;
}
.kpi-lab { margin: 0 0 0.7cqw; font-size: 1.42cqw; font-weight: 700; }
.kpi-det { margin: 0; color: var(--dim); font-size: 1.15cqw; line-height: 1.55; }
.closing { margin-top: 2.1cqw; }
.closing li { font-size: 1.52cqw; }

/* ---------------- 页脚 ---------------- */
.s-foot {
  position: absolute;
  inset: auto var(--gap-page) 2.1cqw;
  display: flex;
  justify-content: space-between;
  padding-top: 0.8cqw;
  border-top: 1px solid var(--line);
  color: var(--faint);
  font-size: var(--fs-foot);
}

/* ---------------- 封面 ---------------- */
.s-cover { background: var(--band); justify-content: center; }
.cover-kick {
  margin: 0 0 1.2cqw;
  color: var(--gold);
  font-size: 1.35cqw;
  letter-spacing: 0.06em;
}
.cover-title {
  margin: 0 0 2.4cqw;
  color: #fff;
  font-size: 4.6cqw;
  font-weight: 800;
  line-height: 1.15;
  letter-spacing: -0.01em;
}
.cover-sub { margin: 0; color: #b9c0cc; font-size: 1.75cqw; }
.cover-meta {
  position: absolute;
  inset: auto var(--gap-page) 3.4cqw;
  margin: 0;
  color: #7c8798;
  font-size: 1.15cqw;
}

/* ---------------- 控制条 ---------------- */
.hud {
  position: fixed;
  right: 20px;
  bottom: 16px;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 10px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: rgb(255 255 255 / 94%);
  box-shadow: 0 6px 20px rgb(12 16 24 / 12%);
}
.hud button {
  width: 34px;
  height: 34px;
  border: 1px solid var(--line);
  border-radius: 50%;
  background: #fff;
  color: var(--ink);
  font: inherit;
  font-size: 14px;
  cursor: pointer;
}
.hud button:hover { border-color: var(--accent); color: var(--accent); }
.hud button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.hud .pos { padding: 0 4px; color: var(--dim); font-size: 13px; font-variant-numeric: tabular-nums; }
.hud .hint { color: var(--faint); font-size: 12px; padding-left: 4px; }

.progress { position: fixed; inset: auto 0 0; height: 3px; background: #d8dce3; }
.progress > i { display: block; height: 100%; width: 0; background: var(--accent); transition: width .18s ease; }

@media (prefers-reduced-motion: reduce) {
  .progress > i { transition: none; }
}

/* ---------------- 打印：一页一张 ---------------- */
@media print {
  @page { size: 33.87cm 19.05cm; margin: 0; }
  body { display: block; padding: 0; background: #fff; }
  .stage { width: 100%; aspect-ratio: auto; border-radius: 0; box-shadow: none;
           overflow: visible; height: auto; }
  .slide { position: relative; inset: auto; height: 19.05cm; break-after: page; }
  .slide[hidden] { display: flex; }
  .hud, .progress { display: none; }
  * { print-color-adjust: exact; -webkit-print-color-adjust: exact; }
}
"""

JS = """
(() => {
  const stage = document.getElementById('stage');
  const slides = [...stage.querySelectorAll('.slide')];
  const posEl = document.getElementById('pos');
  const bar = document.getElementById('bar');
  let at = 0;

  function go(n) {
    at = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach((s, k) => { s.hidden = k !== at; });
    posEl.textContent = `${at + 1} / ${slides.length}`;
    bar.style.width = `${((at + 1) / slides.length) * 100}%`;
    history.replaceState(null, '', `#${at + 1}`);
  }

  document.getElementById('prev').addEventListener('click', () => go(at - 1));
  document.getElementById('next').addEventListener('click', () => go(at + 1));
  document.getElementById('full').addEventListener('click', () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen?.();
  });

  addEventListener('keydown', (e) => {
    const k = e.key;
    if (k === 'ArrowRight' || k === 'PageDown' || k === ' ') { e.preventDefault(); go(at + 1); }
    else if (k === 'ArrowLeft' || k === 'PageUp') { e.preventDefault(); go(at - 1); }
    else if (k === 'Home') { e.preventDefault(); go(0); }
    else if (k === 'End') { e.preventDefault(); go(slides.length - 1); }
    else if (k === 'f' || k === 'F') { document.getElementById('full').click(); }
  });

  // 点击舞台空白处前进；点在按钮或链接上不触发
  stage.addEventListener('click', (e) => {
    if (e.target.closest('button, a')) return;
    const r = stage.getBoundingClientRect();
    go(e.clientX - r.left < r.width * 0.25 ? at - 1 : at + 1);
  });

  const fromHash = parseInt(location.hash.slice(1), 10);
  go(Number.isFinite(fromHash) && fromHash > 0 ? fromHash - 1 : 0);
})();
"""


def build(out: pathlib.Path) -> None:
    total = len(SLIDES)
    rendered = [render_slide(spec, i + 1, total) for i, spec in enumerate(SLIDES)]
    # 非首页在标记里就 hidden，避免 JS 执行前全部叠在一起闪一下
    rendered = [r if i == 0 else r.replace('<section class="slide', '<section hidden class="slide', 1)
                for i, r in enumerate(rendered)]
    slides = "\n".join(rendered)
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>{esc(TITLE)}</title>
<style>{CSS}</style>
</head>
<body>
<main class="stage" id="stage">
{slides}
</main>

<nav class="hud" aria-label="幻灯片控制">
  <button type="button" id="prev" aria-label="上一页">‹</button>
  <span class="pos" id="pos" aria-live="polite">1 / {total}</span>
  <button type="button" id="next" aria-label="下一页">›</button>
  <button type="button" id="full" aria-label="全屏">⛶</button>
  <span class="hint">← → 空格翻页 · F 全屏</span>
</nav>
<div class="progress" aria-hidden="true"><i id="bar"></i></div>

<script>{JS}</script>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    print(f"{out.name}：{total} 页、{len(doc.encode()) // 1024} KB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[1] / "PROGRESS-20261210.html"))
    build(pathlib.Path(ap.parse_args().out))
