# Overleaf & Springer Nature *Virtual Reality* Submission Guide (v2)

Target journal: ***Virtual Reality*** (Springer Nature) — Special Issue: *AI Agents and Multi-Agent Systems in VR/AR/MR* (`sn-jnl`, `sn-mathphys-num`).

## Quick Overleaf Packaging

Run from the repository root to generate a source bundle containing the manuscript, bibliography, TikZ figures, and RoboCOIN illustration:

```bash
python3 scripts/pack_overleaf.py --output dist/webar_bbo_revised_overleaf.zip
```

Output archive: `dist/webar_bbo_revised_overleaf.zip`.

## Uploading to Overleaf

1. In Overleaf, create a new project from the official **Springer Nature Journal Article Template** (`sn-jnl`, providing `sn-jnl.cls` and `sn-mathphys-num.bst`).
2. Upload the contents of `dist/webar_bbo_revised_overleaf.zip` (`main.tex`, `references.bib`, and `figures/`).
3. Set Compiler to **pdfLaTeX** and Main document to `main.tex`, then click **Recompile**.

The draft also builds locally with the Springer Nature December 2024 template and TeX Live 2026. Place `sn-jnl.cls` and `sn-mathphys-num.bst` beside the extracted sources. Run `pdflatex main.tex`, `bibtex main`, and `pdflatex main.tex` twice. [Springer Nature template instructions](https://www.springernature.com/gp/authors/campaigns/latex-author-support)
