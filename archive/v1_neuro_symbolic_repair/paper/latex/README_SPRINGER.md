# Overleaf & Springer Nature *Virtual Reality* Submission Guide

Target journal: ***Virtual Reality*** (Springer Nature) — Special Issue: *AI Agents and Multi-Agent Systems in VR/AR/MR* (`sn-jnl`, `sn-mathphys-num`).

## Quick Overleaf Packaging

Run from the repository root to generate an Overleaf-ready bundle (`main.tex`, `references.bib`, and `figures/*.tex`):

```bash
python3 scripts/pack_overleaf.py
```

Output archive: `dist/webar_ns_overleaf.zip`.

## Uploading to Overleaf (for Sharing Reviewer/Co-Author Links)

1. In Overleaf, create a new project from the official **Springer Nature Journal Article Template** (`sn-jnl`, which already supplies `sn-jnl.cls` and `sn-mathphys-num.bst`).
2. Delete the template's sample `sn-article.tex` / `sn-bibliography.bib` (keep `sn-jnl.cls`, `sn-mathphys-num.bst`, and any `bst/` directory).
3. Upload the contents of `dist/webar_ns_overleaf.zip` (or upload `main.tex`, `references.bib`, and the `figures/` folder containing `fig1_webar_architecture.tex` and `fig2_repair_pipeline.tex`) into the root of that Overleaf project.
4. Ensure Overleaf's compiler is set to **pdfLaTeX** and `Main document` is set to `main.tex`.
5. Click **Recompile** and use Overleaf's **Share** button to generate the read-only/edit link.

## Local Full TeXLive Compilation (Optional)

If compiling offline with full TeXLive (requires `sn-jnl.cls`, `sn-mathphys-num.bst`, `tikz`, `amsmath`, `booktabs`, `algorithmicx`):

```bash
cd paper/latex
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Automated Overleaf Safety Lint (`tests/test_contracts.py`)

`TestSpringerLatexScaffold` verifies:
- All 16 BibTeX entries from the research proposal exist in `references.bib` and match every `\cite{...}` in `main.tex`;
- Zero raw Markdown backticks (`` ` ``) appear in any `.tex` file;
- Every `\input{...}` target resolves under `paper/latex/`;
- All `\begin{...}` / `\end{...}` environments are balanced in `main.tex` and `figures/*.tex`;
- `\keywords{...}` uses comma separation (no `\and`), every `\Return` uses `\State \Return`, and all mandatory Springer `Declarations` are present.
