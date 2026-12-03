WebAR advisor review draft v8, 30 November 2026.

From the extracted archive, build main_revised.tex before the supplement.
Springer Nature class and bibliography outputs are included. Use a TeX
installation with the package dependencies of the Springer Nature template.

  for file in main_revised.tex supplement_revised.tex; do
    for pass in 1 2 3; do
      pdflatex -interaction=nonstopmode -halt-on-error "$file" || exit 1
    done
  done

After editing references, run BibTeX for the relevant document and repeat two
pdfLaTeX passes. Place both compiled PDFs together. For the companion links in
the supplement, use the release filename webar_bbo_v8_advisor_review.pdf for
main_revised.pdf.

The separate webar_bbo_v8_reviewer_evidence.zip archive contains the fixed
recovery ledgers, independently runnable audits, calibration records and study
implementation. The main paper and supplement use the same source runs.

To regenerate the physical-mechanism figure, run python3 analysis/plot_mechanism.py
with NumPy and Matplotlib installed. It reads analysis/mechanism_figure.csv.
The bundled state-gate ledgers record the matched seed-363 replay and the
seed-380--387 comparison. Earlier section files in the source archive preserve
provenance. The v8 main file is self-contained.
