# Final report package

`report.md` is the complete draft. `report.tex` is its generated LaTeX source, `references.bib` contains the verified academic references, and `figures/` contains six selected images from the SSIM ≥0.95 split. A later audit confirmed that `Y61.jpg` (test) and `Y71.JPG` (train) are duplicate views. The saved Random Forest numbers remain an exploratory audit trail, not a leakage-free final estimate. The split needs repair and both model families need reevaluation before final comparison. `CNN_CHECKLIST.md` identifies the partner inputs needed to finish the report. Do not replace the saved Random Forest numbers with earlier exact-copy-only results.

The supplied user instructions define the report structure used here. No midterm report, official final assignment document, or official template was found in the local project files or tracked repository history. The report reuses only the midterm methods identifiable in `main.py` and the prior project notes; its historical metrics are not mixed with corrected final results. Add team/course details and check the official template and grading rubric when they become available.

## Build

Edit `report.md`, then regenerate `report.tex` from the Markdown source:

```powershell
python build_tex.py
```

From this directory, with a LaTeX distribution containing `pdflatex`, `bibtex`, `natbib`, `graphicx`, `geometry`, `booktabs`, `caption`, `float`, `hyperref`, and `setspace`:

```powershell
pdflatex -interaction=nonstopmode report.tex
bibtex report
pdflatex -interaction=nonstopmode report.tex
pdflatex -interaction=nonstopmode report.tex
```

Alternatively use `latexmk -pdf report.tex`. Review every rendered page, ensure figures and tables do not float away from their discussion, and confirm at least eight body pages excluding references. A compatible LaTeX compiler was **not available** in the current Windows environment, so a compiled PDF and exact page count could not be produced here. Based on approximately 2,900 body words, six figures, and one wide table at 11 pt and 1.16 line spacing, the expected body length is roughly **8–10 pages**; this is an estimate, not a verified count.

## Before submission

1. Obtain the official assignment/template and the prior midterm report. Reconcile title, team, course, citation style, and any mandated section order or formatting.
2. Obtain the CNN information in `CNN_CHECKLIST.md`, run the shared evaluator, and replace all `CNN ... PLACEHOLDER` and `[PENDING]` fields. Preserve the frozen 50-tree LBP forest and its 0.5-threshold test results.
3. Compile and inspect the PDF. Confirm at least eight pages before references and check all captions, citations, equations, and page breaks.
4. Proofread the final joint interpretation, verify every new CNN number against its evaluation files, and submit according to the official instructions.
