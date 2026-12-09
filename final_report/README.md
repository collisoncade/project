# Final report draft — repaired v2 Random Forest experiment

`report.md` is the report draft. `report.tex` is generated from it by
`build_tex.py`; `references.bib` contains the academic bibliography. The six
figures in `figures/` are copied from `random_forest_results/v2/figures/`.
`verify_report.py` checks the manifest checksum, reported metrics, citations,
figure hashes, and section structure.

The report uses frozen manifest `rf_cnn_v2_2026-12-08` (SHA-256
`855ebee039c7482bee1dd0f0de39776625b02d405797209f7b4b38d5c187772d`).
The previous report and figures, based on a split with confirmed duplicate
leakage, are preserved in `historical_results/ssim95/final_report/` and should
not be mixed with this draft. The repaired test result is exploratory because
earlier test images were inspected before the repair.

From the repository root, regenerate and verify the LaTeX source:

```powershell
python final_report/build_tex.py
python final_report/verify_report.py
```

If `pdflatex` and `bibtex` are available, run these from `final_report/`:

```powershell
pdflatex -interaction=nonstopmode report.tex
bibtex report
pdflatex -interaction=nonstopmode report.tex
pdflatex -interaction=nonstopmode report.tex
```

Inspect every rendered page and confirm the required page count. No compatible
LaTeX compiler was available in this local environment. The prior midterm
report and official assignment template were also not found locally. Add the
course/team details, reconcile the official template, and fill only the clearly
marked CNN placeholders after a fresh run on the v2 manifest.
