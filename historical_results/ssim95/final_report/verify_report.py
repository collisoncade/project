"""Check that the assembled draft matches the frozen experiment and its assets."""
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
md = (HERE / "report.md").read_text(encoding="utf-8")
tex = (HERE / "report.tex").read_text(encoding="utf-8")
bib = (HERE / "references.bib").read_text(encoding="utf-8")
metrics = json.loads((PROJECT / "random_forest_results/final_metrics.json").read_text(encoding="utf-8"))

assert metrics["feature_groups"] == ["lbp"]
assert metrics["hyperparameters"]["n_estimators"] == 50
assert "threshold 0.5" in md
for split, name in (("validation", "validation"), ("test", "test")):
    assert f"{name} F1 {metrics[split]['f1']:.3f}" in md or f"F1 **{metrics[split]['f1']:.3f}**" in md
assert f"specificity **{metrics['test']['specificity']:.3f}**" in md
assert f"ROC-AUC **{metrics['test']['roc_auc']:.3f}**" in md
assert "TN=7, FP=8, FN=3, and TP=24" in md
assert md.count("0.857") == 1 and "must not be treated as a current finding" in md

keys = set(re.findall(r"@\w+\{(\w+),", bib))
citations = set(re.findall(r"\[@(\w+)\]", md))
assert citations and citations <= keys, sorted(citations - keys)
assert {r"\citep{" + key + "}" for key in citations} <= set(re.findall(r"\\citep\{[^}]+\}", tex))
assert tex.count(r"\begin{document}") == tex.count(r"\end{document}") == 1
assert tex.count(r"\begin{abstract}") == tex.count(r"\end{abstract}") == 1
assert r"\textbackslash{}" not in tex
for section in ("Abstract", "1. Introduction", "2. Related Work", "3. Methodology",
                "4. Experimental Results", "5. Conclusion", "References"):
    assert f"## {section}" in md

figures = re.findall(r"!\[[^\]]+\]\((figures/[^)]+)\)", md)
tex_figures = re.findall(r"\\includegraphics\[[^\]]+\]\{(figures/[^}]+)\}", tex)
assert figures == tex_figures and len(figures) == 6
for rel in figures:
    copied = HERE / rel
    original = PROJECT / "random_forest_results" / rel
    assert copied.exists() and original.exists()
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(copied) == digest(original), rel

with (PROJECT / "random_forest_results/baseline_comparison.csv").open(newline="", encoding="utf-8") as stream:
    baselines = {r["name"]: r for r in csv.DictReader(stream)}
for name in ("majority", "corrected_perceptron", "boosted_perceptron_corrected",
             "svm_rbf", "boosted_svm_corrected", "random_forest_original",
             "random_forest_selected"):
    row = baselines[name]
    f1 = f"{float(row['validation_f1']):.3f}"
    assert f1 in md, (name, f1)

assert "[CNN ABSTRACT PLACEHOLDER" in md
assert "[CNN METHODOLOGY PLACEHOLDER" in md
assert "[CNN RESULTS PLACEHOLDER" in md
assert "[CNN CONCLUSION PLACEHOLDER" in md
assert "[PENDING]" in md
print(f"Verified frozen results, {len(citations)} references, {len(figures)} copied figures, "
      f"report sections, baselines, and CNN placeholders.")
