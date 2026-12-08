"""Check assembled report against the frozen repaired-v2 experiment."""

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
results = PROJECT / "random_forest_results"
metadata = json.loads((results / "manifest_metadata_v2.json").read_text(encoding="utf-8"))
metrics = json.loads((results / "v2/final_metrics.json").read_text(encoding="utf-8"))

assert hashlib.sha256((results / "dataset_splits_v2.csv").read_bytes()).hexdigest() == metadata["manifest_sha256"]
assert metrics["manifest_sha256"] == metadata["manifest_sha256"]
assert metrics["feature_groups"] == ["original", "lbp"]
assert metrics["hyperparameters"]["n_estimators"] == 50
assert metrics["hyperparameters"]["max_depth"] == 10
assert metrics["hyperparameters"]["min_samples_leaf"] == 2
assert "rf_cnn_v2_2026-12-08" in md
assert "exploratory" in md.lower() and "threshold 0.5" in md
for split in ("validation", "test"):
    assert f"F1 **{metrics[split]['f1']:.3f}**" in md
assert f"specificity **{metrics['test']['specificity']:.3f}**" in md
assert f"ROC-AUC **{metrics['test']['roc_auc']:.3f}**" in md
assert "TN=10, FP=5, FN=2, TP=22" in md
assert "0.814" in md and "superseded" in md.lower()
assert "tree_count_comparison.png" not in md

keys = set(re.findall(r"@\w+\{(\w+),", bib))
citations = set(re.findall(r"\[@(\w+)\]", md))
assert citations and citations <= keys, sorted(citations - keys)
assert {r"\citep{" + key + "}" for key in citations} <= set(re.findall(r"\\citep\{[^}]+\}", tex))
assert tex.count(r"\begin{document}") == tex.count(r"\end{document}") == 1
assert tex.count(r"\begin{abstract}") == tex.count(r"\end{abstract}") == 1
for section in ("Abstract", "1. Introduction", "2. Related Work", "3. Methodology",
                "4. Experimental Results", "5. Conclusion", "References"):
    assert f"## {section}" in md

figures = re.findall(r"!\[[^\]]+\]\((figures/[^)]+)\)", md)
tex_figures = re.findall(r"\\includegraphics\[[^\]]+\]\{(figures/[^}]+)\}", tex)
assert figures == tex_figures and len(figures) == 6
for rel in figures:
    copied = HERE / rel
    original = results / "v2" / rel
    assert copied.exists() and original.exists()
    assert hashlib.sha256(copied.read_bytes()).hexdigest() == hashlib.sha256(original.read_bytes()).hexdigest(), rel

with (results / "v2/baseline_comparison.csv").open(newline="", encoding="utf-8") as stream:
    baselines = {row["name"]: row for row in csv.DictReader(stream)}
for name in ("majority", "perceptron", "svm_rbf", "boosted_perceptron",
             "boosted_svm", "random_forest_original", "random_forest_selected"):
    assert f"{float(baselines[name]['test_f1']):.3f}" in md

for marker in ("[CNN ABSTRACT PLACEHOLDER", "[CNN METHODOLOGY PLACEHOLDER",
               "[CNN RESULTS PLACEHOLDER", "[CNN CONCLUSION PLACEHOLDER", "[PENDING]"):
    assert marker in md
print(f"Verified repaired-v2 manifest, metrics, {len(citations)} references, "
      f"{len(figures)} copied figures, report sections, baseline rows, and CNN placeholders.")
