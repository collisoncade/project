"""Convert the restricted Markdown report syntax to a self-contained LaTeX source."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "report.md"
DEST = ROOT / "report.tex"


def plain_escape(value):
    value = value.replace("–", "--").replace("—", "---").replace("’", "'")
    return re.sub(r"[\\&%$#_{}~^]", lambda m: {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }[m.group()], value)


def inline(value):
    protected = []

    def hold(rendered):
        token = f"@@PROTECTED{len(protected)}@@"
        protected.append(rendered)
        return token

    value = re.sub(r"\\\((.+?)\\\)", lambda m: hold(r"\(" + m.group(1) + r"\)"), value)
    value = re.sub(r"\[@([a-zA-Z0-9]+)\]", lambda m: hold(r"\citep{" + m.group(1) + "}"), value)
    value = re.sub(r"`([^`]+)`", lambda m: hold(r"\texttt{" + plain_escape(m.group(1)) + "}"), value)
    value = re.sub(r"\*\*(.+?)\*\*", lambda m: hold(r"\textbf{" + plain_escape(m.group(1)) + "}"), value)
    value = plain_escape(value)
    for i, rendered in enumerate(protected):
        value = value.replace(f"@@PROTECTED{i}@@", rendered)
    return value


def convert():
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    out = [r"\documentclass[11pt,letterpaper]{article}",
           r"\usepackage[T1]{fontenc}", r"\usepackage[utf8]{inputenc}",
           r"\usepackage{geometry,graphicx,amsmath,booktabs,caption,float,natbib,hyperref,setspace}",
           r"\geometry{margin=0.9in}", r"\setstretch{1.16}",
           r"\captionsetup{font=small,labelfont=bf}",
           r"\hypersetup{colorlinks=true,linkcolor=black,citecolor=black,urlcolor=blue}",
           r"\title{Brain Tumor Classification from MRI:\\ Handcrafted Features, Random Forests, and a Pending CNN Comparison}",
           r"\author{[TEAM NAMES AND AFFILIATIONS TO ADD]}",
           r"\date{[COURSE, INSTRUCTOR, AND DATE TO ADD]}",
           r"\begin{document}", r"\maketitle", r"\vspace{-1.4em}"]
    begun = False
    in_abstract = False
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line == "## Abstract":
            begun = True
            in_abstract = True
            out.append(r"\begin{abstract}")
            i += 1
            continue
        if not begun:
            i += 1
            continue
        if line == "## References":
            if in_abstract:
                out.append(r"\end{abstract}")
            out.extend([r"\clearpage", r"\bibliographystyle{plainnat}", r"\bibliography{references}", r"\end{document}"])
            break
        if line.startswith("## "):
            if in_abstract:
                out.append(r"\end{abstract}")
                in_abstract = False
            title = re.sub(r"^\d+\.\s+", "", line[3:])
            out.append(r"\section{" + inline(title) + "}")
            i += 1
            continue
        if line.startswith("### "):
            title = re.sub(r"^\d+\.\d+\s+", "", line[4:])
            out.append(r"\subsection{" + inline(title) + "}")
            i += 1
            continue
        figure = re.match(r"^!\[(.+)\]\(([^)]+)\)$", line)
        if figure:
            caption = re.sub(r"^Figure\s+\d+\.\s*", "", figure.group(1))
            path = figure.group(2)
            width = "0.67" if "confusion" in path or "roc_curve" in path else "0.82"
            out.extend([r"\begin{figure}[!htbp]", r"\centering",
                        rf"\includegraphics[width={width}\linewidth]{{{path}}}",
                        r"\caption{" + inline(caption) + "}", r"\end{figure}"])
            i += 1
            continue
        if line.startswith("**Table ") and line.endswith("**"):
            caption = re.sub(r"^Table\s+\d+\.\s*", "", line[2:-2])
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            rows = []
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                cells = [cell.strip() for cell in lines[j].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                j += 1
            if not rows:
                raise ValueError("Table caption without rows")
            n = len(rows[0])
            if any(len(row) != n for row in rows):
                raise ValueError("Inconsistent table width")
            layout = "l" * min(2, n) + "r" * max(0, n - 2)
            out.extend([r"\begin{table}[!htbp]", r"\centering", r"\caption{" + inline(caption) + "}",
                        r"\scriptsize", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{" + layout + "}", r"\toprule"])
            for index, row in enumerate(rows):
                out.append(" & ".join(inline(c) for c in row) + r" \\")
                if index == 0:
                    out.append(r"\midrule")
            out.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
            i = j
            continue
        if line.startswith("$$") and line.endswith("$$"):
            out.extend([r"\[", line[2:-2], r"\]"])
            i += 1
            continue
        if not line:
            i += 1
            continue
        paragraph = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("## ", "### ", "![", "**Table ", "$$")):
            paragraph.append(lines[i].strip())
            i += 1
        out.append(inline(" ".join(paragraph)) + "\n")
    DEST.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {DEST} ({len(out)} LaTeX blocks)")


if __name__ == "__main__":
    convert()
