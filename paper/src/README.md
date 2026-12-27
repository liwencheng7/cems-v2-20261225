# CEMS manuscript

Open main.tex and select XeLaTeX. The figures and BibTeX output are included.
The project uses the local ACL style supplied with the manuscript. In this reading copy, authors are anonymous, page numbers are visible, and margin line numbers are disabled. Check the target venue's official template and line-number settings when preparing a submission.

## Build

Run the following commands in the directory containing main.tex.

~~~sh
xelatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
~~~

The checked PDF uses Times New Roman and Microsoft YaHei. The source falls back to TeX Gyre Termes and Noto Sans CJK SC. Font substitutions may change page breaks.

## Figures

The three figure PDFs are ready to use. The optional plotting scripts in figures/ require Python 3, NumPy and Matplotlib. The framework script uses Microsoft YaHei. The other plots use the included main.csv and traits.csv.

The manuscript package contains the paper, bibliography, figures and plot data. Model weights, training code and per-item predictions remain in the separate experiment archive.
