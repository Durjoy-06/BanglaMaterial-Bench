# BanglaMaterial-Bench LaTeX Project

## Overleaf instructions

Upload this folder as an Overleaf project or upload a ZIP containing:

```text
main.tex
references.bib
figures/correctness_distribution.png
figures/error_category_distribution.png
figures/model_wise_demonstration.png
```

In Overleaf:

1. Set the compiler to **pdfLaTeX**.
2. Set the main document to **main.tex**.
3. Recompile.

The bibliography must be compiled with BibTeX. Overleaf runs it automatically. Do not remove `references.bib`.

## Local compilation

Compile the paper with pdfLaTeX and BibTeX:

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The project can also be compiled in Overleaf by uploading this folder. The main source is `main.tex`, the bibliography is `references.bib`, and all included charts are in `figures/`.
