# Building the draft

The editable entry points are [paper.tex](paper.tex), [supplement.tex](supplement.tex) and [checklist.tex](checklist.tex). The reference PDFs are in [pdf/](pdf/). The manuscript uses the AAAI 2027 style with the anonymous submission flag. This is a working manuscript.

Run these commands from this directory in a TeX installation with pdfLaTeX, BibTeX and the packages requested by the three documents, including newtxtext.

```sh
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
bibtex paper
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error checklist.tex
pdflatex -interaction=nonstopmode -halt-on-error checklist.tex
```

The generated files are `paper.pdf`, `supplement.pdf` and `checklist.pdf`. The reference PDFs stay unchanged.

## Editing

- [body.tex](body.tex) contains the abstract, introduction and terminal-storage results.
- [second.tex](second.tex) treats reads during a stream. [game.tex](game.tex) contains the game results and discussion.
- [supplement.tex](supplement.tex) includes proofs, algorithms, controls and diagnostic experiments.
- [figures.py](figures.py) regenerates the three vector figures with Matplotlib and ReportLab. The PDFs are included, so this step is optional. Use a clean environment and run `python -B figures.py` here.
- The plotting inputs [delays.json](delays.json) and [curves.json](curves.json) are copies of [the two schedules](../lab/phase21/delays.json) and [the six-read enumeration](../lab/phase22/sweep/curves.json). Update both copies deliberately when changing a figure.

The original notices are retained in the AAAI style and bibliography files. Keep the template files unchanged.
