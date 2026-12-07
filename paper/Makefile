# Build Makefile for Project Arcuate ICML/NeurIPS LaTeX Paper
PDFLATEX ?= pdflatex
BIBTEX ?= bibtex

.PHONY: all validate clean

all: main.pdf

main.pdf: main.tex references.bib
	$(PDFLATEX) -interaction=nonstopmode main.tex
	$(BIBTEX) main
	$(PDFLATEX) -interaction=nonstopmode main.tex
	$(PDFLATEX) -interaction=nonstopmode main.tex

validate:
	../.venv/bin/python validate_latex.py --tex main.tex --bib references.bib

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot
