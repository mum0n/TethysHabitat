# =============================================================================
# TethysHabitat manuscript build
#
#   make            build TethysHabitat.pdf
#   make pdf        build the PDF
#   make html       build a standalone HTML version
#   make docx       build a Word version
#   make test       run the Julia test suite
#   make figures    render the demonstration figures (media/generate_figures.jl)
#   make view       open the PDF
#   make clean      remove LaTeX and pandoc intermediates
#
# Requirements: Julia (tests and figures), pandoc, and a LaTeX installation
# providing lualatex (for the PDF target).
# =============================================================================

PAPER      = TethysHabitat
MD         = $(PAPER).md
PDF        = $(PAPER).pdf
HTML       = $(PAPER).html
DOCX       = $(PAPER).docx
BIB        = references.bib
PROJECT    = .

PANDOC      ?= pandoc
PDFENGINE   ?= lualatex
JULIA       ?= julia

PANDOC_COMMON = --from=markdown+tex_math_dollars+tex_math_single_backslash --citeproc --bibliography=$(BIB)
PANDOC_PDF    = $(PANDOC_COMMON) --standalone --pdf-engine=$(PDFENGINE)
PANDOC_HTML   = $(PANDOC_COMMON) --standalone --to=html5 --mathjax --embed-resources

.PHONY: all pdf html docx test figures view clean

all: pdf

test:
	$(JULIA) --project=$(PROJECT) -e "using Pkg; Pkg.test()"

figures:
	$(JULIA) --project=$(PROJECT) media/generate_figures.jl

pdf: $(PDF)

$(PDF): $(MD) $(BIB)
	$(PANDOC) $(MD) $(PANDOC_PDF) --output=$(PDF)

$(HTML): $(MD) $(BIB)
	$(PANDOC) $(MD) $(PANDOC_HTML) --output=$(HTML)

$(DOCX): $(MD) $(BIB)
	$(PANDOC) $(MD) $(PANDOC_COMMON) --to=docx --output=$(DOCX)

html: $(HTML)
docx: $(DOCX)

ifeq ($(OS),Windows_NT)
view: $(PDF)
	powershell -NoProfile -Command "Start-Process '$(PDF)'"

clean:
	powershell -NoProfile -Command "Remove-Item -Force -ErrorAction SilentlyContinue *.aux, *.bbl, *.bcf, *.blg, *.log, *.out, *.run.xml, *.spl, *.toc, *.lof, *.lot, *.fls, *.fdb_latexmk"
else
view: $(PDF)
	xdg-open $(PDF)

clean:
	rm -f *.aux *.bbl *.bcf *.blg *.log *.out *.run.xml *.spl *.toc *.lof *.lot *.fls *.fdb_latexmk
endif
