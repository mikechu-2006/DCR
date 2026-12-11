PANDOC ?= pandoc
TEX     = main.tex
SECTIONS = $(sort $(wildcard sections/*.tex))

.PHONY: pdf watch clean

pdf: $(TEX) $(SECTIONS) refs.bib
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(TEX)
	cp main.pdf ../../Report.pdf

# continuous preview: rebuilds on every save
watch:
	latexmk -pdf -pvc -interaction=nonstopmode $(TEX)

clean:
	latexmk -C
	rm -f *.synctex.gz