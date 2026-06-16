PYTHON ?= /opt/anaconda3/bin/python3
MPLCONFIGDIR ?= /private/tmp/mpl
export MPLCONFIGDIR

.PHONY: test audit results tables figures paper verify verify-smoke smoke clean

test:
	$(PYTHON) -m pytest -q

audit:
	$(PYTHON) -m mfbootstrap.audit_data --input extended_data --out build/audit

results:
	$(PYTHON) -m mfbootstrap.run --config configs/baseline.yml --out build/results

smoke:
	$(PYTHON) -m mfbootstrap.audit_data --input extended_data --out build/audit
	$(PYTHON) -m mfbootstrap.run --config configs/smoke.yml --out build/results
	$(PYTHON) -m mfbootstrap.render_tables --results build/results/results.json --out paper/tables
	$(PYTHON) -m mfbootstrap.render_figures --results build/results/results.json --out paper/figures

tables:
	$(PYTHON) -m mfbootstrap.render_tables --results build/results/results.json --out paper/tables

figures:
	$(PYTHON) -m mfbootstrap.render_figures --results build/results/results.json --out paper/figures

paper:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=paper paper/main.tex

verify: test audit results tables figures paper
	$(PYTHON) -m mfbootstrap.verify --results build/results/results.json --paper paper/main.pdf --log paper/main.log

verify-smoke: test smoke paper
	$(PYTHON) -m mfbootstrap.verify --results build/results/results.json --paper paper/main.pdf --log paper/main.log

clean:
	latexmk -C -outdir=paper paper/main.tex
