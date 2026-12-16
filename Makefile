# Shortcuts (Windows users without make: run the commands on the right directly).
.PHONY: install pipeline dashboard test lint notebooks

install:          ## install exact dependencies + the project package
	pip install -r requirements.txt
	pip install -e .

pipeline:         ## rebuild the database, models, scores, metrics and dashboard
	python -m retail_analytics.pipeline

dashboard:        ## rebuild only the dashboard from saved outputs
	python -m retail_analytics.dashboard

test:
	pytest -q

lint:
	ruff check src tests

notebooks:        ## re-run every notebook top to bottom, saving outputs
	jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/0*.ipynb
