.PHONY: install test run clean

install:
	pip install -r requirements.txt
	pip install -e .

test:
	pytest -v

run:
	python3 scripts/run_all.py

clean:
	find . -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache
