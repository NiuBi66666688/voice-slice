.PHONY: install demo test

install:
	pip install -r requirements.txt

demo:
	python -m voiceslice.run --data data/ls-dummy.parquet --limit 20 --out reports/demo

test:
	python -m pytest -q
