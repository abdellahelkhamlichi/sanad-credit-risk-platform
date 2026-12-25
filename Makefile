.PHONY: all test lint api
all:
	sanad run && python experiments/segment_calibration.py && sanad report && sanad site
test:
	pytest -q
lint:
	ruff check .
api:
	sanad serve
