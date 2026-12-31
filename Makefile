.PHONY: install lint test data demo eval serve docker-up docker-down

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check src tests scripts

test:
	pytest -q

data:
	$(PYTHON) scripts/generate_data.py

demo:
	$(PYTHON) scripts/demo.py

eval:
	$(PYTHON) scripts/run_eval.py

serve:
	uvicorn petro_alarm_agent.api.app:app --app-dir src --host 127.0.0.1 --port 8080 --reload

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down
