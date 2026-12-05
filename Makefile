.PHONY: install ingest up api ui test integration lint format eval

install:
	uv sync
	@test -f .env || (cp .env.example .env && echo "Created .env from .env.example: set OPENAI_API_KEY")

ingest:
	uv run python -m policypilot.ingest

# Runs the API (:8000) and UI (:8501) together; Ctrl-C stops both.
up:
	@trap 'kill 0' INT TERM EXIT; \
	uv run uvicorn policypilot.api.main:app --port 8000 & \
	uv run streamlit run src/policypilot/ui/app.py --server.port 8501 --server.headless true & \
	wait

api:
	uv run uvicorn policypilot.api.main:app --port 8000 --reload

ui:
	uv run streamlit run src/policypilot/ui/app.py --server.port 8501

test:
	uv run pytest

integration:
	uv run pytest -m integration

lint:
	uv run ruff check
	uv run ruff format --check

format:
	uv run ruff check --fix
	uv run ruff format

eval:
	uv run python -m policypilot.eval.run
