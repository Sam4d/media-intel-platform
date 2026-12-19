.PHONY: up down logs ps stats health test lint migrate replay

up:
	UID=$$(id -u) GID=$$(id -g) docker compose up -d --build

down:
	docker compose down

ps:
	docker compose ps

logs:
	docker compose logs -f --tail=50 collector worker api

health:
	curl -sS http://127.0.0.1:8000/health && echo

stats:
	curl -sS http://127.0.0.1:8000/stats && echo

migrate:
	uv run alembic upgrade head

replay:
	uv run python scripts/replay_vault.py

lint:
	uv run ruff check src tests scripts

test:
	uv run pytest -v
