.PHONY: up lint test test-real pdf ingest eval eval-full golden-check seed-biz mcp eval-agent eval-memory chat api worker

up:
	docker compose up -d --wait postgres redis

lint:
	uv run ruff check src tests evals scripts
	uv run pyright

test:
	uv run pytest -q

test-real:
	uv run pytest -q -m real

pdf:
	uv run python scripts/render_manuals.py
	uv run python evals/golden/rag.py

ingest:
	uv run python -m aftersales.rag.ingest
	uv run python -m aftersales.rag.ingest --raw

eval:
	uv run python evals/run_rag.py

eval-full:
	uv run python evals/run_rag.py --answer

golden-check:
	uv run python evals/check_golden.py

seed-biz:
	uv run python -m aftersales.biz.db
	uv run python -m aftersales.checkpoint

mcp:
	uv run python -m aftersales.mcp_biz.server

eval-agent:
	uv run python evals/run_agent.py

eval-memory:
	uv run python evals/run_memory.py
	uv run python evals/run_summary.py

chat:
	uv run python scripts/chat.py

api:
	uv run python -m aftersales.api

worker:
	uv run python -m aftersales.worker
