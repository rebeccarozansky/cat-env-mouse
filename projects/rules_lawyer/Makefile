.PHONY: setup doctor test lint baseline data train eval demo submit

setup:
	uv run rl setup

doctor:
	uv run rl doctor

test:
	uv run pytest -q

lint:
	uv run ruff check rules_lawyer infra tests

baseline:
	uv run rl baseline --matches 60 --yes

data:
	uv run rl data gen && uv run rl data push

train:
	uv run rl train loop --rounds 4 --yes

eval:
	uv run rl eval quick --all-checkpoints

demo:
	uv run rl demo promote --round latest && uv run rl demo deploy --yes

submit:
	uv run rl submit prepare && uv run rl submit check
