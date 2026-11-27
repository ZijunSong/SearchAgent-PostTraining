# search_agent_latency —— 常用入口（全部转调 sal CLI / scripts）
ROOT := $(shell pwd)
export SAL_ROOT := $(ROOT)
export PYTHONPATH := $(ROOT)/src

.PHONY: bootstrap prepare smoke test unit lint readiness clean-caches

bootstrap:
	bash scripts/bootstrap.sh

prepare:
	bash scripts/prepare_all.sh --through D --cluster configs/cluster/local.yaml

prepare-smoke:
	bash scripts/prepare_all.sh --through D --cluster configs/cluster/local.yaml --profile smoke

unit:
	python3 -m pytest -q tests/unit

test:
	python3 -m pytest -q tests

readiness:
	python3 -m search_agent_latency.cli readiness --all --output reports/readiness.json

audit:
	python3 -m search_agent_latency.cli audit experiment-matrix --experiments A B C D --strict
	python3 -m search_agent_latency.cli audit lineage --experiments A B C D --strict
	python3 -m search_agent_latency.cli audit datasets --experiments A B C D --strict

report:
	python3 -m search_agent_latency.cli report build --out reports
