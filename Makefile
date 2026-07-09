PYTHON ?= python

.PHONY: setup refresh demo generate-data run-pipeline train decisions summary build-rag eval api app test smoke

setup:
	$(PYTHON) run_finai.py setup

refresh:
	$(PYTHON) run_finai.py refresh

demo:
	$(PYTHON) run_finai.py demo

generate-data:
	$(PYTHON) -m finai_agent.data_generator

run-pipeline:
	$(PYTHON) -m finai_agent.pipeline

train:
	$(PYTHON) -m finai_agent.modeling

decisions:
	$(PYTHON) -m finai_agent.decision_engine

summary:
	$(PYTHON) -m finai_agent.executive_summary

build-rag:
	$(PYTHON) -m finai_agent.rag_ingestion

eval:
	$(PYTHON) -m finai_agent.evaluation

api:
	$(PYTHON) run_finai.py api

app:
	$(PYTHON) run_finai.py app

test:
	$(PYTHON) run_finai.py test

smoke:
	$(PYTHON) run_finai.py demo
