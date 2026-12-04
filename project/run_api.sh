#!/bin/bash
# Starts the classifier UI at http://localhost:8765 (creates .venv on first run)
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }
cd app && ../.venv/bin/python -m uvicorn main:app --port 8765
