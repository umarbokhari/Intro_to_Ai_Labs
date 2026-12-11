# Lab 10 — Agentic AI Crew Studio Frontend

Zero-dependency web frontend and Python standard-library API server for **Lab 10 (Agentic AI Multi-Agent Pipeline)**. Works immediately with Python 3.11+ without `pip install`, `.venv`, or `node_modules`.

## Features

- **Live Crew Runner:** Executes the sequential Lab 10 pipeline (`Senior Researcher` with optional Serper web search → `Senior Writer` → optional `Fact-Check Editor`), plus a **Compare Temp 0.0 vs 1.0** mode (Exercise 2) and no-search hallucination toggle (Exercise 3).
- **Saved Lab 10 Runs:** Browse all executed CrewAI outputs from `lab10/metrics_summary.json` (Step 8 + Exercises 1–4) offline.
- **Lab 10 Report:** Styled viewer for `lab10/report.md`.
- **Automatic Key Resolution:** Reads keys from `lab10/frontend/.env`, `10/filess/.env`, or directly in-memory from `10.zip` (`10/filess/.env`) without extracting secrets to disk.

## Run Locally

```powershell
python lab10/frontend/server.py
```

Then open **http://localhost:3000** in your browser. Set `PORT` in the environment to use a different port (e.g. `$env:PORT=3099; python lab10/frontend/server.py`).
