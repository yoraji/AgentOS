# AgentOS Control Center — Setup, Launch & Development Guide

## 1. Prerequisites
- Python 3.11+ with the existing `.venv` (`pip install -r requirements.txt`).
- FFmpeg is provided automatically by `imageio-ffmpeg` (already in `requirements.txt`).
- Node.js 20+ **only if rebuilding the frontend or running frontend tests**. The compiled SPA is served directly by FastAPI from `frontend/dist/`.
  - In this workspace, a local Linux Node v22 toolchain is available at `.tools/node/bin` (works around WSL/Windows npm path issues).
  - On Windows/PowerShell or standard Linux/macOS with Node installed, `node` and `npm` work directly.

## 2. Single-command launch (backend + frontend + browser)
From the repository root:

```bash
.venv/bin/python -m app.cli --control-center
```

What it does:
1. Initializes `output/control_center.db` (SQLite WAL) and incrementally indexes existing `output/*/` runs and `output/evaluations/**/*.json`.
2. Generates or loads the local bearer token (`output/.control_center_token`, mode `0600`).
3. Starts FastAPI + Uvicorn on `http://127.0.0.1:8000`, serving both the REST/SSE API and the React SPA.
4. Waits for `/health` to return `200 OK`, then opens the default browser at `http://127.0.0.1:8000/#token=<token>` (the SPA moves the token into `sessionStorage` and strips it from the URL).

Useful flags:
- `--no-browser` — start headless without opening a browser (also automatic when `CI` or `AGENTOS_HEADLESS` is set).
- `--host 127.0.0.1 --port 8000` — override bind address/port (non-loopback bind requires an explicit `CONTROL_CENTER_TOKEN`).
- `--no-media` / `--no-illustrations` — CLI pipeline flags (not needed for the Control Center; media options are in the "New Run" dialog).

## 3. Frontend development (hot reload)
Terminal 1 — API server:
```bash
.venv/bin/python -m app.cli --control-center --no-browser
```

Terminal 2 — Vite dev server (proxies `/api` and `/health` to `127.0.0.1:8000`):
```bash
# With the workspace-local Node toolchain:
export PATH="$PWD/.tools/node/bin:$PATH"
cd frontend
npm install        # first time only
npm run dev        # http://127.0.0.1:5173
```

To rebuild the production bundle served by FastAPI:
```bash
export PATH="$PWD/.tools/node/bin:$PATH"   # omit if using system Node
cd frontend
npm run build                              # runs tsc -b && vite build → frontend/dist/
```

## 4. Running tests
Backend (Python stdlib `unittest`, zero extra test dependencies):
```bash
# Control Center tests only (~7s)
.venv/bin/python -m unittest tests.test_control_center -v

# Entire suite (~4 min; runs real FFmpeg/Pillow synthetic media tests)
.venv/bin/python -m unittest discover -s tests -v
```

Frontend (Vitest + React Testing Library + jsdom):
```bash
export PATH="$PWD/.tools/node/bin:$PATH"
cd frontend
npm test
```

## 5. Manual token entry / locking
- Print the current token: `cat output/.control_center_token`
- Override token: set `CONTROL_CENTER_TOKEN` in `.env` or the environment (minimum 16 characters).
- Click **Lock** in the top bar to clear the token from `sessionStorage` and return to the unlock screen.

## 6. Startup troubleshooting
- **Port already in use:** pass `--port 8010` (or stop the process listening on `8000`). The launcher prints a clear error and exits with code `1` on `OSError`.
- **`frontend/dist` missing:** the API and `/docs` still start; build the UI with `cd frontend && npm install && npm run build`.
- **Non-loopback bind refused:** binding to `0.0.0.0` without an explicit `CONTROL_CENTER_TOKEN` exits with code `2` to prevent accidental unauthenticated network exposure.
