import os
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from app.config import Settings
from app.control_center.security import resolve_token

FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"


def _open_browser_when_ready(url: str, health_url: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    else:
        print(f"WARNING: Server did not become healthy within {timeout:.0f}s. Open {url} manually once ready.", file=sys.stderr)
        return

    opened = _open_on_wsl(url) if _is_wsl() else False
    if not opened:
        try:
            opened = webbrowser.open(url, new=1, autoraise=True)
        except Exception:
            opened = False
    if not opened:
        print(f"Open the Control Center manually: {url}")


def _is_wsl() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        version_text = Path("/proc/version").read_text(encoding="utf-8").lower()
        return "microsoft" in version_text or "wsl" in version_text
    except OSError:
        return False


def _open_on_wsl(url: str) -> bool:
    import subprocess

    for cmd in (["cmd.exe", "/c", "start", "", url], ["wslview", url], ["explorer.exe", url]):
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if proc.wait(timeout=4) == 0:
                return True
        except Exception:
            continue
    return False


async def run_control_center(
    settings: Settings,
    *,
    host: str | None = None,
    port: int | None = None,
    open_browser: bool = True,
    log_level: str = "info",
) -> int:
    import uvicorn

    from app.main import create_app

    bind_host = host or settings.control_center_host
    bind_port = port or settings.control_center_port
    if bind_host not in ("127.0.0.1", "localhost", "::1") and not settings.control_center_token:
        print(
            "ERROR: Refusing to bind Control Center to a non-loopback address without an explicit CONTROL_CENTER_TOKEN.",
            file=sys.stderr,
        )
        return 2

    token = resolve_token(settings)
    if not FRONTEND_DIST.exists() or not (FRONTEND_DIST / "index.html").exists():
        print(
            "NOTE: frontend/dist is not built yet. The API and /docs will start; "
            "build the UI with `cd frontend && npm install && npm run build` for the full browser interface.",
            file=sys.stderr,
        )

    browser_host = "127.0.0.1" if bind_host in ("0.0.0.0", "::") else bind_host
    base_url = f"http://{browser_host}:{bind_port}"
    launch_url = f"{base_url}/#token={token}"
    health_url = f"{base_url}/health"

    print("AgentOS Control Center")
    print(f"  API docs:  {base_url}/docs")
    print(f"  URL:       {base_url}")
    print(f"  Token:     {token}")
    print("  (Token is stored in output/.control_center_token with 0600 permissions.)")

    should_open = open_browser and not os.environ.get("CI") and not os.environ.get("AGENTOS_HEADLESS")
    if should_open:
        threading.Thread(target=_open_browser_when_ready, args=(launch_url, health_url), daemon=True).start()

    config = uvicorn.Config(create_app(settings), host=bind_host, port=bind_port, log_level=log_level, access_log=False)
    server = uvicorn.Server(config)
    try:
        await server.serve()
    except OSError as exc:
        print(f"ERROR: Could not start Control Center on {bind_host}:{bind_port}: {exc}", file=sys.stderr)
        return 1
    return 0
