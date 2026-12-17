import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.control_center import router as control_center_router
from app.api.routes import router as legacy_router
from app.config import Settings, get_settings
from app.control_center.container import ControlCenterContainer
from app.control_center.security import ControlCenterError

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def create_app(
    settings: Settings | None = None,
    *,
    container: ControlCenterContainer | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    cc = container or ControlCenterContainer(app_settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        cc.initialize()
        yield
        from app.agent.llm import aclose_shared_clients

        await aclose_shared_clients()

    app = FastAPI(
        title="AgentOS Control Center API",
        version="1.0.0",
        description="Operational command center for the AgentOS four-agent creative platform.",
        lifespan=lifespan,
    )
    app.state.control_center = cc

    def authenticate(request: Request) -> str:
        return cc.authenticator.authenticate_request(request)

    @app.exception_handler(ControlCenterError)
    async def handle_control_center_error(request: Request, exc: ControlCenterError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return JSONResponse(status_code=exc.status_code, content=exc.envelope(request_id).model_dump(mode="json"))

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        details = [
            {"loc": [str(x) for x in err.get("loc", [])], "msg": err.get("msg", ""), "type": err.get("type", "")}
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed.",
                    "request_id": request_id,
                    "details": details,
                }
            },
        )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request.state.request_id = f"req_{uuid.uuid4().hex[:12]}"
        content_length = request.headers.get("content-length")
        limit = 12 * 1024 * 1024 if request.url.path == "/api/v1/analytics/upload" else app_settings.control_center_max_body_bytes
        if content_length:
            try:
                if int(content_length) > limit:
                    return JSONResponse(
                        status_code=413,
                        content={"error": {"code": "payload_too_large", "message": f"Request body exceeds {limit} bytes.", "request_id": request.state.request_id}},
                    )
            except ValueError:
                pass
        start = time.monotonic()
        try:
            response = await call_next(request)
        except ControlCenterError as exc:
            response = JSONResponse(status_code=exc.status_code, content=exc.envelope(request.state.request_id).model_dump(mode="json"))
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            cc.system.record_request(latency_ms=(time.monotonic() - start) * 1000.0, status_code=response.status_code)
        return response

    allowed_origins = [
        f"http://{app_settings.control_center_host}:{app_settings.control_center_port}",
        f"http://localhost:{app_settings.control_center_port}",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(dict.fromkeys(allowed_origins)),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-AgentOS-Token", "Last-Event-ID"],
        expose_headers=["X-Request-ID"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(control_center_router, dependencies=[Depends(authenticate)])
    app.include_router(legacy_router, dependencies=[Depends(authenticate)])

    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="spa-assets")

    @app.get("/{full_path:path}", include_in_schema=False, response_model=None)
    async def spa_fallback(full_path: str):
        if full_path.startswith(("api/", "docs", "openapi.json", "redoc", "health")):
            return JSONResponse(
                status_code=404,
                content={"error": {"code": "not_found", "message": f"No route matches '/{full_path}'."}},
            )
        index_file = FRONTEND_DIST / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file), media_type="text/html")
        return JSONResponse(
            status_code=200,
            content={
                "service": "AgentOS Control Center API",
                "status": "frontend_not_built",
                "api_docs": "/docs",
                "hint": "Build the frontend with `cd frontend && npm run build` or run `npm run dev` on port 5173.",
            },
        )

    return app


app = create_app()
