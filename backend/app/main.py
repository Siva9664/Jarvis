"""
JARVIS Central Brain — Main FastAPI Application.
Runs on PC-2 (Ubuntu 24.04 / RTX 5070) coordinating distributed agents and interfaces.
"""

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.app.core.config import ConfigError, get_config

# Validate secrets/CORS before anything touches the DB or opens a socket.
# Raises ConfigError (with a clear message) if the environment is unsafe.
try:
    config = get_config()
except ConfigError as exc:
    if __name__ == "__main__":
        print(exc, file=sys.stderr)
        sys.exit(1)
    raise

from backend.app.api.approvals import router as approvals_router  # noqa: E402
from backend.app.api.auth import router as auth_router  # noqa: E402
from backend.app.api.chat import router as chat_router  # noqa: E402
from backend.app.api.devices import registration_router as device_registration_router  # noqa: E402
from backend.app.api.devices import router as devices_router  # noqa: E402
from backend.app.api.memory import router as memory_router  # noqa: E402
from backend.app.api.models import router as models_router  # noqa: E402
from backend.app.api.tasks import router as tasks_router  # noqa: E402
from backend.app.api.ws import router as ws_router  # noqa: E402
from backend.app.core.owner_auth import session_is_valid  # noqa: E402
from backend.app.db.models import DBManager  # noqa: E402
from backend.app.router.registry import get_connection_manager  # noqa: E402

db = DBManager()

async def stale_device_monitor():
    """Periodically marks devices offline if no heartbeat was received."""
    while True:
        try:
            await asyncio.sleep(15)
            db.mark_stale_devices_offline(timeout_seconds=45)
        except asyncio.CancelledError:
            break
        except Exception:
            pass

SESSION_SWEEP_SECONDS = 5


async def client_session_watchdog():
    """Closes dashboard sockets whose owner session expired or was revoked."""
    conn_mgr = get_connection_manager()
    while True:
        try:
            await asyncio.sleep(SESSION_SWEEP_SECONDS)
            await conn_mgr.close_invalid_client_sessions(session_is_valid)
        except asyncio.CancelledError:
            break
        except Exception:
            pass

CANCEL_SWEEP_SECONDS = 5


async def cancel_confirmation_watchdog():
    """Stops the device never confirmed become "Stop unconfirmed" instead of hanging in "Stopping"."""
    from backend.app.services.task_service import get_task_service

    service = get_task_service()
    while True:
        try:
            await asyncio.sleep(CANCEL_SWEEP_SECONDS)
            await service.sweep_unconfirmed_cancels()
        except asyncio.CancelledError:
            break
        except Exception:
            pass

@asynccontextmanager
async def lifespan(app: FastAPI):
    tasks = [
        asyncio.create_task(stale_device_monitor()),
        asyncio.create_task(client_session_watchdog()),
        asyncio.create_task(cancel_confirmation_watchdog()),
    ]
    yield
    for task in tasks:
        task.cancel()
    for task in tasks:
        try:
            await task
        except asyncio.CancelledError:
            pass

# The OpenAPI schema and docs list every route; off unless explicitly enabled for local dev.
_docs = os.getenv("JARVIS_ENABLE_DOCS") == "1"

app = FastAPI(
    title="JARVIS Central Brain API",
    version="1.0.0",
    description="Distributed Personal AI Operating System Central Intelligence Hub",
    lifespan=lifespan,
    docs_url="/docs" if _docs else None,
    redoc_url=None,
    openapi_url="/openapi.json" if _docs else None,
)

# CORS: only the explicit origins from JARVIS_ALLOWED_ORIGINS (dashboard, phone PWA).
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-CSRF-Token"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response

# Include Routers
app.include_router(auth_router)
app.include_router(device_registration_router)
app.include_router(devices_router)
app.include_router(tasks_router)
app.include_router(approvals_router)
app.include_router(models_router)
app.include_router(memory_router)
app.include_router(chat_router)
app.include_router(ws_router)

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "JARVIS Central Brain",
        "version": "1.0.0",
    }


# --- Built dashboard on the same origin (production / phone over `tailscale serve`) ---
_API_PREFIXES = ("api/", "auth/", "ws/", "health")


def _mount_dashboard(dist: Path) -> None:
    index = dist / "index.html"

    @app.get("/{path:path}", include_in_schema=False)
    def dashboard(path: str):
        if path.startswith(_API_PREFIXES):
            raise HTTPException(status_code=404)
        candidate = (dist / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(dist.resolve()):
            return FileResponse(candidate)
        # SPA routes (/devices, /tasks, ...) all load index.html; the app decides what to show.
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


if config.dashboard_dir and (Path(config.dashboard_dir) / "index.html").is_file():
    _mount_dashboard(Path(config.dashboard_dir))


def run() -> None:
    """Entry point for `python -m backend.app.main` / `jarvis-brain`."""
    import uvicorn

    uvicorn.run(app, host=config.host, port=config.port)


if __name__ == "__main__":
    run()
