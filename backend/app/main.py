"""
JARVIS Central Brain — Main FastAPI Application.
Runs on PC-2 (Ubuntu 24.04 / RTX 5070) coordinating distributed agents and interfaces.
"""

import asyncio
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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
from backend.app.api.devices import router as devices_router  # noqa: E402
from backend.app.api.memory import router as memory_router  # noqa: E402
from backend.app.api.models import router as models_router  # noqa: E402
from backend.app.api.tasks import router as tasks_router  # noqa: E402
from backend.app.api.ws import router as ws_router  # noqa: E402
from backend.app.db.models import DBManager  # noqa: E402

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

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Start periodic stale monitor
    task = asyncio.create_task(stale_device_monitor())
    yield
    # Shutdown
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

app = FastAPI(
    title="JARVIS Central Brain API",
    version="1.0.0",
    description="Distributed Personal AI Operating System Central Intelligence Hub",
    lifespan=lifespan,
)

# CORS: only the explicit origins from JARVIS_ALLOWED_ORIGINS (dashboard, phone PWA).
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# Include Routers
app.include_router(auth_router)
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


def run() -> None:
    """Entry point for `python -m backend.app.main` / `jarvis-brain`."""
    import uvicorn

    uvicorn.run(app, host=config.host, port=config.port)


if __name__ == "__main__":
    run()
