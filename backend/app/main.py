"""
JARVIS Central Brain — Main FastAPI Application.
Runs on PC-2 (Ubuntu 24.04 / RTX 5070) coordinating distributed agents and interfaces.
"""

import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.db.models import DBManager
from backend.app.api.devices import router as devices_router
from backend.app.api.tasks import router as tasks_router
from backend.app.api.approvals import router as approvals_router
from backend.app.api.models import router as models_router
from backend.app.api.memory import router as memory_router
from backend.app.api.chat import router as chat_router
from backend.app.api.ws import router as ws_router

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

# Enable CORS for React Web Dashboard and Android Client
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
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
