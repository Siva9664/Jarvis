"""Optional offline dictation. Audio stays in memory and never triggers a tool."""
from __future__ import annotations

import asyncio
import logging
import os
import threading

from fastapi import FastAPI, HTTPException, Request

MAX_BYTES = 16_000 * 4 * 30
logger = logging.getLogger(__name__)


class LocalVoice:
    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    def decode(self, data: bytes) -> str:
        if not self._lock.acquire(blocking=False):
            raise HTTPException(409, "Another recording is being transcribed.")
        try:
            import numpy as np
            from faster_whisper import WhisperModel

            samples = np.frombuffer(data, dtype="<f4")
            if not np.isfinite(samples).all() or np.abs(samples).max() > 2:
                raise HTTPException(400, "Invalid audio samples.")
            if self._model is None:
                self._model = WhisperModel(os.getenv("JARVIS_WHISPER_MODEL", "base"), device="cpu",
                                           compute_type="int8", local_files_only=True)
            segments, _ = self._model.transcribe(samples.copy(), beam_size=3, vad_filter=True)
            return " ".join(s.text.strip() for s in segments).strip()
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("Offline transcription unavailable (%s)", type(exc).__name__)
            raise HTTPException(503, "Install the speech extra and set JARVIS_WHISPER_MODEL to a local "
                                     "faster-whisper model directory. You can still type.") from None
        finally:
            self._lock.release()


def add_voice_routes(app: FastAPI):
    voice = LocalVoice()

    @app.post("/voice/transcribe")
    async def transcribe(request: Request):
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "Expected mono float32 PCM at 16 kHz.")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Record at most 30 seconds.")
            data.extend(chunk)
        if not data or len(data) % 4:
            raise HTTPException(400, "Incomplete audio samples.")
        return {"text": await asyncio.to_thread(voice.decode, bytes(data))}
