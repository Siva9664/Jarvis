"""
Wake Word Detection Engine for JARVIS using openWakeWord with Push-To-Talk fallback.
"""

import logging
from typing import Callable

logger = logging.getLogger("WakeWord")

class WakeWordDetector:
    def __init__(self, wake_word: str = "hey jarvis", threshold: float = 0.5):
        self.wake_word = wake_word.lower()
        self.threshold = threshold
        self.is_openwakeword_installed = self._check_installed()

    def _check_installed(self) -> bool:
        try:
            import openwakeword  # noqa: F401  (availability check; a real import catches broken installs)
            return True
        except ImportError:
            return False

    def listen_for_wake_word(self, on_wake: Callable[[], None], stop_event=None):
        """
        Listens for wake word on default microphone.
        Falls back cleanly to instructions if openwakeword is not installed.
        """
        if not self.is_openwakeword_installed:
            logger.warning("openWakeWord not installed. Please use Push-To-Talk mode or install openwakeword.")
            return

        try:
            import numpy as np
            import pyaudio
            from openwakeword.model import Model

            oww_model = Model(wakeword_models=[self.wake_word], inference_framework="onnx")
            p = pyaudio.PyAudio()
            stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=1280)

            while not (stop_event and stop_event.is_set()):
                audio = np.frombuffer(stream.read(1280), dtype=np.int16)
                prediction = oww_model.predict(audio)
                for mdl in prediction:
                    if prediction[mdl] >= self.threshold:
                        logger.info("Wake word '%s' detected!", self.wake_word)
                        on_wake()
                        oww_model.reset()

            stream.stop_stream()
            stream.close()
            p.terminate()

        except Exception as e:
            logger.error("Wake word listening error: %s", str(e))
