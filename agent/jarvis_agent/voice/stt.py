"""
Speech-to-Text (STT) Module for Jarvis.
Provides local audio transcription using Faster-Whisper or Whisper.cpp.
"""

from pathlib import Path


class SpeechToText:
    def __init__(self, model_size: str = "base.en", device: str = "auto"):
        self.model_size = model_size
        self.device = device
        self._model = None
        self._is_available = self._check_availability()

    def _check_availability(self) -> bool:
        try:
            import faster_whisper  # noqa: F401  (availability check; a real import catches broken installs)
            return True
        except ImportError:
            return False

    def is_available(self) -> bool:
        return self._is_available

    def load_model(self):
        if not self._is_available:
            raise RuntimeError(
                "faster-whisper is not installed. Run 'pip install faster-whisper sounddevice' to enable voice input."
            )
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.model_size, device=self.device, compute_type="int8")

    def transcribe_file(self, audio_path: str) -> str:
        """Transcribes an audio file into text."""
        self.load_model()
        segments, _ = self._model.transcribe(audio_path, beam_size=5)
        text = " ".join([segment.text for segment in segments]).strip()
        return text

    def listen_and_transcribe(self, duration_seconds: int = 5) -> str:
        """Records from microphone for duration and transcribes."""
        try:
            import tempfile
            import wave

            import numpy  # noqa: F401  (sounddevice returns numpy arrays; fail early if missing)
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("Audio recording dependencies missing. Install 'sounddevice' and 'numpy'.") from exc

        sample_rate = 16000
        recording = sd.rec(int(duration_seconds * sample_rate), samplerate=sample_rate, channels=1, dtype='int16')
        sd.wait()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = f.name
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(recording.tobytes())

        try:
            return self.transcribe_file(wav_path)
        finally:
            Path(wav_path).unlink(missing_ok=True)
