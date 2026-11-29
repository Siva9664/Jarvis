"""
Text-to-Speech (TTS) Module for Jarvis.
Provides local voice generation using Piper, Kokoro, or fallback system speech engines.
"""

import subprocess
import shutil
from typing import Optional
from pathlib import Path

class TextToSpeech:
    def __init__(self, voice_model: str = "en_US-lessac-medium"):
        self.voice_model = voice_model
        self.piper_bin = shutil.which("piper")
        self.spd_say_bin = shutil.which("spd-say")
        self.espeak_bin = shutil.which("espeak") or shutil.which("espeak-ng")

    def speak(self, text: str):
        """Speaks the text aloud using the best available local engine."""
        clean_text = text.replace('"', '\\"').replace("`", "")
        
        # 1. Check if Piper CLI is available
        if self.piper_bin:
            try:
                # Pipe text to piper and play via aplay
                p1 = subprocess.Popen(["echo", clean_text], stdout=subprocess.PIPE)
                p2 = subprocess.Popen([self.piper_bin, "--model", self.voice_model, "--output-raw"], stdin=p1.stdout, stdout=subprocess.PIPE)
                subprocess.run(["aplay", "-r", "22050", "-f", "S16_LE", "-t", "raw"], stdin=p2.stdout)
                return
            except Exception:
                pass

        # 2. Check for spd-say (standard on Ubuntu/Debian/Linux desktops)
        if self.spd_say_bin:
            try:
                subprocess.run([self.spd_say_bin, clean_text], check=True)
                return
            except Exception:
                pass

        # 3. Check for espeak / espeak-ng
        if self.espeak_bin:
            try:
                subprocess.run([self.espeak_bin, clean_text], check=True)
                return
            except Exception:
                pass

        # If no TTS engine is installed
        # Silently succeed so agent doesn't crash on headless systems
