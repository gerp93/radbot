"""Speech out.

`say` is the only channel the user actually hears, so the transcript kept here
is what the tests and the UI assert against.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class TextToSpeech(ABC):
    @abstractmethod
    def speak(self, text: str) -> None: ...


class RecordingTTS(TextToSpeech):
    """Records instead of speaking. The default in simulation."""

    def __init__(self, echo: bool = False) -> None:
        self.spoken: list[str] = []
        self.echo = echo

    def speak(self, text: str) -> None:
        self.spoken.append(text)
        if self.echo:
            print(f"[robot] {text}")

    @property
    def transcript(self) -> str:
        return "\n".join(self.spoken)


class PiperTTS(TextToSpeech):
    """Real speech via Piper. Runs comfortably in realtime on a Pi 5."""

    def __init__(self, model: str, device: str = "default") -> None:
        import subprocess  # noqa: PLC0415

        self._subprocess = subprocess
        self.model = model
        self.device = device

    def speak(self, text: str) -> None:
        piper = self._subprocess.Popen(
            ["piper", "--model", self.model, "--output_raw"],
            stdin=self._subprocess.PIPE,
            stdout=self._subprocess.PIPE,
        )
        play = self._subprocess.Popen(
            ["aplay", "-D", self.device, "-r", "22050", "-f", "S16_LE", "-t", "raw"],
            stdin=piper.stdout,
        )
        piper.communicate(text.encode("utf-8"))
        play.wait()
