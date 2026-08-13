"""Speech in.

Stubbed to typed text in simulation, which is what makes the whole
conversation loop exercisable with no microphone and no model download.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class SpeechToText(ABC):
    @abstractmethod
    def listen(self) -> str | None:
        """Next utterance, or None when the input is exhausted."""


class ScriptedSTT(SpeechToText):
    """Replays a fixed list of utterances. Used by tests and evals."""

    def __init__(self, utterances: list[str]) -> None:
        self._queue = list(utterances)

    def listen(self) -> str | None:
        return self._queue.pop(0) if self._queue else None


class StdinSTT(SpeechToText):
    """Reads typed lines. The interactive desktop path."""

    def __init__(self, prompt: str = "you> ") -> None:
        self.prompt = prompt

    def listen(self) -> str | None:
        try:
            line = input(self.prompt).strip()
        except (EOFError, KeyboardInterrupt):
            return None
        return line or None


class WhisperSTT(SpeechToText):
    """Real transcription. Written when there is a microphone to read."""

    def __init__(self, model_size: str = "base.en") -> None:
        from faster_whisper import WhisperModel  # noqa: PLC0415

        self._model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def listen(self) -> str | None:  # pragma: no cover - hardware path
        raise NotImplementedError(
            "wire up wake-word capture before enabling WhisperSTT"
        )
