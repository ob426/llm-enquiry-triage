"""The interface every triage backend implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Enquiry:
    subject: str
    body: str


class BackendError(RuntimeError):
    """The backend could not produce a result (API error, refusal, bad output)."""


class BackendUnavailable(BackendError):
    """The backend cannot run at all in this environment (e.g. no API key)."""


class TriageBackend(ABC):
    name: str = "base"

    @abstractmethod
    def classify(self, enquiry: Enquiry) -> dict[str, Any]:
        """Return a raw result dict. The pipeline validates it against the schema."""
