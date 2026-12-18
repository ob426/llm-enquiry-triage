from .base import BackendError, BackendUnavailable, Enquiry, TriageBackend
from .claude import ClaudeBackend
from .rules import RuleBasedBackend

BACKENDS = ("rules", "claude")


def get_backend(name: str, **kwargs) -> TriageBackend:
    if name == "rules":
        return RuleBasedBackend()
    if name == "claude":
        return ClaudeBackend(**kwargs)
    raise ValueError(f"unknown backend {name!r}; choose from {BACKENDS}")


__all__ = [
    "BACKENDS",
    "BackendError",
    "BackendUnavailable",
    "ClaudeBackend",
    "Enquiry",
    "RuleBasedBackend",
    "TriageBackend",
    "get_backend",
]
