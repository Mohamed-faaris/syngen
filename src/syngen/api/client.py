"""Small Python client used by other programs to request dataset generation."""
from __future__ import annotations

from typing import Sequence

from .service import GenerationRequest, GenerationResult, SynGenService


class SynGenClient:
    """In-process client. A network transport can implement the same interface later."""

    def __init__(self, service: SynGenService | None = None) -> None:
        self._service = service or SynGenService()

    def generate(self, config_path: str, overrides: Sequence[str] = ()) -> GenerationResult:
        return self._service.generate(GenerationRequest(config_path, tuple(overrides)))
