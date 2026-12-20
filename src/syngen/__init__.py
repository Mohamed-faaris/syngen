"""SynGen: standalone synthetic dataset generation engine."""
from .api import SynGenClient, GenerationRequest, GenerationResult, SynGenService

__version__ = "0.2.0"
__all__ = ["SynGenClient", "GenerationRequest", "GenerationResult", "SynGenService"]
