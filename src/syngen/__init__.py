"""SynGen synthetic-data generation SDK and legacy in-process client."""
from .api import SynGenClient, GenerationRequest, GenerationResult, SynGenService
from .core.manager import SynGen
from .scene import SceneAPI
from .rendering import RenderingAPI
from .ground_truth import GroundTruthAPI
from .exporters import (BaseExporter, CameraAnnotation, DatasetFrame, DatasetBundle,
                        ExportAPI, ExporterRegistry, ObjectAnnotation, COCOExporter,
                        YOLOExporter, Benchmark6DExporter, BOPExporter)

__version__ = "0.3.0"
__all__ = [
    "SynGen", "SynGenClient", "GenerationRequest", "GenerationResult", "SynGenService",
    "SceneAPI", "RenderingAPI", "GroundTruthAPI", "BaseExporter", "CameraAnnotation",
    "DatasetFrame", "DatasetBundle", "ExportAPI", "ExporterRegistry", "ObjectAnnotation",
    "COCOExporter", "YOLOExporter", "Benchmark6DExporter", "BOPExporter",
]
