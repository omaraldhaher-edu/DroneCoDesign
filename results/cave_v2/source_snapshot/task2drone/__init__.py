"""Task2Drone's provisional, simulator-independent version 1 contract."""

from .models import (
    CandidateDesign,
    EvaluationRequest,
    EvaluationResult,
    Metrics,
    MissionSpec,
    Provenance,
    ResolvedVehicle,
)
from .evaluator import TaskEvaluator

__all__ = [
    "CandidateDesign", "EvaluationRequest", "EvaluationResult", "Metrics",
    "MissionSpec", "Provenance", "ResolvedVehicle", "TaskEvaluator",
]
