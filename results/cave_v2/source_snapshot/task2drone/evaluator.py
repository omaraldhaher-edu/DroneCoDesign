"""The outer core depends only on this protocol, never on simulator imports."""

from typing import Protocol, runtime_checkable

from .models import EvaluationRequest, EvaluationResult


@runtime_checkable
class TaskEvaluator(Protocol):
    def evaluate(self, request: EvaluationRequest) -> EvaluationResult:
        """Evaluate one request; report expected failures as structured results.

        Invalid inputs and programming errors may raise. Real adapters should
        translate known backend timeouts/failures, without blanket exceptions.
        """
        ...
