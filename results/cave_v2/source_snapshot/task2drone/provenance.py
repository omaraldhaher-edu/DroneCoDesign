"""Shared request identity for adapters, screening, and cache isolation."""

import hashlib

from .models import EvaluationRequest, JsonModel, Provenance


def identifier(model: JsonModel) -> str:
    normalized = type(model).from_dict(model.to_dict())
    return hashlib.sha256(normalized.to_json().encode("utf-8")).hexdigest()


def provenance(request: EvaluationRequest) -> Provenance:
    return Provenance(
        candidate_id=identifier(request.vehicle.components), request_id=identifier(request),
        task_id=request.mission.task_id, environment_id=request.mission.environment_id,
        seed=request.seed, backend=request.backend, fidelity=request.fidelity,
        vehicle_model_version=request.vehicle.model_version,
        inner_loop_settings=dict(request.inner_loop_settings),
    )
