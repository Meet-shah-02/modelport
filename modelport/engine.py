"""Safe JSON-only model loading and dependency-light logistic inference.

The manifest detects release drift; it is NOT a signature against an attacker
who can rewrite both the model and manifest. No request can choose a path.
"""

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .schemas import FEATURES, PredictRequest, Version

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
Finite = Annotated[float, Field(allow_inf_nan=False, ge=-10000, le=10000)]


class ArtifactError(ValueError):
    """A release artifact failed integrity or schema validation."""


class ModelArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    schema_version: Literal[1]
    version: Version
    task: Literal["synthetic_churn"]
    model_type: Literal["standardized_logistic_regression"]
    feature_order: list[str]
    mean: Annotated[list[Finite], Field(min_length=5, max_length=5)]
    scale: Annotated[list[Finite], Field(min_length=5, max_length=5)]
    coefficients: Annotated[list[Finite], Field(min_length=5, max_length=5)]
    intercept: Finite
    threshold: Literal[0.5]
    training_rows: Annotated[int, Field(ge=100, le=100000)]
    training_seed: int
    dataset_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

    @model_validator(mode="after")
    def semantics(self):
        if self.feature_order != list(FEATURES) or any(x <= 0 for x in self.scale):
            raise ValueError("Invalid feature order or scaling")
        return self


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ArtifactError("Duplicate JSON object key")
        result[key] = value
    return result


def _constant(_value):
    raise ArtifactError("Non-finite JSON value")


def _read(path: Path, root: Path) -> bytes:
    if path.is_symlink() or not path.is_file() or path.resolve().parent != root.resolve():
        raise ArtifactError("Artifact path is not an approved regular file")
    with path.open("rb") as stream:
        data = stream.read(32769)
    if len(data) > 32768:
        raise ArtifactError("Artifact too large")
    return data


class Registry:
    def __init__(self, root: Path = ARTIFACTS):
        self._models: dict[str, ModelArtifact] = {}
        self._hashes: dict[str, str] = {}
        try:
            manifest = json.loads(_read(root / "manifest.json", root),
                                  object_pairs_hook=_pairs, parse_constant=_constant)
            if (set(manifest) != {"schema_version", "models"}
                    or type(manifest["schema_version"]) is not int
                    or manifest["schema_version"] != 1
                    or set(manifest["models"]) != {"v1", "v2"}):
                raise ArtifactError("Invalid manifest")
            for version in ("v1", "v2"):
                expected = manifest["models"][version]
                if not isinstance(expected, str) or len(expected) != 64:
                    raise ArtifactError("Invalid manifest digest")
                raw = _read(root / f"{version}.json", root)
                digest = hashlib.sha256(raw).hexdigest()
                if digest != expected:
                    raise ArtifactError("Model hash does not match release manifest")
                parsed = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
                model = ModelArtifact.model_validate(parsed)
                if model.version != version:
                    raise ArtifactError("Version does not match fixed release slot")
                self._models[version] = model
                self._hashes[version] = digest
        except (OSError, TypeError, KeyError, json.JSONDecodeError, ValidationError) as exc:
            raise ArtifactError("Invalid or unavailable model release") from exc

    def info(self, version: str) -> dict:
        if version not in self._models:
            raise ValueError("Unknown model version")
        model = self._models[version]
        return {"model_version": version, "model_sha256": self._hashes[version],
                "task": model.task, "model_type": model.model_type,
                "feature_order": model.feature_order, "threshold": model.threshold,
                "training_rows": model.training_rows, "dataset_sha256": model.dataset_sha256,
                "data_notice": "Entirely synthetic; not validated for real churn decisions."}

    def predict(self, request: PredictRequest) -> dict:
        model = self._models[request.model_version]
        predictions = []
        for row in request.instances:
            z = model.intercept + sum(c * (v - m) / s for c, v, m, s in
                                      zip(model.coefficients, row.vector(), model.mean, model.scale))
            # Stable sigmoid avoids overflow, even on valid boundary values.
            p = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
            predictions.append({"churn_probability": round(p, 10),
                                "label": "at_risk" if p >= model.threshold else "lower_risk"})
        return {"model_version": request.model_version,
                "model_sha256": self._hashes[request.model_version], "predictions": predictions}
