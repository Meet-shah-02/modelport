"""Public behavior and adversarial boundaries for the local ModelPort service.

No expected probability or quality target is coupled to the training code.
HTTP calls use Starlette's in-process transport, never a listening socket.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil

import pytest
from fastapi.testclient import TestClient

from modelport import api
from modelport.engine import Registry
from modelport.schemas import PredictRequest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8765"
BODY_LIMIT = 32768
VALID_INSTANCE = {
    "tenure_months": 12,
    "monthly_spend": 49.5,
    "support_tickets": 2,
    "usage_minutes": 840.0,
    "contract_monthly": True,
}


def request_body(version="v1", instances=None):
    return {
        "model_version": version,
        "instances": [dict(VALID_INSTANCE)] if instances is None else instances,
    }


@pytest.fixture(scope="module")
def client():
    app = api.create_app() if hasattr(api, "create_app") else api.app
    with TestClient(app, base_url=BASE_URL) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def registry():
    return Registry()


def assert_prediction_contract(result, version, count):
    assert result["model_version"] == version
    digest = result["model_sha256"]
    assert isinstance(digest, str) and len(digest) == 64
    assert all(character in "0123456789abcdef" for character in digest)
    assert len(result["predictions"]) == count
    for prediction in result["predictions"]:
        probability = prediction["churn_probability"]
        assert isinstance(probability, (int, float)) and not isinstance(probability, bool)
        assert math.isfinite(probability) and 0 <= probability <= 1
        assert prediction["label"] in {"at_risk", "lower_risk"}


def test_health_is_reachable_without_browser_origin(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert isinstance(response.json(), dict)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_metadata_and_predictions_identify_the_selected_artifact(client, registry, version):
    metadata = client.get(f"/v1/models/{version}")
    assert metadata.status_code == 200
    assert metadata.json() == json.loads(json.dumps(registry.info(version)))
    response = client.post("/v1/predict", json=request_body(version))
    assert response.status_code == 200
    result = response.json()
    assert_prediction_contract(result, version, 1)
    artifact_bytes = (PROJECT_ROOT / "artifacts" / f"{version}.json").read_bytes()
    assert result["model_sha256"] == hashlib.sha256(artifact_bytes).hexdigest()


def test_versions_have_distinct_hashes_and_repeatable_outputs(client, registry):
    results = {}
    for version in ("v1", "v2"):
        payload = request_body(version)
        first = client.post("/v1/predict", json=payload)
        second = client.post("/v1/predict", json=payload)
        assert first.status_code == second.status_code == 200
        assert first.json() == second.json()
        assert first.json() == registry.predict(PredictRequest.model_validate(payload))
        results[version] = first.json()
    assert results["v1"]["model_sha256"] != results["v2"]["model_sha256"]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_batch_order_and_duplicate_instances_match_individual_requests(client, version):
    low = {
        "tenure_months": 0, "monthly_spend": 0, "support_tickets": 0,
        "usage_minutes": 0, "contract_monthly": False,
    }
    high = {
        "tenure_months": 120, "monthly_spend": 500, "support_tickets": 20,
        "usage_minutes": 10000, "contract_monthly": True,
    }
    rows = [high, low, dict(VALID_INSTANCE), high]
    batch = client.post("/v1/predict", json=request_body(version, rows))
    assert batch.status_code == 200
    assert_prediction_contract(batch.json(), version, len(rows))
    singles = []
    for row in rows:
        response = client.post("/v1/predict", json=request_body(version, [row]))
        assert response.status_code == 200
        singles.append(response.json()["predictions"][0])
    assert batch.json()["predictions"] == singles


def test_maximum_batch_is_accepted(client):
    response = client.post("/v1/predict", json=request_body(instances=[dict(VALID_INSTANCE) for _ in range(64)]))
    assert response.status_code == 200
    assert_prediction_contract(response.json(), "v1", 64)


@pytest.mark.parametrize("count", [0, 65])
def test_batch_cardinality_is_bounded(client, count):
    response = client.post("/v1/predict", json=request_body(instances=[dict(VALID_INSTANCE) for _ in range(count)]))
    assert response.status_code == 422


@pytest.mark.parametrize("field,value", [
    ("tenure_months", -1), ("tenure_months", 121),
    ("tenure_months", 1.0), ("tenure_months", "12"), ("tenure_months", True),
    ("monthly_spend", -0.01), ("monthly_spend", 500.01),
    ("monthly_spend", "49.5"), ("monthly_spend", True),
    ("support_tickets", -1), ("support_tickets", 21),
    ("support_tickets", 2.0), ("support_tickets", "2"), ("support_tickets", False),
    ("usage_minutes", -0.01), ("usage_minutes", 10000.01),
    ("usage_minutes", "840"), ("usage_minutes", True),
    ("contract_monthly", 0), ("contract_monthly", 1), ("contract_monthly", "true"),
    ("monthly_spend", None), ("contract_monthly", None),
])
def test_instance_types_and_ranges_are_strict(client, field, value):
    row = dict(VALID_INSTANCE, **{field: value})
    response = client.post("/v1/predict", json=request_body(instances=[row]))
    assert response.status_code == 422


@pytest.mark.parametrize("field", list(VALID_INSTANCE))
def test_missing_features_are_rejected(client, field):
    row = dict(VALID_INSTANCE)
    del row[field]
    assert client.post("/v1/predict", json=request_body(instances=[row])).status_code == 422


@pytest.mark.parametrize("version", ["v3", "../manifest", "/tmp/model.json", "https://example.invalid/model", "", None, 1, True])
def test_model_selection_is_an_allowlisted_identifier(client, version):
    response = client.post("/v1/predict", json=request_body(version))
    assert response.status_code == 422


def test_unknown_metadata_version_is_not_a_filesystem_lookup(client):
    response = client.get("/v1/models/not-a-model")
    assert response.status_code in {404, 422}


@pytest.mark.parametrize("level", ["request", "instance"])
def test_extra_fields_cannot_introduce_model_sources_or_features(client, level):
    payload = request_body()
    if level == "request":
        payload["model_url"] = "http://169.254.169.254/latest/meta-data/"
    else:
        payload["instances"][0]["arbitrary_feature"] = 1
    assert client.post("/v1/predict", json=payload).status_code == 422


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e9999"])
def test_nonfinite_json_never_reaches_prediction(client, token):
    raw = json.dumps(request_body()).replace('"monthly_spend": 49.5', f'"monthly_spend": {token}')
    response = client.post("/v1/predict", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code in {400, 422}


@pytest.mark.parametrize("raw", ['{', 'null', '[]', '{"model_version":"v1","instances":null}'])
def test_invalid_json_or_document_shape_is_rejected(client, raw):
    response = client.post("/v1/predict", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code in {400, 422}


@pytest.mark.parametrize("content_type", ["text/plain", "application/octet-stream", "application/x-www-form-urlencoded"])
def test_prediction_requires_json_content_type(client, content_type):
    response = client.post("/v1/predict", content=json.dumps(request_body()), headers={"Content-Type": content_type})
    assert response.status_code == 415


@pytest.mark.parametrize("host", ["evil.invalid", "127.0.0.1.evil.invalid", "localhost.evil.invalid", "0.0.0.0"])
def test_untrusted_host_is_rejected(client, host):
    response = client.get("/health", headers={"Host": host})
    assert response.status_code in {400, 403, 421}


@pytest.mark.parametrize("origin", ["http://evil.invalid", "null", "http://127.0.0.1:8766", "http://localhost:8765", "http://127.0.0.1.evil.invalid:8765"])
def test_browser_origin_must_match_the_actual_request_host(client, origin):
    response = client.post("/v1/predict", json=request_body(), headers={"Origin": origin})
    assert response.status_code in {400, 403, 421}


@pytest.mark.parametrize("host", ["127.0.0.1:8765", "localhost:8765"])
def test_matching_loopback_host_and_origin_are_accepted(client, host):
    response = client.post("/v1/predict", json=request_body(), headers={"Host": host, "Origin": f"http://{host}"})
    assert response.status_code == 200


def test_body_limit_is_inclusive_and_measured_in_bytes(client):
    body = json.dumps(request_body()).encode()
    at_limit = body + b" " * (BODY_LIMIT - len(body))
    headers = {"Content-Type": "application/json"}
    assert client.post("/v1/predict", content=at_limit, headers=headers).status_code == 200
    assert client.post("/v1/predict", content=at_limit + b" ", headers=headers).status_code == 413


@pytest.mark.parametrize("declared_length", [None, "1"])
def test_streamed_oversize_body_cannot_bypass_the_limit(client, declared_length):
    body = json.dumps(request_body()).encode() + b" " * BODY_LIMIT
    headers = {"Content-Type": "application/json"}
    if declared_length is not None:
        headers["Content-Length"] = declared_length
    chunks = (body[offset:offset + 4096] for offset in range(0, len(body), 4096))
    response = client.post("/v1/predict", content=chunks, headers=headers)
    assert response.status_code == 413


@pytest.fixture
def artifact_copy(tmp_path):
    target = tmp_path / "artifacts"
    shutil.copytree(PROJECT_ROOT / "artifacts", target)
    return target


def publish_test_bytes(root, filename, raw):
    """Refresh the fixture digest so parsing tests reach past integrity checks."""
    (root / filename).write_bytes(raw)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["models"][Path(filename).stem] = hashlib.sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest))


def test_valid_copied_release_is_loadable(artifact_copy):
    copied = Registry(artifact_copy)
    result = copied.predict(PredictRequest.model_validate(request_body()))
    assert_prediction_contract(result, "v1", 1)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_coefficient_tampering_breaks_release_integrity(artifact_copy, version):
    path = artifact_copy / f"{version}.json"
    artifact = json.loads(path.read_text())
    artifact["coefficients"][0] += 0.125
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError):
        Registry(artifact_copy)


def test_manifest_digest_tampering_is_rejected(artifact_copy):
    path = artifact_copy / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["models"]["v1"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        Registry(artifact_copy)


@pytest.mark.parametrize("invalid_raw", [b"{", b"null", b"[]"])
def test_invalid_artifact_json_fails_even_with_matching_digest(artifact_copy, invalid_raw):
    publish_test_bytes(artifact_copy, "v1.json", invalid_raw)
    with pytest.raises(ValueError):
        Registry(artifact_copy)


def test_duplicate_artifact_key_is_rejected_even_with_matching_digest(artifact_copy):
    artifact = json.loads((artifact_copy / "v1.json").read_text())
    raw = json.dumps(artifact).encode()
    duplicate = b'{"version":"v1",' + raw[1:]
    publish_test_bytes(artifact_copy, "v1.json", duplicate)
    with pytest.raises(ValueError):
        Registry(artifact_copy)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e9999"])
def test_nonfinite_artifact_coefficient_fails_even_with_matching_digest(artifact_copy, token):
    artifact = json.loads((artifact_copy / "v1.json").read_text())
    artifact["coefficients"][0] = "NONFINITE_COEFFICIENT"
    raw = json.dumps(artifact).replace('"NONFINITE_COEFFICIENT"', token).encode()
    publish_test_bytes(artifact_copy, "v1.json", raw)
    with pytest.raises(ValueError):
        Registry(artifact_copy)


def test_duplicate_manifest_key_is_rejected(artifact_copy):
    path = artifact_copy / "manifest.json"
    raw = path.read_bytes().lstrip()
    path.write_bytes(b'{"schema_version":1,' + raw[1:])
    with pytest.raises(ValueError):
        Registry(artifact_copy)


def test_oversize_model_artifact_is_rejected(artifact_copy):
    raw = (artifact_copy / "v1.json").read_bytes() + b" " * BODY_LIMIT
    publish_test_bytes(artifact_copy, "v1.json", raw)
    with pytest.raises(ValueError):
        Registry(artifact_copy)


@pytest.mark.parametrize("filename", ["v1.json", "manifest.json"])
def test_artifact_symlink_cannot_escape_release_directory(artifact_copy, tmp_path, filename):
    path = artifact_copy / filename
    outside = tmp_path / f"outside-{filename}"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(ValueError):
        Registry(artifact_copy)


def test_validation_errors_do_not_echo_untrusted_payloads(client):
    marker = "DO_NOT_ECHO_UNTRUSTED_MODEL_SOURCE"
    payload = dict(request_body(), model_url=f"https://example.invalid/{marker}")
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 422
    assert marker not in response.text

