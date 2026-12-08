"""Reproduce two fixed releases from wholly synthetic, seeded churn data."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .engine import ARTIFACTS, Registry
from .schemas import FEATURES, Instance, PredictRequest

SEED = 20261208
ROWS = 6000


def canonical(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def dataset():
    rng = np.random.default_rng(SEED)
    tenure = rng.integers(0, 121, ROWS)
    spend = np.round(rng.uniform(15, 300, ROWS), 2)
    tickets = rng.integers(0, 12, ROWS)
    usage = np.round(rng.uniform(0, 5000, ROWS), 2)
    monthly = rng.integers(0, 2, ROWS)
    x = np.column_stack([tenure, spend, tickets, usage, monthly]).astype(float)
    # A deliberately synthetic probabilistic rule, not a customer-derived model.
    z = -0.2 - 0.022 * tenure + 0.004 * spend + 0.27 * tickets - 0.00055 * usage + 0.85 * monthly
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    digest = hashlib.sha256(canonical({"features": x.tolist(), "labels": y.tolist()})).hexdigest()
    train, heldout = train_test_split(np.arange(ROWS), test_size=0.2, random_state=42, stratify=y)
    return x, y, train, heldout, digest


def _write_immutable(path: Path, data: bytes):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to change immutable release file: {path.name}")
        return
    with path.open("xb") as stream:
        stream.write(data)


def run():
    x, y, train, heldout, digest = dataset()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    manifest, metrics = {"schema_version": 1, "models": {}}, {}
    serialized_outputs = {}
    configs = {"v1": {"rows": 1200, "C": 0.05}, "v2": {"rows": len(train), "C": 1.0}}
    for version, config in configs.items():
        idx = train[:config["rows"]]
        scaler = StandardScaler().fit(x[idx])
        model = LogisticRegression(C=config["C"], random_state=SEED, solver="lbfgs", max_iter=1000)
        model.fit(scaler.transform(x[idx]), y[idx])
        artifact = {"schema_version": 1, "version": version, "task": "synthetic_churn",
                    "model_type": "standardized_logistic_regression", "feature_order": list(FEATURES),
                    "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                    "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
                    "threshold": 0.5, "training_rows": len(idx), "training_seed": SEED,
                    "dataset_sha256": digest}
        raw = canonical(artifact)
        _write_immutable(ARTIFACTS / f"{version}.json", raw)
        manifest["models"][version] = hashlib.sha256(raw).hexdigest()
        probabilities = model.predict_proba(scaler.transform(x[heldout]))[:, 1]
        serialized_outputs[version] = probabilities
        metrics[version] = {"accuracy": float(accuracy_score(y[heldout], probabilities >= 0.5)),
                            "roc_auc": float(roc_auc_score(y[heldout], probabilities)),
                            "log_loss": float(log_loss(y[heldout], probabilities)),
                            "brier_score": float(brier_score_loss(y[heldout], probabilities)),
                            "training_rows": len(idx), "regularization_C": config["C"]}
    _write_immutable(ARTIFACTS / "manifest.json", canonical(manifest))
    registry = Registry()
    for version in ("v1", "v2"):
        observed = []
        for start in range(0, len(heldout), 64):
            instances = [Instance(tenure_months=int(row[0]), monthly_spend=float(row[1]),
                                  support_tickets=int(row[2]), usage_minutes=float(row[3]),
                                  contract_monthly=bool(row[4])) for row in x[heldout[start:start + 64]]]
            observed += [p["churn_probability"] for p in registry.predict(
                PredictRequest(model_version=version, instances=instances))["predictions"]]
        delta = float(np.max(np.abs(np.array(observed) - serialized_outputs[version])))
        if delta > 1e-8:
            raise ValueError("JSON inference differs from scikit-learn")
        metrics[version]["max_json_vs_sklearn_probability_delta"] = delta
    prior = float(y[train].mean())
    report = {"task": "synthetic_churn", "data_source": "Generated from the published probability rule; no customer or personal data.",
              "dataset_rows": ROWS, "seed": SEED, "dataset_sha256": digest,
              "split": {"train_rows": len(train), "heldout_rows": len(heldout), "test_fraction": 0.2,
                        "random_state": 42, "stratified": True, "no_heldout_training": True},
              "dependency_versions": {p: importlib.metadata.version(p) for p in ["numpy", "scikit-learn"]},
              "models": metrics, "manifest": manifest,
              "constant_training_prior_baseline": {"probability": prior,
                "accuracy": float(accuracy_score(y[heldout], np.full(len(heldout), prior >= 0.5))),
                "roc_auc": 0.5, "log_loss": float(log_loss(y[heldout], np.full(len(heldout), prior)))},
              "limitations": ["Synthetic held-out performance does not predict real-world churn accuracy.",
                              "No production usage, customer impact, LLM behavior or generalization claim.",
                              "Two predefined training configurations; the held-out set is not used for fitting."]}
    evidence = ARTIFACTS.parent / "evidence"
    evidence.mkdir(exist_ok=True)
    (evidence / "quality.json").write_bytes(canonical(report))
    print(json.dumps({"quality_report": "evidence/quality.json", "models": metrics}, indent=2))


if __name__ == "__main__":
    run()
