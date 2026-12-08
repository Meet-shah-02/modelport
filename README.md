# ModelPort

**A versioned predictive inference service with a real MCP tool interface.**

ModelPort trains two logistic classifiers on seeded, entirely synthetic account
data, exports their parameters as validated JSON, and serves the same scoring
engine through FastAPI and the official Model Context Protocol Python SDK. A
small browser demo compares model versions and displays their release hashes.

This is a local portfolio prototype, not a customer deployment or a validated
churn product. It does not call an LLM, simulate LLM responses, or require paid
APIs. MCP makes the predictive model available to an agent host; the host is not
included and no natural-language agent behavior is claimed.

## Run locally

Tested with Python 3.12 on macOS ARM64. From this directory:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: -r requirements.lock
.venv/bin/python -m modelport.train
.venv/bin/python -m pytest -q
.venv/bin/python -m modelport
```

Open **http://127.0.0.1:8765/**. The normal launcher always binds to
`127.0.0.1`; only the unprivileged port is configurable (`--port 8765`). There is
no public deployment, authentication, database, container deployment or cloud
infrastructure in this release. Do not expose this unauthenticated synthetic
demo to a network or proxy it onto the Internet.

`requirements.in` pins direct dependencies; `requirements.lock` pins all
installed dependencies. Installation uses official PyPI wheels. The lock records
versions, not wheel hashes or a claim that dependencies have no vulnerabilities.
Review advisories before reuse or deployment. The inference engine itself does
not import scikit-learn, NumPy, pickle or joblib; scikit-learn is used for training
and evaluation only.

## HTTP contract

| Route | Purpose |
|---|---|
| `GET /health` | Readiness after both artifacts have passed validation |
| `GET /v1/models/v1` or `/v1/models/v2` | Release hash, feature order and provenance |
| `POST /v1/predict` | A batch of 1–64 records, with explicit model version |
| `GET /` | Same-origin browser demo |

```sh
curl -s http://127.0.0.1:8765/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"model_version":"v1","instances":[{"tenure_months":12,"monthly_spend":85.0,"support_tickets":3,"usage_minutes":1500.0,"contract_monthly":true}]}'
```

The response includes `model_version`, `model_sha256`, and an ordered
`predictions` array containing `churn_probability` and `label`. The fixed
classification threshold is 0.5. A probability is a model score, not a confidence
interval, an explanation, or a recommendation about a real person.

| Input | Accepted values |
|---|---|
| `tenure_months` | Integer, 0–120 |
| `monthly_spend` | Finite number, 0–500 |
| `support_tickets` | Integer, 0–20 |
| `usage_minutes` | Finite number, 0–10,000 |
| `contract_monthly` | JSON boolean |

Unknown fields, numeric strings, booleans in numeric fields, non-finite numbers,
unknown model versions, empty batches and batches above 64 are rejected. HTTP
bodies are limited to 32 KiB, including streamed bodies with misleading
Content-Length. Error responses do not echo the submitted data.

## Connect an MCP host

The MCP transport is **local stdio only**, not an HTTP listener:

```sh
.venv/bin/python -m modelport.mcp_server
```

In a compatible host, configure this command with the project as its working
directory. Use the absolute path to your own `.venv/bin/python` when the host
does not resolve the project environment. No particular host configuration file
or third-party account is installed or changed by this project.

Exactly two tools are exposed:

- `model_info({"model_version":"v1"})`
- `predict({"request":{"model_version":"v1","instances":[...]}})`

They share the HTTP validation and inference logic, return typed structured
results, and are annotated as read-only, idempotent and closed-world. There are
no tools to run commands, fetch URLs, load arbitrary paths, upload models or
change a model. Tool annotations are descriptive hints, not an authorization
boundary. The installed SDK controls protocol framing; the HTTP body cap does
not apply to a stdio frame. Use only a trusted local MCP host and OS account.

`tests/test_mcp.py` starts the actual server as a subprocess using the official
SDK client, initializes MCP, lists tools, calls both model versions, compares
results with the shared engine, and checks invalid/unknown calls. This is a real
protocol integration test, not a mocked LLM or simulated MCP response.

## Reproducible model evidence

Training and feature generation are in `modelport/train.py`:

- 6,000 seeded synthetic records; the code publishes the complete probabilistic
  label-generation rule. There are no customer records or external datasets.
- A fixed stratified 80/20 train/held-out split produces 4,800 training and 1,200
  held-out rows. No held-out rows are used for model fitting or scaling.
- **v1** uses 1,200 training rows and regularization `C=0.05`; **v2** uses all
  4,800 training rows and `C=1.0`. Both configurations are predefined.
- Each release stores coefficients, standardization parameters, feature order,
  dataset digest and training metadata in a small JSON file. No executable
  model serialization is loaded.
- The manifest fixes each artifact's SHA-256. Reproduction refuses to overwrite
  a release with different bytes. Compare new releases under a new version
  rather than editing a published version in place.

`evidence/quality.json` contains the actual held-out accuracy, ROC-AUC, log loss,
Brier score, constant-training-prior baseline, model hashes and environment
versions. It also records the maximum difference between exported JSON inference
and scikit-learn probabilities across every held-out row.

The first recorded run gave v1 ROC-AUC about **0.816** and v2 about **0.815**.
v2 was **not uniformly better**: its accuracy and ROC-AUC were slightly lower,
while log loss and Brier score were slightly lower. This is retained rather than
selecting only favorable results. These are synthetic benchmark results and say
nothing about real customer churn performance.

## Measure real HTTP latency

```sh
.venv/bin/python -m modelport.benchmark
```

This starts and stops a real loopback uvicorn subprocess on port 8766, performs
10 warmups and 100 sequential one-record requests **per version**, and writes
raw samples plus p50/p95 to `evidence/http_latency.json`. It fails if the port is
already occupied or the server cannot start. No latency value should be claimed
unless that report exists from a successful run.

The measurement includes local HTTP/JSON overhead on one machine. It does not
measure concurrent throughput, remote latency, TLS, a production workload or
real users. `evidence/quality.json` is deterministic for the pinned environment;
latency and test timing reports are observations and will vary.

The recorded 8 December 2026 run used Python 3.12.14 on macOS ARM64:

| Version | Measured requests | Batch | p50 | p95 |
|---|---:|---:|---:|---:|
| v1 | 100 | 1 | 0.624 ms | 0.771 ms |
| v2 | 100 | 1 | 0.625 ms | 0.729 ms |

There were 20 additional warmup requests. Raw samples and the precise
environment are retained in `evidence/http_latency.json`; these are local
observations, not a service-level objective or throughput result.

The runner also retrieves the HTML, JavaScript and CSS over real HTTP and
requires exact release bytes, matching Content-Length, expected MIME types and
security headers. An earlier 91-test snapshot missed a real file-streaming bug:
the request middleware incorrectly treated request-body EOF as a client
disconnect and cancelled file delivery. It now forwards subsequent receives to
the server. A deterministic ASGI regression and the actual-network asset checks
cover that failure; the earlier benchmark is superseded by the current report.

## Architecture and trade-offs

```text
synthetic generator -> scikit-learn training -> immutable JSON + SHA manifest
                                                 |
                       strict input -> shared logistic inference engine
                                           /                  \
                              FastAPI + web demo         MCP stdio tools
```

JSON coefficients make this small linear model inspectable and avoid native
object deserialization. The trade-off is a deliberately narrow model format:
arbitrary estimators, feature pipelines and uploaded artifacts are unsupported.
Both fixed versions load at startup; there is no mutable default, model registry
service, hot reload or remote download. Explicit versions make request replay and
rollback to a known release straightforward without claiming a production
rollout system.

The manifest detects accidental or unapproved artifact drift. It is not a
signature, does not prove who trained a model, and cannot stop an attacker who
can rewrite both artifact and manifest. Local filesystem permissions and code
review remain part of the trust boundary.

The API uses strict schemas, body/batch limits, loopback Host and same-Origin
checks, a local in-memory 600-request/minute budget and browser security headers.
The static demo uses fixed same-origin endpoints, no external assets and safe
text rendering. HTTP access logging is disabled; MCP audit output includes only
tool name and outcome, never input records. The rate budget is per process and
is not a distributed abuse-control system.

## Interview walkthrough

1. Explain the generator's assumptions and why synthetic quality is not external
   validation. Show the train/held-out disjointness and constant baseline.
2. Walk through standardization, the stable sigmoid and parity with scikit-learn.
3. Change a coefficient in a temporary artifact copy and demonstrate fail-closed
   loading; explain why SHA-256 is not publisher authentication.
4. Show an invalid batch, a spoofed Host/Origin and a normal prediction. Describe
   what loopback controls do and do not protect.
5. Run the real MCP test and explain why a model tool is not itself an LLM agent.
6. Compare both versions, including the metrics where v2 did not improve.
7. Discuss what a production design would require: real validation data,
   authentication and authorization, TLS, signed releases, deployment isolation,
   monitoring, drift checks and a controlled release process. These are future
   work, not implemented features.

## Attribution

Built with the official [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk),
[FastAPI](https://fastapi.tiangolo.com/), [Pydantic](https://docs.pydantic.dev/),
[scikit-learn](https://scikit-learn.org/) and [uvicorn](https://www.uvicorn.org/).
Dependency licenses remain with their respective owners. Project code and the
synthetic generator are released under the MIT license in `LICENSE`.

See `SECURITY.md` for the trust boundary, mitigations and remaining limitations.
