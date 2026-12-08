"""Measure actual localhost HTTP latency; never substitute TestClient timings."""

import argparse
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import sys
import time

import httpx

ROOT = Path(__file__).resolve().parent.parent
ROW = {"tenure_months": 12, "monthly_spend": 85.0, "support_tickets": 3,
       "usage_minutes": 1500.0, "contract_monthly": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Use an unprivileged valid port")
    # Fail on an occupied port instead of accidentally timing another service.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    process = subprocess.Popen([sys.executable, "-m", "modelport", "--port", str(args.port)],
                               cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    records = []
    static_assets = []
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=5, trust_env=False) as client:
            for _ in range(100):
                if process.poll() is not None:
                    raise RuntimeError("Benchmark server failed startup")
                try:
                    if client.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.05)
            else:
                raise RuntimeError("Benchmark server not ready")
            # Exercise actual network streaming, not only JSON/TestClient paths.
            # httpx raises on a premature EOF; exact bytes and Content-Length
            # detect silent truncation or an unrelated listener as well.
            for route, filename, content_type in [
                ("/", "index.html", "text/html"),
                ("/static/app.js", "app.js", "javascript"),
                ("/static/style.css", "style.css", "text/css"),
            ]:
                response = client.get(route)
                response.raise_for_status()
                expected = (ROOT / "modelport" / "static" / filename).read_bytes()
                if response.content != expected or int(response.headers.get("content-length", -1)) != len(expected):
                    raise RuntimeError("Static response truncated or differs from release: " + route)
                if content_type not in response.headers.get("content-type", ""):
                    raise RuntimeError("Incorrect static content type: " + route)
                if response.headers.get("x-content-type-options") != "nosniff":
                    raise RuntimeError("Static security headers missing: " + route)
                static_assets.append({"route": route, "bytes": len(response.content),
                    "content_length": int(response.headers["content-length"]),
                    "sha256": hashlib.sha256(response.content).hexdigest(),
                    "exact_release_bytes": True})
            for version in ("v1", "v2"):
                payload = {"model_version": version, "instances": [ROW]}
                for _ in range(10):
                    client.post("/v1/predict", json=payload).raise_for_status()
                samples = []
                for _ in range(100):
                    started = time.perf_counter_ns()
                    response = client.post("/v1/predict", json=payload)
                    response.raise_for_status()
                    result = response.json()
                    if result["model_version"] != version or len(result["predictions"]) != 1:
                        raise RuntimeError("Unexpected service contract")
                    samples.append((time.perf_counter_ns() - started) / 1e6)
                ordered = sorted(samples)
                records.append({"model_version": version, "model_sha256": result["model_sha256"],
                    "requests": len(samples), "warmup_requests": 10, "batch_size": 1,
                    "p50_ms": statistics.median(samples), "p95_ms": ordered[94],
                    "min_ms": min(samples), "max_ms": max(samples), "samples_ms": samples})
        report = {"measured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "transport": "Real HTTP over127.0.0.1; uvicorn subprocess; persistent httpx connection",
            "method": "Sequential single-record requests,100 per version after10 warmups; p95 nearest-rank.",
            "environment": {"python": platform.python_version(), "os": platform.system(),
                "os_release": platform.release(), "machine": platform.machine(),
                "cpu": platform.processor(), "uvicorn": importlib.metadata.version("uvicorn"),
                "httpx": importlib.metadata.version("httpx")},
            "input": ROW, "results": records, "static_assets": static_assets,
            "limitations": ["One local process and one client; not a throughput or concurrency benchmark.",
                "No remote network, TLS, authentication, real users or production workload.",
                "Latency includes HTTP/JSON overhead; measurements vary by machine and load."]}
        (ROOT / "evidence" / "http_latency.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps([{k:v for k,v in item.items() if k != "samples_ms"} for item in records], indent=2))
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


if __name__ == "__main__":
    main()
