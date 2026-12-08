"""Loopback-only inference API with bounded input and a same-origin demo."""

from collections import deque
from pathlib import Path
import re
import time

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .engine import Registry
from .schemas import ModelInfo, PredictRequest, PredictResponse, Version

STATIC = Path(__file__).parent / "static"
MAX_BODY = 32768
HEADERS = {"Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'",
           "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
           "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}


class LocalBoundary:
    def __init__(self, app):
        self.app, self.recent = app, deque()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        host = headers.get(b"host", b"").decode("latin-1")

        async def reject(code, message):
            await JSONResponse({"error": message}, status_code=code, headers=HEADERS)(scope, receive, send)

        if not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host):
            return await reject(400, "Unapproved host")
        origin = headers.get(b"origin")
        if origin is not None and origin.decode("latin-1") != "http://" + host:
            return await reject(403, "Unapproved origin")
        if headers.get(b"sec-fetch-site") == b"cross-site":
            return await reject(403, "Cross-site request blocked")
        now = time.monotonic()
        while self.recent and self.recent[0] < now - 60:
            self.recent.popleft()
        if len(self.recent) >= 600:
            return await reject(429, "Local request budget exceeded")
        self.recent.append(now)
        if scope["method"] == "POST" and headers.get(b"content-type", b"").split(b";")[0].lower() != b"application/json":
            return await reject(415, "Use application/json")
        # Bound the actual streamed body, not only the untrusted Content-Length.
        chunks, total = [], 0
        while True:
            part = await receive()
            if part["type"] == "http.disconnect":
                return
            chunk = part.get("body", b"")
            total += len(chunk)
            if total > MAX_BODY:
                return await reject(413, "Request too large")
            chunks.append(chunk)
            if not part.get("more_body", False):
                break
        body = b"".join(chunks)
        delivered = False

        async def bounded_receive():
            nonlocal delivered
            if delivered:
                # A buffered request body ending is NOT a client disconnect.
                # FileResponse/StreamingResponse may concurrently wait on receive
                # while sending bytes; fabricating disconnect cancels the stream.
                return await receive()
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}

        async def secured_send(message):
            if message["type"] == "http.response.start":
                message["headers"] = message.get("headers", []) + [(k.lower().encode(), v.encode()) for k, v in HEADERS.items()]
            await send(message)

        await self.app(scope, bounded_receive, secured_send)


def create_app() -> FastAPI:
    registry = Registry()  # Fail startup closed if either fixed artifact is invalid.
    app = FastAPI(title="ModelPort", version="0.1.0", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(LocalBoundary)

    @app.exception_handler(RequestValidationError)
    async def invalid(_request, _exc):
        # Avoid echoing raw inputs (including NaN) or internal schema details.
        return JSONResponse({"error": "Input does not match the bounded prediction contract"}, status_code=422)

    @app.get("/health")
    def health():
        return {"status": "ok", "model_versions": ["v1", "v2"], "scope": "local_synthetic_demo"}

    @app.get("/v1/models/{version}", response_model=ModelInfo)
    def model_info(version: Version):
        return registry.info(version)

    @app.post("/v1/predict", response_model=PredictResponse)
    def predict(request: PredictRequest):
        return registry.predict(request)

    @app.get("/")
    def demo():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
