"""ASGI request-body EOF must never be advertised as client disconnection."""

import asyncio

from modelport.api import LocalBoundary


def test_buffered_request_does_not_cancel_a_live_streaming_response():
    async def exercise():
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": b"", "more_body": False})
        sent = []

        async def receive():
            return await incoming.get()

        async def send(message):
            sent.append(message)

        async def streaming_app(scope, inner_receive, inner_send):
            initial = await inner_receive()
            assert initial["type"] == "http.request"
            # Streaming file responders can wait on disconnect concurrently.
            watcher = asyncio.create_task(inner_receive())
            try:
                await asyncio.sleep(0)
                assert not watcher.done(), "Request EOF was incorrectly turned into a disconnect"
                await inner_send({"type": "http.response.start", "status": 200,
                                  "headers": [(b"content-length", b"7")]})
                await inner_send({"type": "http.response.body", "body": b"payload", "more_body": False})
                incoming.put_nowait({"type": "http.disconnect"})
                assert (await watcher)["type"] == "http.disconnect"
            finally:
                if not watcher.done():
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)

        await LocalBoundary(streaming_app)(
            {"type": "http", "method": "GET", "headers": [(b"host", b"127.0.0.1:8765")]},
            receive, send)
        assert b"".join(m.get("body", b"") for m in sent) == b"payload"

    asyncio.run(asyncio.wait_for(exercise(), timeout=2))
