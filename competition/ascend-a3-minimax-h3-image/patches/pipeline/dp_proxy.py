#!/usr/bin/env python3
"""Zero-copy streaming least-in-flight reverse proxy for DP=N single-die vLLM-Omni workers.

Design goals:
- Minimal overhead (<2-5 ms on loopback) via uvloop + aiohttp 4 MiB chunked streaming
  (never buffers 67 MB base64-encoded 4K PNG JSON payloads in proxy RAM).
- True dynamic work-stealing under high concurrency (e.g. CONCURRENCY=5 across 2 dies):
  keeps at most ``max_inflight_per_backend`` (default 2: 1 running on NPU + 1 queued
  for zero-gap PNG-overlap pipelining) per backend while holding excess requests in a
  global FIFO queue and dispatching each to whichever die frees a slot first.
- ``GET /health`` and ``GET /ping`` return 200 ONLY when EVERY backend is 200 OK
  (503 while any worker is still loading), matching competition evaluator readiness probes.
"""

from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from collections import deque

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)

_INFERENCE_PREFIXES = (
    "/v1/images/",
    "/v1/videos",
    "/v1/audio/",
    "/v1/chat/",
    "/v1/completions",
    "/v1/responses",
    "/inference/",
)

_STREAM_CHUNK_BYTES = 4 * 1024 * 1024


class LeastInFlightDispatcher:
    """Global fair FIFO queue dispatching to the backend with fewest in-flight requests."""

    def __init__(self, backends: list[str], max_inflight_per_backend: int) -> None:
        self.backends = backends
        self.n = len(backends)
        self.max_inflight = max(1, int(max_inflight_per_backend))
        self.in_flight = [0] * self.n
        self._rr = 0
        self._waiters: deque[asyncio.Future[int]] = deque()

    def _pick_free_backend(self) -> int | None:
        best_idx: int | None = None
        best_load = self.max_inflight
        for offset in range(self.n):
            idx = (self._rr + offset) % self.n
            load = self.in_flight[idx]
            if load < best_load:
                best_load = load
                best_idx = idx
        if best_idx is not None:
            self._rr = (best_idx + 1) % self.n
        return best_idx

    async def acquire(self) -> int:
        if not self._waiters:
            idx = self._pick_free_backend()
            if idx is not None:
                self.in_flight[idx] += 1
                return idx
        fut: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        self._waiters.append(fut)
        try:
            return await fut
        except BaseException:
            if not fut.done():
                try:
                    self._waiters.remove(fut)
                except ValueError:
                    pass
            elif not fut.cancelled():
                self.release(fut.result())
            raise

    def release(self, idx: int) -> None:
        self.in_flight[idx] -= 1
        while self._waiters:
            waiter = self._waiters.popleft()
            if waiter.done():
                continue
            next_idx = self._pick_free_backend()
            if next_idx is None:
                self._waiters.appendleft(waiter)
                return
            self.in_flight[next_idx] += 1
            waiter.set_result(next_idx)
            return


def _filter_headers(headers) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _HOP_BY_HOP}


def build_app(
    backends: list[str],
    max_inflight_per_backend: int,
    *,
    shadow_warmup: bool = True,
) -> web.Application:
    dispatcher = LeastInFlightDispatcher(backends, max_inflight_per_backend)
    warmup_lock = asyncio.Lock()
    warmed_up = len(backends) <= 1 or not shadow_warmup

    async def on_startup(app: web.Application) -> None:
        connector = TCPConnector(
            limit=max(64, len(backends) * 32),
            limit_per_host=max(32, max_inflight_per_backend * 8),
            ttl_dns_cache=300,
            enable_cleanup_closed=True,
        )
        timeout = ClientTimeout(total=3600, connect=30, sock_read=3600)
        app["session"] = ClientSession(
            connector=connector,
            timeout=timeout,
            auto_decompress=False,
            read_bufsize=_STREAM_CHUNK_BYTES,
        )
        app["health_session"] = ClientSession(
            connector=TCPConnector(limit=max(16, len(backends) * 4)),
            timeout=ClientTimeout(total=3.0, connect=1.0, sock_read=2.0),
        )

    async def on_cleanup(app: web.Application) -> None:
        await app["session"].close()
        await app["health_session"].close()

    async def _check_one(session: ClientSession, base: str, path: str) -> bool:
        try:
            async with session.get(f"{base}{path}") as resp:
                await resp.read()
                return resp.status == 200
        except Exception:
            return False

    async def handle_health(request: web.Request) -> web.Response:
        session: ClientSession = request.app["health_session"]
        path = request.path
        checks = await asyncio.gather(*(_check_one(session, b, path) for b in backends))
        if all(checks):
            return web.Response(status=200, text="OK")
        ready = sum(1 for ok in checks if ok)
        return web.Response(status=503, text=f"Warming up ({ready}/{len(backends)} backends ready)")

    async def _shadow_run(
        idx: int,
        method: str,
        raw_path: str,
        req_headers: dict[str, str],
        body: bytes | None,
    ) -> None:
        session: ClientSession = app["session"]
        target_url = f"{backends[idx]}{raw_path}"
        try:
            async with session.request(
                method=method,
                url=target_url,
                headers=req_headers,
                data=body,
                allow_redirects=False,
            ) as upstream:
                async for _ in upstream.content.iter_chunked(_STREAM_CHUNK_BYTES):
                    pass
            print(f"[dp_proxy] Shadow warmup complete on backend[{idx}] ({backends[idx]})", flush=True)
        except Exception as exc:
            print(f"[dp_proxy] WARNING: shadow warmup failed on backend[{idx}] ({backends[idx]}): {exc}", flush=True)
        finally:
            dispatcher.release(idx)

    async def _forward(
        request: web.Request,
        base: str,
        *,
        body: bytes | None = None,
        shadow_tasks: list[asyncio.Task] | None = None,
    ) -> web.StreamResponse:
        session: ClientSession = request.app["session"]
        target_url = f"{base}{request.raw_path}"
        req_headers = _filter_headers(request.headers)
        if body is None and request.can_read_body:
            body = await request.read()

        async with session.request(
            method=request.method,
            url=target_url,
            headers=req_headers,
            data=body,
            allow_redirects=False,
        ) as upstream:
            resp_headers = _filter_headers(upstream.headers)
            resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
            content_len = upstream.headers.get("Content-Length")
            if content_len is not None and "transfer-encoding" not in {k.lower() for k in upstream.headers}:
                resp.content_length = int(content_len)
            await resp.prepare(request)
            if shadow_tasks:
                pending_chunk: bytes | None = None
                async for chunk in upstream.content.iter_chunked(_STREAM_CHUNK_BYTES):
                    if not chunk:
                        continue
                    if pending_chunk is not None:
                        await resp.write(pending_chunk)
                    pending_chunk = chunk
                await asyncio.gather(*shadow_tasks, return_exceptions=True)
                if pending_chunk is not None:
                    await resp.write(pending_chunk)
            else:
                async for chunk in upstream.content.iter_chunked(_STREAM_CHUNK_BYTES):
                    if chunk:
                        await resp.write(chunk)
            await resp.write_eof()
            return resp

    async def handle_proxy(request: web.Request) -> web.StreamResponse:
        nonlocal warmed_up
        if request.path in ("/health", "/ping") and request.method in ("GET", "HEAD"):
            return await handle_health(request)

        is_inference = request.method == "POST" and request.path.startswith(_INFERENCE_PREFIXES)
        if is_inference:
            do_shadow = False
            if not warmed_up:
                async with warmup_lock:
                    if not warmed_up:
                        warmed_up = True
                        do_shadow = True
                        # Reserve all backends atomically under lock so no concurrent
                        # request can race onto a cold backend before shadow warmup finishes.
                        for i in range(len(backends)):
                            dispatcher.in_flight[i] += 1

            if do_shadow:
                try:
                    body = await request.read() if request.can_read_body else None
                except BaseException:
                    for i in range(len(backends)):
                        dispatcher.release(i)
                    raise
                req_headers = _filter_headers(request.headers)
                shadow_tasks = [
                    asyncio.create_task(_shadow_run(i, request.method, request.raw_path, req_headers, body))
                    for i in range(1, len(backends))
                ]
                try:
                    return await _forward(request, backends[0], body=body, shadow_tasks=shadow_tasks)
                finally:
                    dispatcher.release(0)

            idx = await dispatcher.acquire()
            try:
                return await _forward(request, backends[idx])
            finally:
                dispatcher.release(idx)

        # Metadata / read-only routes (/v1/models, /version, /docs, etc.): try backends in order.
        last_exc: Exception | None = None
        for base in backends:
            try:
                return await _forward(request, base)
            except Exception as exc:
                last_exc = exc
        raise web.HTTPBadGateway(text=f"All backends unreachable: {last_exc}")

    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle_proxy)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Least-in-flight streaming reverse proxy for DP vLLM-Omni workers.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--backends", required=True, help="Comma-separated backend base URLs")
    parser.add_argument("--max-inflight-per-backend", type=int, default=1)
    parser.add_argument(
        "--shadow-warmup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fan out first inference request in parallel to warm all backends simultaneously (default: True)",
    )
    args = parser.parse_args()

    backends = [b.strip().rstrip("/") for b in args.backends.split(",") if b.strip()]
    if not backends:
        raise SystemExit("ERROR: --backends must contain at least one URL")

    try:
        import uvloop

        uvloop.install()
    except Exception:
        pass

    app = build_app(backends, args.max_inflight_per_backend, shadow_warmup=args.shadow_warmup)

    async def _serve() -> None:
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, args.host, args.port, reuse_address=True, backlog=256)
        await site.start()
        print(
            f"[dp_proxy] Listening on http://{args.host}:{args.port} -> {backends} "
            f"(max_inflight_per_backend={args.max_inflight_per_backend}, shadow_warmup={args.shadow_warmup})",
            flush=True,
        )
        stop_evt = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_evt.set)
            except NotImplementedError:
                pass
        await stop_evt.wait()
        await runner.cleanup()

    try:
        asyncio.run(_serve())
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
