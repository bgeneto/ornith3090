#!/usr/bin/env python3
"""Single-worker vLLM level-1 idle lifecycle proxy. No CUDA context in proxy."""
from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum

import anyio
import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

log = logging.getLogger('vllm-idle-proxy')
EXEMPT = {'/health', '/ping', '/version', '/load', '/metrics', '/is_sleeping',
          '/docs', '/redoc', '/openapi.json', '/idle/status', '/idle/live'}
BLOCKED = {'/sleep', '/wake_up', '/collective_rpc', '/pause', '/resume',
           '/release_kv_cache', '/reload_weights', '/reset_prefix_cache',
           '/reset_mm_cache', '/reset_encoder_cache'}
HOP = {'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
       'te', 'trailer', 'trailers', 'transfer-encoding', 'upgrade', 'host', 'content-length'}


def _norm_path(path):
    return path.rstrip('/') or '/'


def is_exempt(method, path):
    path = _norm_path(path)
    return path in EXEMPT or (method in ('GET', 'HEAD') and path == '/v1/models')


def is_blocked(path):
    path = _norm_path(path)
    return any(path == p or path.startswith(p + '/') for p in BLOCKED)


def _headers(headers):
    connection = {x.strip().lower() for x in headers.get('connection', '').split(',')}
    return {k: v for k, v in headers.items() if k.lower() not in HOP | connection}


class State(str, Enum):
    STARTING = 'starting'
    AWAKE = 'awake'
    SLEEPING_DOWN = 'sleeping_down'
    ASLEEP = 'asleep'
    WAKING_UP = 'waking_up'
    UNKNOWN = 'unknown'
    FAILED = 'failed'


class Unavailable(Exception):
    pass


class MemoryUnavailable(Unavailable):
    pass


@dataclass
class Config:
    upstream: str
    bind_host: str = '0.0.0.0'
    bind_port: int = 8000
    idle_timeout: float = 90
    poll_seconds: float = 15
    sleep_level: int = 1
    api_key: str | None = None
    sleep_http_timeout: float = 300
    wake_http_timeout: float = 180
    connect_timeout: float = 5
    wake_retries: int = 2  # additional read-only status attempts, never mutation replay
    retry_backoff: float = 3
    startup_timeout: float = 900
    auto_recovery: bool = True
    failure_threshold: int = 3
    recovery_cooldown: float = 60
    first_byte_timeout: float = 300
    stream_stall_timeout: float = 180
    vram_check: bool = False  # from_env enables by default; explicit in CPU tests
    vram_margin_mib: int = 512
    vram_required_mib: int = 0  # explicit floor on the bytes to restore, before margin
    nvml_device: str = ''
    nvml_timeout: float = 5

    def __post_init__(self):
        if self.sleep_level != 1:
            raise ValueError('Only SLEEP_LEVEL=1 is safe for idle wake; use 0 to disable')
        for name in ('idle_timeout', 'poll_seconds', 'sleep_http_timeout', 'wake_http_timeout',
                     'connect_timeout', 'startup_timeout', 'first_byte_timeout',
                     'stream_stall_timeout', 'nvml_timeout'):
            if not 0 < getattr(self, name) < float('inf'):
                raise ValueError(f'{name} must be finite and positive')
        for name in ('retry_backoff', 'recovery_cooldown', 'wake_retries',
                     'vram_margin_mib', 'vram_required_mib'):
            if not 0 <= getattr(self, name) < float('inf'):
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.failure_threshold < 1:
            raise ValueError('failure_threshold must be positive')

    @classmethod
    def from_env(cls):
        def f(k, default): return float(os.getenv(k, str(default)))
        def i(k, default): return int(os.getenv(k, str(default)))
        def b(k, default):
            value = os.getenv(k, str(int(default))).lower()
            if value not in ('0', '1', 'true', 'false', 'yes', 'no'):
                raise ValueError(f'{k}: expected boolean')
            return value in ('1', 'true', 'yes')
        port = i('VLLM_IDLE_BIND_PORT', os.getenv('PORT', '8000'))
        engine = i('VLLM_ENGINE_PORT', port + 1)
        return cls(
            upstream=os.getenv('VLLM_IDLE_UPSTREAM', f'http://127.0.0.1:{engine}').rstrip('/'),
            bind_host=os.getenv('VLLM_IDLE_BIND_HOST', os.getenv('HOST', '0.0.0.0')),
            bind_port=port, api_key=os.getenv('VLLM_API_KEY') or None,
            sleep_level=i('SLEEP_LEVEL', os.getenv('VLLM_SLEEP_LEVEL', '1')),
            idle_timeout=f('VLLM_IDLE_TIMEOUT', 90), poll_seconds=f('VLLM_IDLE_POLL_SECONDS', 15),
            sleep_http_timeout=f('VLLM_IDLE_SLEEP_TIMEOUT', 300),
            wake_http_timeout=f('VLLM_IDLE_WAKE_TIMEOUT', 180),
            connect_timeout=f('VLLM_IDLE_HTTP_TIMEOUT', 5),
            wake_retries=i('VLLM_IDLE_WAKE_RETRIES', 2), retry_backoff=f('VLLM_IDLE_RETRY_BACKOFF', 3),
            startup_timeout=f('VLLM_IDLE_STARTUP_TIMEOUT', 900),
            auto_recovery=b('VLLM_IDLE_AUTO_RECOVERY', True),
            failure_threshold=i('VLLM_IDLE_FAILURE_THRESHOLD', 3),
            recovery_cooldown=f('VLLM_IDLE_RECOVERY_COOLDOWN', 60),
            first_byte_timeout=f('VLLM_IDLE_FIRST_BYTE_TIMEOUT', 300),
            stream_stall_timeout=f('VLLM_IDLE_STREAM_STALL_TIMEOUT', 180),
            vram_check=b('VLLM_IDLE_VRAM_CHECK', True),
            vram_margin_mib=i('VLLM_IDLE_VRAM_MARGIN_MIB', 512),
            vram_required_mib=i('VLLM_IDLE_VRAM_REQUIRED_MIB', 0),
            nvml_device=os.getenv('VLLM_IDLE_NVML_DEVICE', '') or next((v for v in (os.getenv('CUDA_VISIBLE_DEVICES', ''), os.getenv('NVIDIA_VISIBLE_DEVICES', '')) if v.startswith('GPU-') and ',' not in v), ''),
            nvml_timeout=f('VLLM_IDLE_NVML_TIMEOUT', 5),
        )


def nvml_free_mib(device=''):
    """Resolve an explicit UUID, or the only accessible device. Never guess host index."""
    import pynvml as n
    n.nvmlInit()
    try:
        if device:
            if not device.startswith('GPU-'):
                raise ValueError('VLLM_IDLE_NVML_DEVICE must be a GPU UUID')
            handle = n.nvmlDeviceGetHandleByUUID(device)
        else:
            candidates = []
            for index in range(n.nvmlDeviceGetCount()):
                try:
                    h = n.nvmlDeviceGetHandleByIndex(index)
                    n.nvmlDeviceGetMemoryInfo(h)
                    candidates.append(h)
                except n.NVMLError:
                    continue
            if len(candidates) != 1:
                raise RuntimeError('set VLLM_IDLE_NVML_DEVICE to the serving GPU UUID')
            handle = candidates[0]
        return n.nvmlDeviceGetMemoryInfo(handle).free // (1024 * 1024)
    finally:
        n.nvmlShutdown()


class Admission:
    """Pure ASGI lease: includes response body, disconnect and all exception paths."""
    def __init__(self, app, proxy):
        self.app, self.proxy = app, proxy

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        p = self.proxy
        method, path = scope['method'], scope['path']
        if is_blocked(path) or is_exempt(method, path):
            return await self.app(scope, receive, send)
        if p.config.api_key:
            auth = dict(scope.get('headers', [])).get(b'authorization', b'')
            if not hmac.compare_digest(auth, ('Bearer ' + p.config.api_key).encode()):
                return await JSONResponse({'error': 'Unauthorized'}, status_code=401)(scope, receive, send)
        # No await between registration and transition task lookup. Idle loop rechecks under lock.
        p.inflight += 1
        p.last_activity = time.monotonic()
        try:
            try:
                await p.ensure_awake()
            except Unavailable as exc:
                return await p.unavailable(exc)(scope, receive, send)
            return await self.app(scope, receive, send)
        finally:
            p.inflight -= 1
            p.last_activity = time.monotonic()


class UpstreamResponse(StreamingResponse):
    def __init__(self, upstream, *args, **kwargs):
        self.upstream = upstream
        super().__init__(*args, **kwargs)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Starlette may cancel the streaming task via an AnyIO cancel scope.
            with anyio.CancelScope(shield=True):
                await self.upstream.aclose()


class IdleProxy:
    def __init__(self, config, *, memory_reader=None, fatal_callback=None):
        self.config = config
        self.transition_lock = asyncio.Lock()
        self.wake_lock = self.transition_lock  # old internal name
        self.wake_task = None
        self.state = State.STARTING
        self.inflight = 0
        self.last_activity = time.monotonic()
        self.started_at = self.last_activity
        self.engine_ready = False
        self._stopped = False
        self.client = None
        self.control = None
        self.memory_reader = memory_reader or (lambda: nvml_free_mib(config.nvml_device))
        self.memory_task = None
        self.fatal_callback = fatal_callback
        self.fatal_sent = False
        self.released_mib = None
        self.last_free_mib = None
        self.control_failures = 0
        self.inference_failures = 0
        self.sleep_count = 0
        self.wake_count = 0
        self.memory_denials = 0
        self.failure_reason = None
        self.quarantined = False
        self.failed_at = None
        self.next_sleep_attempt = 0.0
        self.app = self._build_app()

    def _auth_headers(self):
        return {'Authorization': 'Bearer ' + self.config.api_key} if self.config.api_key else {}

    def _set_state(self, state):
        if state != self.state:
            log.info('lifecycle %s -> %s inflight=%d', self.state.value, state.value, self.inflight)
            self.state = state

    def mark_ready(self):
        if not self.engine_ready:
            self.engine_ready = True
            self.last_activity = time.monotonic()
            log.info('engine ready; idle timer starts (%ss)', self.config.idle_timeout)

    async def startup(self):
        c = self.config
        self.started_at = self.last_activity = time.monotonic()
        self.client = httpx.AsyncClient(base_url=c.upstream, trust_env=False,
            timeout=httpx.Timeout(connect=c.connect_timeout, read=max(c.first_byte_timeout, c.stream_stall_timeout), write=60, pool=5),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=32))
        self.control = httpx.AsyncClient(base_url=c.upstream, trust_env=False,
            timeout=c.connect_timeout, limits=httpx.Limits(max_connections=10, max_keepalive_connections=4))

    async def shutdown(self):
        self._stopped = True
        if self.wake_task and not self.wake_task.done():
            self.wake_task.cancel()
            await asyncio.gather(self.wake_task, return_exceptions=True)
        for client in (self.client, self.control):
            if client is not None:
                await client.aclose()

    async def _control_call(self, method, path, timeout=None, **kwargs):
        timeout = self.config.connect_timeout if timeout is None else timeout
        async with asyncio.timeout(timeout):
            response = await self.control.request(method, path, headers=self._auth_headers(), timeout=timeout, **kwargs)
            response.raise_for_status()
            return response

    async def is_sleeping(self):
        # Strict schema, no coercion and no fail-open.
        r = await self._control_call('GET', '/is_sleeping')
        value = r.json().get('is_sleeping')
        if type(value) is not bool:
            raise ValueError('invalid /is_sleeping response')
        return value

    async def _probe(self):
        asleep = await self.is_sleeping()
        if not asleep:
            await self._control_call('GET', '/health')
        if self.quarantined:
            raise Unavailable("engine quarantined")
        self.mark_ready()
        self.control_failures = 0
        self._set_state(State.ASLEEP if asleep else State.AWAKE)
        return asleep

    def _fail(self, reason, *, quarantine=False):
        self.failure_reason = str(reason)
        if quarantine or not self.quarantined:
            self.quarantined |= quarantine
            self._set_state(State.FAILED if self.quarantined else State.UNKNOWN)
        if self.quarantined and self.failed_at is None:
            self.failed_at = time.monotonic()
        log.error('lifecycle failure quarantine=%s: %s', self.quarantined, reason)

    def _control_failure(self, exc):
        self.control_failures += 1
        fatal = ((self.engine_ready and self.control_failures >= self.config.failure_threshold)
                 or (not self.engine_ready and time.monotonic() - self.started_at >= self.config.startup_timeout))
        self._fail(exc, quarantine=fatal)

    async def _free_mib(self):
        # Keep at most one outstanding native call; timeout must not spawn unbounded threads.
        if self.memory_task is None or self.memory_task.done():
            self.memory_task = asyncio.create_task(asyncio.to_thread(self.memory_reader))
            self.memory_task.add_done_callback(self._consume_task)
        try:
            value = await asyncio.wait_for(asyncio.shield(self.memory_task), self.config.nvml_timeout)
            if not isinstance(value, int) or value < 0:
                raise ValueError('invalid NVML free memory')
            self.last_free_mib = value
            return value
        except Exception as exc:
            raise MemoryUnavailable(f'NVML unavailable: {exc}') from exc

    @staticmethod
    def _consume_task(task):
        if not task.cancelled():
            task.exception()

    async def _admit_memory(self):
        if not self.config.vram_check:
            return
        free = await self._free_mib()
        measured = self.released_mib
        explicit = self.config.vram_required_mib
        if measured is None and explicit == 0:
            raise MemoryUnavailable('unknown restoration size; set VLLM_IDLE_VRAM_REQUIRED_MIB')
        required = max(measured or 0, explicit) + self.config.vram_margin_mib
        if free < required:
            self.memory_denials += 1
            raise MemoryUnavailable(f'VRAM admission: free={free} MiB, required={required} MiB')
        log.info('VRAM admission free=%d required=%d MiB', free, required)

    async def ensure_awake(self, force=False):
        if self.quarantined:
            raise Unavailable('engine quarantined; recovery pending or disabled')
        if not force and self.state == State.AWAKE and not self.transition_lock.locked():
            return
        if self.wake_task is None or self.wake_task.done():
            self.wake_task = asyncio.create_task(self._wake(), name='idle-wake-single-flight')
            self.wake_task.add_done_callback(self._consume_task)
        await asyncio.shield(self.wake_task)

    async def _wake(self):
        async with self.transition_lock:
            if self.quarantined:
                raise Unavailable('engine quarantined')
            for attempt in range(self.config.wake_retries + 1):
                try:
                    asleep = await self._probe()
                    break
                except Exception as exc:
                    self._control_failure(exc)
                    if self.quarantined or attempt == self.config.wake_retries:
                        raise Unavailable('cannot establish upstream state') from exc
                    await asyncio.sleep(self.config.retry_backoff)
            if not asleep:
                return
            try:
                await self._admit_memory()
            except MemoryUnavailable as exc:
                log.warning('%s', exc)
                raise
            self._set_state(State.WAKING_UP)
            start = time.monotonic()
            try:
                async with asyncio.timeout(self.config.wake_http_timeout):
                    await self._control_call('POST', '/wake_up', self.config.wake_http_timeout)
                    while await self.is_sleeping():
                        await asyncio.sleep(0.1)
                    await self._control_call('GET', '/health')
            except Exception as exc:
                # A lost response is ambiguous: the RPC may still be mutating allocator state.
                # Never issue a second sleep/wake against this engine generation.
                self._fail(f'wake outcome uncertain: {exc!r}', quarantine=True)
                raise Unavailable('wake-up failed; engine quarantined') from exc
            self.wake_count += 1
            self.control_failures = 0
            self._set_state(State.AWAKE)
            log.info('wake complete duration=%.3fs', time.monotonic() - start)

    async def _maybe_sleep(self):
        if self.quarantined or self.inflight or time.monotonic() < self.next_sleep_attempt:
            return
        async with self.transition_lock:
            if self.quarantined or self.inflight:
                return
            if time.monotonic() - self.last_activity < self.config.idle_timeout:
                return
            try:
                if await self._probe():
                    return
            except Exception as exc:
                self._control_failure(exc)
                return
            if not self.engine_ready or self.inflight or time.monotonic() - self.last_activity < self.config.idle_timeout:
                return
            before = None
            if self.config.vram_check:
                try:
                    before = await self._free_mib()
                except MemoryUnavailable as exc:
                    log.warning('skip sleep: %s', exc)
                    self.next_sleep_attempt = time.monotonic() + self.config.retry_backoff
                    return
            # Admission can have occurred while awaiting NVML/status.
            if self.inflight or time.monotonic() - self.last_activity < self.config.idle_timeout:
                return
            self._set_state(State.SLEEPING_DOWN)
            start = time.monotonic()
            try:
                async with asyncio.timeout(self.config.sleep_http_timeout):
                    await self._control_call('POST', '/sleep', self.config.sleep_http_timeout,
                                             params={'level': 1, 'mode': 'wait'})
                    while not await self.is_sleeping():
                        await asyncio.sleep(0.1)
            except Exception as exc:
                self._fail(f'sleep outcome uncertain: {exc!r}', quarantine=True)
                return
            self.sleep_count += 1
            if before is not None:
                try:
                    after = await self._free_mib()
                    delta = max(0, after - before)
                    # High-water estimate avoids shrinking admission requirement across cycles.
                    self.released_mib = max(self.released_mib or 0, delta) if delta else self.released_mib
                    log.info('sleep VRAM before=%d after=%d released=%s MiB', before, after, self.released_mib)
                except MemoryUnavailable as exc:
                    log.warning('sleep completed but VRAM measurement failed: %s', exc)
            self._set_state(State.ASLEEP)
            log.info('sleep complete duration=%.3fs', time.monotonic() - start)

    async def idle_loop(self):
        while not self._stopped:
            await asyncio.sleep(self.config.poll_seconds)
            if self.quarantined:
                # A real fault must drain requests before process exit. Never restart for low VRAM.
                if (self.config.auto_recovery and not self.inflight and not self.fatal_sent
                        and time.monotonic() - self.failed_at >= self.config.recovery_cooldown):
                    self.fatal_sent = True
                    log.critical('requesting supervised restart: %s', self.failure_reason)
                    if self.fatal_callback:
                        self.fatal_callback()
                continue
            if self.transition_lock.locked() or (self.inflight and self.state == State.AWAKE):
                continue
            try:
                async with self.transition_lock:
                    if not self.quarantined:
                        await self._probe()
            except Exception as exc:
                self._control_failure(exc)
                continue
            try:
                await self._maybe_sleep()
            except Exception as exc:
                self._fail(f"idle loop failure: {exc!r}", quarantine=True)

    def unavailable(self, exc):
        return JSONResponse({'error': {'message': str(exc), 'type': 'service_unavailable'}},
                            status_code=503, headers={'Retry-After': str(max(1, int(self.config.retry_backoff)))})

    async def handle_health(self, request):
        # Do not wake. Avoid asking vLLM for health while it is mutating its allocator.
        if self.quarantined or not self.engine_ready:
            if self.quarantined:
                return Response(status_code=503)
            if self.transition_lock.locked():
                return Response(status_code=503)
        if self.state in (State.SLEEPING_DOWN, State.WAKING_UP) and not self.quarantined:
            return Response(status_code=200 if self.engine_ready else 503)
        try:
            asleep = await self.is_sleeping()
            if not asleep:
                await self._control_call('GET', '/health')
            self.mark_ready()
            return Response(status_code=200)
        except Exception:
            return Response(status_code=503)

    async def handle_proxy(self, request):
        path = _norm_path(request.url.path)
        if is_blocked(path):
            return JSONResponse({'error': 'not found'}, status_code=404)
        if path == '/health':
            return await self.handle_health(request)
        if path == '/idle/live':
            return Response(status_code=200)
        if path == '/idle/status':
            if self.config.api_key and not hmac.compare_digest(request.headers.get('authorization', '').encode(), ('Bearer ' + self.config.api_key).encode()):
                return JSONResponse({'error': 'Unauthorized'}, status_code=401)
            return JSONResponse({'state': self.state.value, 'inflight': self.inflight,
                'sleep_count': self.sleep_count, 'wake_count': self.wake_count,
                'control_failures': self.control_failures, 'inference_failures': self.inference_failures,
                'memory_denials': self.memory_denials, 'released_mib': self.released_mib,
                'free_mib_last_sample': self.last_free_mib, 'quarantined': self.quarantined,
                'required_mib': (max(self.released_mib or 0, self.config.vram_required_mib) + self.config.vram_margin_mib) if self.config.vram_check and (self.released_mib or self.config.vram_required_mib) else None,
                'idle_seconds': round(time.monotonic() - self.last_activity, 3),
                'recovery_pending': self.quarantined and self.config.auto_recovery})
        inference = not is_exempt(request.method, path)
        try:
            return await self._forward(request, retry=inference, inference=inference)
        except Unavailable as exc:
            return self.unavailable(exc)
        except (TimeoutError, httpx.TimeoutException, httpx.TransportError) as exc:
            if inference:
                self._inference_failure(exc)
            return JSONResponse({'error': {'message': 'upstream inference unavailable or timed out'}},
                                status_code=504 if isinstance(exc, (TimeoutError, httpx.TimeoutException)) else 502)

    def _inference_failure(self, exc):
        self.inference_failures += 1
        log.warning('upstream inference failure count=%d: %r', self.inference_failures, exc)
        if self.inference_failures >= self.config.failure_threshold:
            self._fail('repeated upstream inference stalls/transport errors', quarantine=True)

    async def _forward(self, request, *, retry, inference):
        body = await request.body()
        url = request.url.path + ('?' + request.url.query if request.url.query else '')
        headers = _headers(request.headers)
        # Prevent transparent upstream compression from confusing explicit 503 parsing.
        headers['accept-encoding'] = 'identity'
        req = self.client.build_request(request.method, url, headers=headers, content=body or None)
        resp = None
        try:
            async with asyncio.timeout(self.config.first_byte_timeout):
                resp = await self.client.send(req, stream=True)
                if resp.status_code == 503:
                    data = await resp.aread()
                    status = resp.status_code
                    out_headers = _headers(resp.headers)
                    out_headers.pop('content-encoding', None)
                    await resp.aclose()
                    resp = None
                    # Retry ONLY explicit model-sleep rejection, never generic 503 or partial output.
                    lower = data.decode('utf-8', 'replace').lower()
                    if retry and ('modelsleepingerror' in lower or 'model is currently in sleep mode' in lower or 'model is sleeping' in lower):
                        # No inference has started according to the explicit rejection.
                        pass
                    else:
                        return Response(data, status_code=status, headers=out_headers)
                else:
                    iterator = resp.aiter_raw().__aiter__()
                    first = await anext(iterator, None)
            if resp is None:
                await self.ensure_awake(force=True)
                return await self._forward(request, retry=False, inference=inference)
            upstream = resp
            status = upstream.status_code
            if inference and status in (500, 502, 504):
                self._inference_failure(f"upstream HTTP {status}")
            if not inference and status == 200 and _norm_path(request.url.path) == "/v1/models":
                self.mark_ready()
            async def chunks():
                try:
                    if first is not None:
                        yield first
                    while True:
                        try:
                            chunk = await asyncio.wait_for(anext(iterator), self.config.stream_stall_timeout)
                        except StopAsyncIteration:
                            break
                        yield chunk
                    if inference and 200 <= status < 300:
                        self.inference_failures = 0
                except (TimeoutError, httpx.TransportError) as exc:
                    if inference:
                        self._inference_failure(exc)
                    # Response headers have already been sent: terminate, never replay.
                    raise
            response = UpstreamResponse(upstream, chunks(), status_code=status, headers=_headers(upstream.headers))
            resp = None  # ownership transferred to ASGI response
            return response
        finally:
            if resp is not None:
                with anyio.CancelScope(shield=True):
                    await resp.aclose()

    def _build_app(self):
        @asynccontextmanager
        async def lifespan(app):
            await self.startup()
            task = asyncio.create_task(self.idle_loop(), name='vllm-idle-loop')
            try:
                yield
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                await self.shutdown()
        methods = ['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS']
        app = Starlette(routes=[Route('/', self.handle_proxy, methods=methods),
                               Route('/{path:path}', self.handle_proxy, methods=methods)], lifespan=lifespan)
        app.add_middleware(Admission, proxy=self)
        app.state.proxy = self
        return app


def create_app(config=None):
    return IdleProxy(config or Config.from_env()).app


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s [vllm-idle-proxy] %(message)s')
    config = Config.from_env()
    # Supervisor sees exit 75 and terminates vLLM; Docker restart policy then takes over.
    proxy = IdleProxy(config, fatal_callback=lambda: os._exit(75))
    uvicorn.run(proxy.app, host=config.bind_host, port=config.bind_port, workers=1,
                log_level='info', access_log=False, timeout_keep_alive=75)


if __name__ == '__main__':
    main()
