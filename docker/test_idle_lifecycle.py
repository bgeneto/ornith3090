#!/usr/bin/env python3
"""CPU-only lifecycle fault injection tests using an ASGI fake engine."""
import asyncio
import importlib.util
import sys
import unittest
from pathlib import Path

import httpx
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

spec = importlib.util.spec_from_file_location('idle_lifecycle', Path(__file__).with_name('vllm-idle-proxy.py'))
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


class Engine:
    def __init__(self):
        self.asleep = False
        self.sleep_calls = self.wake_calls = self.chat_calls = 0
        self.status_code = 200
        self.wake_status = 200
        self.sleep_status = 200
        self.sleep_enter = asyncio.Event()
        self.sleep_release = asyncio.Event(); self.sleep_release.set()
        self.wake_enter = asyncio.Event()
        self.wake_release = asyncio.Event(); self.wake_release.set()
        self.chat_enter = asyncio.Event()
        self.chat_release = asyncio.Event(); self.chat_release.set()
        self.free = 2000
        self.status_payload = None
        self.chat_status = 200
        self.chat_message = 'generic overload'

    async def status(self, r):
        return JSONResponse(self.status_payload if self.status_payload is not None else {'is_sleeping': self.asleep}, status_code=self.status_code)

    async def health(self, r):
        return Response(status_code=503 if self.asleep else 200)

    async def sleep(self, r):
        self.sleep_calls += 1; self.sleep_enter.set()
        await self.sleep_release.wait()
        if self.sleep_status == 200:
            self.asleep = True; self.free += 9000
        return Response(status_code=self.sleep_status)

    async def wake(self, r):
        self.wake_calls += 1; self.wake_enter.set()
        await self.wake_release.wait()
        if self.wake_status == 200:
            self.asleep = False; self.free -= 9000
        return Response(status_code=self.wake_status)

    async def chat(self, r):
        self.chat_calls += 1; self.chat_enter.set()
        if self.asleep:
            return JSONResponse({'error': 'Model is currently in sleep mode'}, status_code=503)
        if self.chat_status != 200:
            return JSONResponse({'error': self.chat_message}, status_code=self.chat_status)
        await self.chat_release.wait()
        return Response(b'OK')

    async def models(self, r):
        return JSONResponse({'data': [{'id': 'ornith'}]})

    def app(self):
        return Starlette(routes=[Route('/is_sleeping', self.status), Route('/health', self.health),
            Route('/sleep', self.sleep, methods=['POST']), Route('/wake_up', self.wake, methods=['POST']),
            Route('/v1/chat/completions', self.chat, methods=['POST']), Route('/v1/models', self.models)])


class Lifecycle(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.e = Engine(); self.fatal = 0
        self.p = m.IdleProxy(m.Config(upstream='http://fake', idle_timeout=.03, poll_seconds=.01,
            sleep_http_timeout=.15, wake_http_timeout=.15, connect_timeout=.05, wake_retries=1,
            retry_backoff=.01, startup_timeout=.1, recovery_cooldown=0, first_byte_timeout=.08,
            stream_stall_timeout=.05, failure_threshold=2, vram_check=True, vram_margin_mib=100),
            memory_reader=lambda: self.e.free, fatal_callback=self.on_fatal)
        await self.p.startup()
        for old in (self.p.client, self.p.control): await old.aclose()
        transport = httpx.ASGITransport(app=self.e.app())
        self.p.client = httpx.AsyncClient(transport=transport, base_url='http://fake')
        self.p.control = httpx.AsyncClient(transport=transport, base_url='http://fake')
        self.c = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.p.app), base_url='http://proxy')

    def on_fatal(self): self.fatal += 1

    async def asyncTearDown(self):
        self.e.sleep_release.set(); self.e.wake_release.set(); self.e.chat_release.set()
        await self.c.aclose(); await self.p.shutdown()

    async def chat(self): return await self.c.post('/v1/chat/completions', json={})

    async def sleep(self):
        self.p.last_activity -= 1
        # In production the startup/idle watchdog has already established readiness.
        self.p.mark_ready(); self.p.last_activity -= 1
        await self.p._maybe_sleep()

    async def test_sleep_wake_and_memory(self):
        await self.sleep()
        self.assertEqual(self.p.state, m.State.ASLEEP)
        self.assertEqual(self.p.released_mib, 9000)
        self.assertEqual((await self.chat()).status_code, 200)
        self.assertEqual(self.e.wake_calls, 1)
        self.assertEqual(self.p.inflight, 0)

    async def test_50_concurrent_single_flight(self):
        await self.sleep(); self.e.wake_release.clear()
        tasks = [asyncio.create_task(self.chat()) for _ in range(50)]
        await self.e.wake_enter.wait(); await asyncio.sleep(.01)
        self.assertEqual(self.e.wake_calls, 1)
        self.e.wake_release.set()
        self.assertEqual([r.status_code for r in await asyncio.gather(*tasks)], [200]*50)
        self.assertEqual(self.e.wake_calls, 1); self.assertEqual(self.p.inflight, 0)

    async def test_request_during_sleep(self):
        self.e.sleep_release.clear()
        t = asyncio.create_task(self.sleep()); await self.e.sleep_enter.wait()
        chat = asyncio.create_task(self.chat()); await asyncio.sleep(.01)
        self.assertEqual(self.e.chat_calls, 0)
        self.e.sleep_release.set(); await t
        self.assertEqual((await chat).status_code, 200); self.assertEqual(self.e.wake_calls, 1)

    async def test_cancel_waiter_preserves_wake(self):
        await self.sleep(); self.e.wake_release.clear()
        first = asyncio.create_task(self.chat()); await self.e.wake_enter.wait()
        first.cancel(); await asyncio.gather(first, return_exceptions=True)
        second = asyncio.create_task(self.chat()); self.e.wake_release.set()
        self.assertEqual((await second).status_code, 200)
        self.assertEqual(self.e.wake_calls, 1); self.assertEqual(self.p.inflight, 0)

    async def test_status_http_error_fails_closed(self):
        self.e.status_code = 500
        self.assertEqual((await self.chat()).status_code, 503)
        self.assertEqual(self.e.chat_calls, 0)
        self.assertNotEqual(self.p.state, m.State.AWAKE)

    async def test_invalid_status_fails_closed(self):
        self.e.status_payload = {'is_sleeping': 'false'}
        self.assertEqual((await self.chat()).status_code, 503)
        self.assertEqual(self.e.chat_calls, 0)

    async def test_wake_500_quarantine_and_watchdog(self):
        await self.sleep(); self.e.wake_status = 500
        self.assertEqual((await self.chat()).status_code, 503)
        self.assertTrue(self.p.quarantined)
        self.assertEqual((await self.chat()).status_code, 503)
        self.assertEqual(self.e.wake_calls, 1)
        t = asyncio.create_task(self.p.idle_loop()); await asyncio.sleep(.04)
        t.cancel(); await asyncio.gather(t, return_exceptions=True)
        self.assertEqual(self.fatal, 1)

    async def test_wake_timeout_no_replay(self):
        await self.sleep(); self.e.wake_release.clear()
        self.assertEqual((await self.chat()).status_code, 503)
        self.assertTrue(self.p.quarantined); self.assertEqual(self.e.wake_calls, 1)

    async def test_sleep_timeout_no_overlapping_wake(self):
        self.e.sleep_release.clear(); await self.sleep()
        self.assertTrue(self.p.quarantined)
        self.assertEqual((await self.chat()).status_code, 503)
        self.assertEqual(self.e.wake_calls, 0)

    async def test_low_vram_no_restart_then_recovers(self):
        await self.sleep(); self.e.free = 8000
        self.assertEqual((await self.chat()).status_code, 503)
        self.assertFalse(self.p.quarantined); self.assertEqual(self.e.wake_calls, 0)
        self.assertEqual(self.p.memory_denials, 1)
        self.e.free = 11000
        self.assertEqual((await self.chat()).status_code, 200)

    async def test_nvml_failure_before_sleep(self):
        def bad(): raise RuntimeError('NVML unavailable')
        self.p.memory_reader = bad
        await self.sleep()
        self.assertEqual(self.e.sleep_calls, 0)
        self.assertFalse(self.p.quarantined)

    async def test_generic_503_not_replayed(self):
        self.e.chat_status = 503
        self.assertEqual((await self.chat()).status_code, 503)
        self.assertEqual(self.e.chat_calls, 1)

    async def test_stale_awake_explicit_sleep_retry(self):
        await self.sleep(); self.p.state = m.State.AWAKE
        self.assertEqual((await self.chat()).status_code, 200)
        self.assertEqual(self.e.chat_calls, 2); self.assertEqual(self.e.wake_calls, 1)

    async def test_first_byte_stall_then_quarantine(self):
        self.e.chat_release.clear()
        self.assertEqual((await self.chat()).status_code, 504)
        self.assertEqual((await self.chat()).status_code, 504)
        self.assertTrue(self.p.quarantined)
        self.assertEqual(self.p.inflight, 0)

    async def test_no_sleep_during_asgi_response(self):
        # Fake upstream ASGITransport buffers response bodies; stall the *downstream* send
        # after headers instead to prove the lease covers the actual response lifecycle.
        entered = asyncio.Event(); release = asyncio.Event()
        async def send(msg):
            if msg['type'] == 'http.response.body' and msg.get('body'):
                entered.set(); await release.wait()
        received = False
        async def receive():
            nonlocal received
            if not received:
                received = True; return {'type':'http.request', 'body':b'{}', 'more_body':False}
            await asyncio.Future()
        scope = {'type':'http','asgi':{'version':'3.0','spec_version':'2.4'},'http_version':'1.1',
            'method':'POST','scheme':'http','path':'/v1/chat/completions','raw_path':b'/v1/chat/completions',
            'query_string':b'', 'root_path':'','headers':[], 'client':('127.0.0.1',1),'server':('proxy',80)}
        task = asyncio.create_task(self.p.app(scope, receive, send)); await entered.wait()
        try:
            self.p.last_activity -= 1; await self.p._maybe_sleep()
            self.assertEqual(self.e.sleep_calls, 0); self.assertEqual(self.p.inflight, 1)
        finally:
            release.set(); await task
        self.assertEqual(self.p.inflight, 0)

    async def test_stream_stall_releases_lease(self):
        class Stall(httpx.AsyncByteStream):
            closed = False
            async def __aiter__(self):
                yield b'data: first\n\n'
                await asyncio.Future()
            async def aclose(self): self.closed = True
        stream = Stall()
        await self.p.client.aclose()
        self.p.client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda r: httpx.Response(200, stream=stream)), base_url='http://fake')
        with self.assertRaises(TimeoutError):
            await self.chat()
        self.assertTrue(stream.closed)
        self.assertEqual(self.p.inflight, 0)
        self.assertEqual(self.p.inference_failures, 1)

    async def test_disconnect_closes_upstream(self):
        class Live(httpx.AsyncByteStream):
            closed = False
            async def __aiter__(self):
                yield b'first'
                await asyncio.Future()
            async def aclose(self): self.closed = True
        stream = Live()
        await self.p.client.aclose()
        self.p.client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda r: httpx.Response(200, stream=stream)), base_url='http://fake')
        entered = asyncio.Event()
        received = False
        async def receive():
            nonlocal received
            if not received:
                received = True; return {'type':'http.request','body':b'{}','more_body':False}
            await entered.wait(); return {'type':'http.disconnect'}
        async def send(msg):
            if msg['type'] == 'http.response.body' and msg.get('body'): entered.set()
        scope = {'type':'http','asgi':{'version':'3.0','spec_version':'2.3'},'http_version':'1.1',
            'method':'POST','scheme':'http','path':'/v1/chat/completions','raw_path':b'/v1/chat/completions',
            'query_string':b'', 'root_path':'','headers':[], 'client':('127.0.0.1',1),'server':('proxy',80)}
        await self.p.app(scope, receive, send)
        self.assertTrue(stream.closed)
        self.assertEqual(self.p.inflight, 0)
        self.assertFalse(self.p.quarantined)

    async def test_health_and_models_do_not_wake(self):
        await self.sleep()
        self.assertEqual((await self.c.get('/health')).status_code, 200)
        self.assertEqual((await self.c.get('/v1/models')).status_code, 200)
        self.assertEqual(self.e.wake_calls, 0)

    async def test_auth_before_wake_and_blocked_routes(self):
        await self.sleep(); self.p.config.api_key = 'secret'
        self.assertEqual((await self.chat()).status_code, 401)
        self.assertEqual((await self.c.post('/collective_rpc')).status_code, 404)
        self.assertEqual(self.e.wake_calls, 0)

    async def test_1000_cycles(self):
        # No GPU and no real allocator: fast state-machine regression, not hardware soak.
        self.p.config.vram_check = False
        for _ in range(1000):
            await self.sleep()
            self.assertEqual((await self.chat()).status_code, 200)
        self.assertEqual(self.p.sleep_count, 1000)
        self.assertEqual(self.p.wake_count, 1000)
        self.assertEqual(self.p.inflight, 0)


if __name__ == '__main__': unittest.main(verbosity=2)
