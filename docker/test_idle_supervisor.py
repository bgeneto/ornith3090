#!/usr/bin/env python3
"""CPU process integration: supervisor exits and reaps a live but unready engine."""
import os
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class Supervisor(unittest.TestCase):
    def test_startup_hang_exits_75(self):
        with tempfile.TemporaryDirectory() as td:
            pidfile = Path(td) / 'engine.pid'
            port, engine = free_port(), free_port()
            env = dict(os.environ, SLEEP_LEVEL='1', VLLM_IDLE_BIND_HOST='127.0.0.1',
                VLLM_IDLE_BIND_PORT=str(port), VLLM_ENGINE_PORT=str(engine),
                VLLM_IDLE_UPSTREAM=f'http://127.0.0.1:{engine}', VLLM_IDLE_VRAM_CHECK='0',
                VLLM_IDLE_STARTUP_TIMEOUT='0.3', VLLM_IDLE_POLL_SECONDS='0.05',
                VLLM_IDLE_HTTP_TIMEOUT='0.1', VLLM_IDLE_RECOVERY_COOLDOWN='0',
                VLLM_IDLE_AUTO_RECOVERY='1', VLLM_IDLE_ALLOW_STARTUP_FALLBACK='0')
            proc = subprocess.run(['bash', str(HERE/'run_vllm.sh'), 'bash', '-c',
                'echo $$ > "$1"; exec sleep 60', 'fake', str(pidfile)],
                env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 75, proc.stdout + proc.stderr)
            self.assertTrue(pidfile.exists())
            pid = int(pidfile.read_text())
            with self.assertRaises(ProcessLookupError): os.kill(pid, 0)
            self.assertIn('requesting supervised restart', proc.stderr)

    def test_level_two_refused(self):
        proc = subprocess.run(['bash', str(HERE/'run_vllm.sh'), 'true'],
            env=dict(os.environ, SLEEP_LEVEL='2'), capture_output=True, text=True, timeout=5)
        self.assertEqual(proc.returncode, 2)

if __name__ == '__main__': unittest.main(verbosity=2)
