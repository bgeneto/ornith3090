#!/bin/bash
# Supervise a single vLLM engine + its level-1 idle proxy. No Docker socket.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$DIR")"
PROXY_PY="$DIR/vllm-idle-proxy.py"
if [ $# -lt 1 ]; then echo "usage: $0 <vllm serve ...>" >&2; exit 2; fi
export SLEEP_LEVEL=${SLEEP_LEVEL:-1}
case "$SLEEP_LEVEL" in
  0) exec "$@" ;;
  1) ;;
  *) echo 'Only SLEEP_LEVEL=0 or 1 is supported; level 2 requires weight reload' >&2; exit 2 ;;
esac
[ -f "$PROXY_PY" ] || { echo "Missing $PROXY_PY" >&2; exit 1; }
if [ -x "$REPO/venv/bin/python" ]; then PY="$REPO/venv/bin/python"; else PY="$(command -v python3)"; fi
export VLLM_IDLE_BIND_HOST=${VLLM_IDLE_BIND_HOST:-0.0.0.0}
export VLLM_IDLE_BIND_PORT=${VLLM_IDLE_BIND_PORT:-8000}
export VLLM_ENGINE_PORT=${VLLM_ENGINE_PORT:-$((VLLM_IDLE_BIND_PORT + 1))}
export VLLM_IDLE_UPSTREAM=${VLLM_IDLE_UPSTREAM:-http://127.0.0.1:${VLLM_ENGINE_PORT}}
export VLLM_IDLE_TIMEOUT=${VLLM_IDLE_TIMEOUT:-90}
WATCHDOG_INTERVAL=${VLLM_IDLE_PROXY_WATCHDOG_INTERVAL:-10}
WATCHDOG_FAILURES=${VLLM_IDLE_PROXY_WATCHDOG_FAILURES:-3}
[[ "$WATCHDOG_INTERVAL" =~ ^[1-9][0-9]*$ && "$WATCHDOG_FAILURES" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid watchdog settings' >&2; exit 2; }
# Validate before spawning the engine, to avoid the old silent fallback on config errors.
"$PY" - "$PROXY_PY" <<'PY'
import runpy, sys
runpy.run_path(sys.argv[1])['Config'].from_env()
PY
command -v setsid >/dev/null || { echo 'setsid (util-linux) required for process-group cleanup' >&2; exit 1; }
VLLM_PID=""; PROXY_PID=""; ENGINE_READY=0; CLEANING=0
cleanup() {
  [ "$CLEANING" = 0 ] || return 0
  CLEANING=1
  trap - EXIT
  trap '' TERM INT
  local p i
  for p in "$PROXY_PID" "$VLLM_PID"; do
    [ -z "$p" ] || kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true
  done
  for i in {1..20}; do
    local alive=0
    for p in "$PROXY_PID" "$VLLM_PID"; do
      if [ -n "$p" ] && kill -0 -- "-$p" 2>/dev/null; then alive=1; fi
    done
    [ "$alive" = 1 ] || break
    sleep .5
  done
  for p in "$PROXY_PID" "$VLLM_PID"; do
    [ -z "$p" ] || kill -KILL -- "-$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null || true
    [ -z "$p" ] || wait "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 143' TERM INT

fallback() {
  # Explicit opt-in for WSL2 systems whose CuMemAllocator cannot start sleep mode.
  local arg skip=""
  local -a args=()
  for arg in "$@"; do
    case "$skip" in
      host) args+=("$VLLM_IDLE_BIND_HOST"); skip=""; continue ;;
      port) args+=("$VLLM_IDLE_BIND_PORT"); skip=""; continue ;;
    esac
    case "$arg" in
      --enable-sleep-mode) continue ;;
      --host) args+=("$arg"); skip=host ;;
      --port) args+=("$arg"); skip=port ;;
      --host=*) args+=("--host=$VLLM_IDLE_BIND_HOST") ;;
      --port=*) args+=("--port=$VLLM_IDLE_BIND_PORT") ;;
      *) args+=("$arg") ;;
    esac
  done
  cleanup
  unset VLLM_SERVER_DEV_MODE
  export SLEEP_LEVEL=0
  echo '[run_vllm] explicit startup fallback: sleep disabled' >&2
  trap - TERM INT
  exec "${args[@]}"
}

probe() {
  "$PY" - "$1" <<'PY'
import sys, urllib.request
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(sys.argv[1], timeout=2) as response:
        sys.exit(0 if response.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
}

echo "[run_vllm] engine $VLLM_IDLE_UPSTREAM; idle proxy port $VLLM_IDLE_BIND_PORT"
setsid "$@" & VLLM_PID=$!
setsid "$PY" "$PROXY_PY" & PROXY_PID=$!
next_probe=$((SECONDS + WATCHDOG_INTERVAL))
misses=0
while true; do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    status=0; wait "$VLLM_PID" || status=$?
    echo "[run_vllm] engine exited status=$status ready=$ENGINE_READY" >&2
    if [ "$ENGINE_READY" = 0 ] && [ "${VLLM_IDLE_ALLOW_STARTUP_FALLBACK:-0}" = 1 ]; then fallback "$@"; fi
    exit 75
  fi
  if ! kill -0 "$PROXY_PID" 2>/dev/null; then
    status=0; wait "$PROXY_PID" || status=$?
    echo "[run_vllm] proxy exited status=$status; restart engine and proxy" >&2
    exit 75
  fi
  if (( SECONDS >= next_probe )); then
    next_probe=$((SECONDS + WATCHDOG_INTERVAL))
    if probe "http://127.0.0.1:${VLLM_IDLE_BIND_PORT}/idle/live"; then
      misses=0
    else
      misses=$((misses + 1))
      echo "[run_vllm] proxy liveness failed $misses/$WATCHDOG_FAILURES" >&2
      if (( misses >= WATCHDOG_FAILURES )); then exit 75; fi
    fi
    if [ "$ENGINE_READY" = 0 ] && probe "$VLLM_IDLE_UPSTREAM/health"; then ENGINE_READY=1; fi
  fi
  sleep 1
done
