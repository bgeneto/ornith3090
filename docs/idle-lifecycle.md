# Robust idle lifecycle (experimental branch)

This changes only the serving control plane. vLLM 0.28.0, quantization,
MTP/DFlash2, KVarN, CUDA graph settings and all performance patches are unchanged.
Run only one serving profile and one idle proxy per engine. Do not publish the
internal engine port or independently call its development endpoints.

## Changes

- A single transition lock covers sleep, wake and authoritative state probes.
  A pure ASGI admission lease spans the complete response (including streaming,
  disconnects and errors). Concurrent requests share a shielded wake task.
- Strict `/is_sleeping` schema and checked status codes. A confirmed awake engine
  takes the fast path without a control RPC on every request. Read-only probes
  retry; a failed or timed-out mutation quarantines the current engine generation
  rather than replaying a potentially still-running allocator operation.
- NVML admission uses an explicit GPU UUID or the only accessible device. It
  measures device free memory before/after sleep and retains the largest observed
  release in MiB. Required free memory is `max(measured_release, configured_floor)
  + margin`. Insufficient VRAM returns 503 with `Retry-After`, without restarting
  the engine or trying to evict other processes. Missing NVML prevents new sleeps;
  missing post-sleep measurement with no prior estimate/floor prevents wake.
  Device-wide free-memory deltas are estimates, not per-process accounting or an
  atomic reservation. Other services can distort them or allocate after the check.
- Separate HTTP connection pools for control and inference. A configurable deadline
  covers headers and first body byte, and a configurable inactivity deadline covers
  later bytes. Neither is a total generation duration limit. The first byte is not
  necessarily the first token. Partial streams are never replayed. An explicit
  model-sleep rejection can be retried once before any response is sent.
- Repeated control or inference failures, or one ambiguous mutation failure, trigger
  quarantine and, after draining active requests and a cooldown, supervisor exit
  (75) and Docker restart. A separate process watchdog detects a blocked proxy event
  loop; process groups are terminated. Compose health alone does not restart Docker.
- Level 2 is deliberately rejected: discarded weights require a separate reload
  protocol, and this service serves fixed weights. Use 1, or 0 to disable.
  Startup fallback without sleep is now explicit opt-in, not silent.

## Configuration

The existing `.env` is not modified by the installer. Defaults preserve the existing
90 s idle policy and 180 s wake / 300 s sleep timeout. For the first shared-GPU test:

```dotenv
SLEEP_LEVEL=1
VLLM_IDLE_TIMEOUT=300
VLLM_IDLE_POLL_SECONDS=10
VLLM_IDLE_HTTP_TIMEOUT=5
VLLM_IDLE_SLEEP_TIMEOUT=300
VLLM_IDLE_WAKE_TIMEOUT=180
VLLM_IDLE_WAKE_RETRIES=2
VLLM_IDLE_RETRY_BACKOFF=3
VLLM_IDLE_STARTUP_TIMEOUT=900
VLLM_IDLE_AUTO_RECOVERY=1
VLLM_IDLE_FAILURE_THRESHOLD=3
VLLM_IDLE_RECOVERY_COOLDOWN=60
VLLM_IDLE_FIRST_BYTE_TIMEOUT=300
VLLM_IDLE_STREAM_STALL_TIMEOUT=180
VLLM_IDLE_VRAM_CHECK=1
VLLM_IDLE_VRAM_MARGIN_MIB=512
VLLM_IDLE_VRAM_REQUIRED_MIB=0
VLLM_IDLE_NVML_TIMEOUT=5
# VLLM_IDLE_NVML_DEVICE=GPU-...
VLLM_IDLE_PROXY_WATCHDOG_INTERVAL=10
VLLM_IDLE_PROXY_WATCHDOG_FAILURES=3
VLLM_IDLE_ALLOW_STARTUP_FALLBACK=0
```

`VLLM_IDLE_WAKE_RETRIES` is the number of *additional read-only probes*, not the
number of `/wake_up` calls. Set the initial first-byte deadline higher if long
prefills exceed 300 s. The failure threshold is global to the engine; use a higher
value when transient transport failures are frequent. For a multi-GPU host, obtain
UUIDs with `nvidia-smi --query-gpu=index,uuid,memory.free --format=csv` and set
`VLLM_IDLE_NVML_DEVICE` if NVML can see multiple GPUs. The CUDA-visible single GPU
UUID, if specified by environment, is used automatically. The optional restoration
floor is not a cap on the measured value. A high-water estimate can overestimate
when another application frees VRAM concurrently; restart to reset measurements.
Set margin to fit your workload, not to force wake into known memory pressure.
Do not set VRAM_CHECK=0 except for diagnosis or when you can guarantee memory.

Startup recovery can still fail repeatedly if the engine cannot fit its configured
weights/KV cache on the GPU after other applications allocate memory. Docker backoff
is not a GPU scheduler. Maintain appropriate `GPU_UTIL`, context/KV budgets and
headroom. An unexpected CUDA or allocator error after a successful NVML check is
quarantined, not treated as a safe retry. There is no claim of zero failures.

## Build and test

`nvidia-ml-py` provides the `pynvml` import; the requirements file explicitly includes
it. Existing vLLM installations commonly already have it. `setsid` is provided by
util-linux. The image includes both in the revised build definition. If reusing the
existing image, verify both before starting; the Dockerfile change requires rebuild
if either is missing. Compose binds the source directories, so code updates do not
otherwise need a fresh image. Use `docker compose --profile single up -d --build`
when you want the updated dependencies installed. The same applies to batch.

```sh
docker compose --profile single up -d --build
docker compose exec single python -c 'import pynvml; print(pynvml.__file__)'
docker compose exec single python docker/test_vllm_idle_proxy.py
docker compose exec single python docker/test_idle_lifecycle.py
# Run supervisor test in an isolated shell/container, not in the production proxy.
python docker/test_idle_supervisor.py
```

Use the real GPU soak test in an isolated test profile, with no other inference
clients. Set `VLLM_IDLE_TIMEOUT=10` and `VLLM_IDLE_POLL_SECONDS=2` temporarily to
accelerate cycles. Use the existing API key via `VLLM_API_KEY`, not a CLI argument.
Adjust URL and model alias. The script waits for a confirmed sleep state, sends
concurrent streaming requests, checks `[DONE]`, verifies one wake and no leaked
leases, and records durations and memory snapshots in JSONL. It does not inject
real CUDA faults or allocate VRAM on another service.

```sh
# On host with httpx installed (or run inside container with URL port 8000).
python docker/soak_idle_lifecycle.py --url http://127.0.0.1:18020 --cycles 100 --concurrency 3
# After initial success, try 1000 cycles and representative context lengths separately.
```

Test VRAM contention manually with your normal embedding/reranker workloads: during
sleep, consume enough memory to make free VRAM smaller than required, issue an
inference request and verify HTTP 503 without a restart; release memory and retry.
Do not run an unbounded GPU allocator stress test on a production GPU.

## Diagnostics

```sh
docker compose logs -f single
curl -fsS http://127.0.0.1:18020/health
# Include Authorization header if configured.
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:18020/idle/status
watch -n 1 nvidia-smi
```

`/idle/live` indicates proxy event-loop liveness. `/health` indicates the serving
lifecycle is available, including confirmed sleep and legitimate transitions;
quarantine returns 503. `/idle/status` reports lifecycle state, inflight leases,
sleep/wake counters, control/inference failures, VRAM denials and the last NVML
sample (not a continuously updated reading). Metrics and model discovery do not
wake the engine. Authenticated inference is checked before acquiring a lease.

The CPU test suite includes fake allocator and transport failures and 1,000 simulated
cycles. It does not validate GPU CUDA graphs, pinned host memory, allocator recovery,
long-context TTFT, real throughput or upstream vLLM patches. Run the real soak before
merging. No credentials are included.

References: https://docs.vllm.ai/en/v0.28.0/features/sleep_mode/ and
https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html
