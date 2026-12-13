#!/usr/bin/env python3
"""Run against an isolated real serving profile; requires sleep level 1 and /idle/status."""
import argparse
import concurrent.futures
import json
import os
import statistics
import time

import httpx


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--url', default='http://127.0.0.1:18020')
    ap.add_argument('--model', default='ornith-1.5-9b')
    ap.add_argument('--cycles', type=int, default=100)
    ap.add_argument('--concurrency', type=int, default=3)
    ap.add_argument('--max-tokens', type=int, default=32)
    ap.add_argument('--sleep-deadline', type=float, default=180)
    ap.add_argument('--request-timeout', type=float, default=600)
    ap.add_argument('--log', default='idle-soak.jsonl')
    args = ap.parse_args()
    if min(args.cycles, args.concurrency, args.max_tokens, args.sleep_deadline, args.request_timeout) <= 0:
        ap.error('positive cycles, concurrency, tokens and timeouts required')
    url = args.url.rstrip('/')
    key = os.getenv('VLLM_API_KEY')
    headers = {'Authorization': 'Bearer '+key} if key else {}
    durations = []
    with httpx.Client(base_url=url, headers=headers, timeout=args.request_timeout, trust_env=False) as client, open(args.log,'a',encoding='utf-8') as out:
        def status():
            r = client.get('/idle/status', timeout=5); r.raise_for_status(); return r.json()
        def chat():
            start = time.monotonic(); first = None; done = False
            with client.stream('POST','/v1/chat/completions',json={'model':args.model,'messages':[{'role':'user','content':'Count from 1 to 20 separated by spaces.'}], 'max_tokens':args.max_tokens,'temperature':0,'stream':True}) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if line.startswith('data:'):
                        if line.strip() == 'data: [DONE]': done = True
                        elif first is None: first = time.monotonic()-start
            if not done: raise RuntimeError('incomplete SSE stream: missing [DONE]')
            return {'first_sse_s':first,'total_s':time.monotonic()-start}
        for cycle in range(1,args.cycles+1):
            deadline = time.monotonic()+args.sleep_deadline
            while True:
                before = status()
                if before['state']=='asleep': break
                if before['quarantined'] or time.monotonic()>=deadline: raise RuntimeError(f'sleep failed: {before}')
                time.sleep(.5)
            start=time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                results=list(pool.map(lambda _:chat(),range(args.concurrency)))
            elapsed=time.monotonic()-start
            after=status()
            if after['wake_count'] != before['wake_count']+1 or after['inflight'] != 0 or after['quarantined']:
                raise RuntimeError(f'inconsistent lifecycle: before={before}, after={after}')
            record={'cycle':cycle,'elapsed_s':elapsed,'before':before,'after':after,'requests':results}
            out.write(json.dumps(record)+'\n'); out.flush(); durations.append(elapsed)
            print(f'{cycle}/{args.cycles}: {elapsed:.3f}s, wake={after["wake_count"]}, released={after["released_mib"]} MiB',flush=True)
    durations.sort()
    print(f'PASS {len(durations)} cycles; median={statistics.median(durations):.3f}s p95={durations[min(len(durations)-1, max(0, (95*len(durations)+99)//100-1))]:.3f}s')

if __name__=='__main__': main()
