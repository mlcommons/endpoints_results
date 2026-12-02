#!/usr/bin/env python3
"""Wait until a Dynamo frontend routes to N worker instances.

usage: wait_for_workers.py <frontend URL of /health?instances=true> <N> <timeout s>

With ?instances=true the frontend's /health lists the endpoint instances it has discovered (Dynamo
lib/llm/src/http/service/health.rs; without it only the status is returned). This counts the distinct instances of the
backend 'generate' endpoint and returns once there are at least N. The aggregated template starts the client only then,
so that no early conversation is pinned (session affinity) to a partly registered fleet. Exits non-zero on timeout.
"""
import json
import sys
import time
import urllib.request

url, want, timeout = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
deadline = time.monotonic() + timeout
seen, shown = None, False
while True:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            body = json.load(response)
        instances = {item.get('instance_id') for item in body.get('instances', [])
                     if isinstance(item, dict) and item.get('endpoint') == 'generate'}
        if 'instances' not in body and not shown:
            print('unexpected /health body:', json.dumps(body)[:2000], flush=True)
            shown = True
        if len(instances) != seen:
            seen = len(instances)
            print(f'frontend routes to {seen}/{want} generate instances', flush=True)
        if seen >= want:
            sys.exit(0)
    except Exception as error:  # the frontend may not answer yet
        print(f'/health not ready: {error}', flush=True)
    if time.monotonic() > deadline:
        sys.exit(f'WAIT_FOR_WORKERS_TIMEOUT: frontend routes to {seen}/{want} generate instances')
    time.sleep(5)
