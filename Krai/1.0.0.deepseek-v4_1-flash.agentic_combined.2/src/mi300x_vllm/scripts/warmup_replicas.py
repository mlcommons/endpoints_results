#!/usr/bin/env python3
"""Declared warmup (rules §6.3) before the benchmark client: synthetic chat requests only, no sample from the performance
or accuracy dataset. Every request issued before TEST_STARTED is a warmup request, so all of them are logged here.

  scripts/warmup_replicas.py <server_configs_dir> --router-port 9000 --replica-ports 9001 9002 [--model NAME]

Phases (sampling as in the benchmark: temperature 1.0, top_p 0.95, thinking, reasoning_effort max, one tool):
  router   1 request through the router (end-to-end path check; the response must parse)
  prefill  per replica, 12 concurrent requests, prompts of ~256 to ~32k tokens (chunked-prefill and mixed steps)
  decode   per replica, 64 concurrent short requests (larger decode batches)
Replicas are warmed in parallel, each on its own port (so both get the JIT-compiled Triton kernels, not only the one the
router picks). Writes warmup_requests.jsonl (one row per request) and warmup_summary.json; exits non-zero if any request
fails, so a broken server never reaches the client.
"""
import argparse, concurrent.futures as cf, datetime as dt, json, os, sys, threading, time, urllib.request

FILLER = ("The build system compiles each module, runs the unit tests and records the results in a log file. "
          "When a test fails, the engineer reads the log, finds the failing assertion and fixes the code. ")
TOOL = {"type": "function", "function": {"name": "read_file", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
PREFILL_TOKENS = [256, 1024, 4096, 8192, 16384, 32768]
lock = threading.Lock()


def utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


def prompt(tokens, nonce):
    # ~4 characters per token; the nonce at the start keeps the prefix cache from turning prefill into a cache hit
    body = FILLER * max(1, tokens * 4 // len(FILLER))
    return f"[warmup request {nonce}] {body}\nRead the file notes.txt and tell me its first line."


def one(port, phase, tokens, max_tokens, nonce, model, log, attempts=2):
    # a transport error is retried once after 2 s; every attempt is its own logged (and counted) warmup request
    for k in range(attempts):
        row, t0, t1 = _one(port, phase, tokens, max_tokens, nonce, model, log, k)
        if row["status"] == "ok":
            break
        time.sleep(2)
    return row, t0, t1


def _one(port, phase, tokens, max_tokens, nonce, model, log, attempt):
    req = {"model": model, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95,
           "chat_template_kwargs": {"thinking": True, "reasoning_effort": "max"}, "tools": [TOOL],
           "messages": [{"role": "user", "content": prompt(tokens, nonce)}]}
    t0 = time.time(); row = dict(phase=phase, port=port, target_prompt_tokens=tokens, max_tokens=max_tokens, attempt=attempt, start_utc=utc(t0))
    try:
        r = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(req).encode(),
                                   {"Content-Type": "application/json", "X-Session-ID": f"warmup-{nonce}"})
        with urllib.request.urlopen(r, timeout=900) as resp:
            d = json.loads(resp.read()); row["http"] = resp.status
        u = d.get("usage", {}); c = d["choices"][0]
        row.update(status="ok", prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                   finish_reason=c.get("finish_reason"))
    except Exception as e:  # noqa: BLE001
        row.update(status="error", error=repr(e)[:300])
    t1 = time.time(); row.update(end_utc=utc(t1), latency_s=round(t1 - t0, 3))
    with lock:
        log.write(json.dumps(row) + "\n"); log.flush()
    return row, t0, t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir"); ap.add_argument("--router-port", type=int); ap.add_argument("--replica-ports", type=int, nargs="+", required=True)
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash")
    ap.add_argument("--prefill-concurrency", type=int, default=12); ap.add_argument("--decode-concurrency", type=int, default=64)
    a = ap.parse_args()
    log = open(os.path.join(a.out_dir, "warmup_requests.jsonl"), "w")
    results, n = [], 0
    if a.router_port:
        results.append(one(a.router_port, "router", 256, 64, "router-0", a.model, log))
    jobs = []
    for port in a.replica_ports:
        jobs += [(port, "prefill", PREFILL_TOKENS[i % len(PREFILL_TOKENS)], 256) for i in range(a.prefill_concurrency)]
    with cf.ThreadPoolExecutor(len(jobs)) as ex:   # all replicas' prefill bursts at once
        results += list(ex.map(lambda ij: one(*ij[1], f"{ij[1][0]}-p{ij[0]}", a.model, log), enumerate(jobs)))
    jobs = [(port, "decode", 256, 64) for port in a.replica_ports for _ in range(a.decode_concurrency)]
    with cf.ThreadPoolExecutor(len(jobs)) as ex:
        results += list(ex.map(lambda ij: one(*ij[1], f"{ij[1][0]}-d{ij[0]}", a.model, log), enumerate(jobs)))
    log.close()
    rows = [json.loads(l) for l in open(os.path.join(a.out_dir, "warmup_requests.jsonl"))]   # every attempt
    ok = [r for r in rows if r["status"] == "ok"]
    unrecovered = [r for r, _, _ in results if r["status"] != "ok"]
    t_first, t_last = min(t0 for _, t0, _ in results), max(t1 for _, _, t1 in results)
    summary = dict(
        first_request_utc=utc(t_first), last_completion_utc=utc(t_last), duration_s=round(t_last - t_first, 1),
        requests_issued=len(rows), requests_completed=len(ok), requests_retried=sum(r.get('attempt', 0) > 0 for r in rows), unrecovered=len(unrecovered),
        max_concurrency=max(a.prefill_concurrency, a.decode_concurrency) * len(a.replica_ports),
        max_concurrency_per_replica=max(a.prefill_concurrency, a.decode_concurrency),
        router_port=a.router_port, replica_ports=a.replica_ports,
        prompt_tokens_total=sum(r.get("prompt_tokens") or 0 for r in ok), completion_tokens_total=sum(r.get("completion_tokens") or 0 for r in ok),
        data_source="synthetic: fixed English filler text + one read_file tool definition (scripts/warmup_replicas.py); "
                    "no sample from the performance or accuracy dataset",
    )
    json.dump(summary, open(os.path.join(a.out_dir, "warmup_summary.json"), "w"), indent=1)
    print(f"[warmup] {summary['requests_completed']}/{summary['requests_issued']} ok in {summary['duration_s']} s "
          f"({summary['prompt_tokens_total']} prompt + {summary['completion_tokens_total']} completion tokens; ports {a.replica_ports})")
    if unrecovered:
        print(f"[warmup] FAIL: {len(unrecovered)} request(s) failed after retry, first: {unrecovered[0]}", file=sys.stderr); sys.exit(1)


if __name__ == "__main__":
    main()
