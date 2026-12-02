# Client-to-server network topology (§2.1.1, Client on Prem)

- The reference client and the SUT run on the same node. All containers use host networking.
- Path: client → `http://localhost:8000` (nginx reverse proxy, `proxy_buffering off`) → vLLM on `127.0.0.1:9000`.
  nginx pins each conversation to one data-parallel rank (`X-Session-ID` → `X-data-parallel-rank`); single-rank
  points map every session to rank 0. The SWE-bench service listens on `127.0.0.1:18080`.
- Router settings (`src/gentic/src/benchmarking/configs/nginx_dp_router.conf`): request bodies are buffered
  (`proxy_request_buffering on`); idle upstream connections are dropped after 4 s, while vLLM keeps them for 300 s
  (`VLLM_HTTP_TIMEOUT_KEEP_ALIVE=300`, which the harness sets for every run behind the router); and a request whose
  upstream connection fails before any response has been sent is resent once on a fresh connection
  (`proxy_next_upstream error timeout non_idempotent`, at most 2 tries). With vLLM's default 5 s keep-alive, nginx
  reused connections vLLM was closing and the requests got 502s.
- No network hops; one in-host HTTP proxy, the same at every point.
- Measured baseline: before each run, 20 sequential `GET /health` requests through the router
  (`server_configs/net_baseline_s.txt`, seconds per round trip including connection setup): about 1–4 ms,
  median about 1.8 ms.