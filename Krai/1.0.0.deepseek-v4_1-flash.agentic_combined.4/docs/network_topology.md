# Client-to-server network topology (§2.1.1, Client on Prem)

- The reference client and the SUT run on the same node. The router runs with host networking; each vLLM replica container
  publishes its API port on the loopback interface.
- Path at every point: client -> `http://localhost:8000` (nginx reverse proxy, `proxy_buffering off`, `split_clients` on
  `X-Session-ID`) -> vLLM replica 0 on `127.0.0.1:8101` (GPUs 0-3) or replica 1 on `127.0.0.1:8102` (GPUs 4-7).
- Each conversation stays on one replica for its whole trajectory (prefix cache locality). The SWE-bench service listens on
  `127.0.0.1:18080`.
- No network hops; one in-host HTTP proxy.
- Measured baseline: before each run, 20 sequential `GET /health` requests through the router
  (`server_configs/net_baseline_s.txt`, seconds per round trip including connection setup).
