# Client-to-server network topology (§2.1.1, Client on Prem)

- The reference client and the SUT run on the same node. All containers use host networking.
- Path, every point: client -> `http://localhost:9000` (nginx reverse proxy, `proxy_buffering off`, `split_clients` on
  `X-Session-ID`) -> vLLM replica 0 on `127.0.0.1:9001` (GPUs 0-3) or replica 1 on `127.0.0.1:9002` (GPUs 4-7).
- At every point each conversation stays on one replica for its whole trajectory (prefix cache locality). The SWE-bench service
  listens on `127.0.0.1:18080`.
- No network hops; one in-host HTTP proxy per point.
- Measured baseline: before each run, 20 sequential `GET /health` requests through the router
  (`server_configs/net_baseline_s.txt`, seconds per round trip including connection setup).
