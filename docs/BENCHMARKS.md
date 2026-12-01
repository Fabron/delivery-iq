# Historical performance experiments

Sequential HTTP runs on Apple Silicon: 20 warmups, 500 measured requests, persistent client and identical payload. Raw JSON files under `benchmarks/` are the source of the following results.

| Run | RPS | p50 ms | p95 ms | p99 ms | Errors |
|---|---:|---:|---:|---:|---:|
| Local Python | 418.65 | 2.087 | 3.003 | 5.353 | 0 |
| Original container | 236.27 | 3.927 | 6.052 | 10.934 | 0 |
| Intermediate container | 255.21 | 3.694 | 4.522 | 6.863 | 0 |
| Lean container | 302.14 | 3.129 | 4.202 | 5.801 | 0 |

Historical image inspection sizes: 532.61 MB original and 157.59 MB lean (70.4% reduction). Intermediate optimization did not reduce the inspected image size. Later features were not included in these measurements. Individual runs do not isolate causal effects or maximum throughput.

Local Kubernetes Locust results (`benchmarks/loadtest/results.csv`):

| Users | Requests | Failures | Current RPS | p95 ms | p99 ms |
|---|---:|---:|---:|---:|---:|
| 10 | 16,092 | 0 | 278.1 | 9 | 18 |
| 50 | 145,047 | 0 | 825.6 | 62 | 81 |

Current RPS is an observed rate, not the whole-run average. Local HPA scaled 2→4→2 in a historical experiment; the contribution of autoscaling to throughput was not isolated. No cloud load test is claimed. Re-run on comparable hardware and versions to establish current measurements.
