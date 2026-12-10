# How I measured API performance

Once the ETA model and API worked, I wanted to answer a different question: **how quickly and reliably could the application return a prediction?** An accurate model is not especially useful if it takes too long to respond.

I compared the API running directly in local Python with several Docker builds. The goal was to measure response time and request throughput, then check whether reducing the packages in the container helped.

## How the local HTTP benchmark worked

Each recorded run used Apple Silicon hardware, the same request payload, a persistent HTTP client, **20 warmup requests and 500 measured sequential requests**. The raw JSON results in `benchmarks/` contain the measured values.

| Environment | Requests/second | Median (p50) | p95 | p99 | Failed requests |
|---|---:|---:|---:|---:|---:|
| Local Python | 418.65 | 2.087 ms | 3.003 ms | 5.353 ms | 0 |
| Original container | 236.27 | 3.927 ms | 6.052 ms | 10.934 ms | 0 |
| Intermediate container | 255.21 | 3.694 ms | 4.522 ms | 6.863 ms | 0 |
| Lean container | 302.14 | 3.129 ms | 4.202 ms | 5.801 ms | 0 |

**Requests/second** describes how many requests completed per second during this particular test. **p95** means 95% of measured requests finished within that duration. **p99** is the same idea for 99% of requests; it's useful for spotting slower requests that averages can hide.

The lean container had better observed throughput and p95 response time than the original container in these runs. But these were individual, sequential, local tests. They are **not** a measurement of maximum possible throughput, and they do not isolate Docker or package changes as the sole cause of any speed difference.

## Why the Docker image got smaller

The first container included packages useful during development and model training that the prediction API did not need. I inspected installed packages and Docker image layers to understand the image's size, then separated the smaller serving dependency set from the full development requirements.

Historical image inspection measured **532.61 MB before** and **157.59 MB after**, a **70.4% reduction**. The intermediate optimization did **not** reduce the inspected image size. Some earlier local Docker commands displayed different size figures, so these numbers should only be compared when measured in the same way.

These measurements are from historical images. Additional features were added afterward; do not treat the numbers as the exact size of the latest deployed build.

A smaller image is helpful for storage, transferring images and deployment startup, but **does not automatically mean faster predictions**. That is why the image-size comparison and API benchmark are reported separately.

## Local Kubernetes load test

I also used Locust to send requests to the service running in a local Kubernetes cluster. Unlike the sequential benchmark, these experiments used multiple simulated users.

| Simulated users | Requests | Failed requests | Current requests/second | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| 10 | 16,092 | 0 | 278.1 | 9 ms | 18 ms |
| 50 | 145,047 | 0 | 825.6 | 62 ms | 81 ms |

“Current requests/second” is the rate reported at the captured point in the run, **not** the average over the full experiment. In a historical test, Kubernetes increased the number of application instances from **2 to 4**, then back to **2**. This behavior is called **horizontal autoscaling**. I did not isolate how much of the observed throughput came specifically from scaling.

These were local experiments, **not cloud load tests**. To make a claim about the current production deployment, I'd need to rerun on comparable infrastructure, record versions and settings, test realistic traffic, and separately measure cold starts, scaling and sustained load.
