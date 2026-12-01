# Operations runbook

## Local execution

Follow README to generate all four image artifacts, run tests and build. For an isolated local Kind cluster named `delivery-iq` with kubectl context `kind-delivery-iq`:

```bash
kind load docker-image delivery-iq:2.0.0 --name delivery-iq
helm upgrade --install delivery-iq infrastructure/helm/delivery-iq \
  --kube-context kind-delivery-iq --namespace delivery-iq-helm --create-namespace \
  --set-string image.tag=2.0.0
kubectl --context kind-delivery-iq -n delivery-iq-helm rollout status deployment/delivery-iq
kubectl --context kind-delivery-iq -n delivery-iq-helm port-forward svc/delivery-iq 8004:8000
```

HPA requires Metrics Server. The existing raw manifests and default Helm tags refer to historical local images; use Helm with the explicit tag above for the current build. Local metrics are enabled via chart values. Prometheus and Grafana manifests are in `infrastructure/monitoring`; Grafana requires its local admin secret. Do not expose metrics or Grafana publicly.

## Cloud release

CI runs on pushes and PRs. CD is manually dispatched on main and uses configured GCP repository variables and WIF. Check CI before dispatching CD. CD trains and checks a candidate, publishes the image, deploys without traffic, tests its tagged URL, promotes it and verifies production. If verification fails after successful promotion, the workflow attempts to restore the recorded previous traffic. A complete rollback drill has not been performed.

```bash
gh workflow run deploy.yml --ref main
gh run list --workflow deploy.yml --limit 5
# Substitute the actual run ID:
gh run watch RUN_ID --exit-status
```

## Troubleshooting

| Symptom | First checks |
|---|---|
| 404 on new endpoint | OpenAPI paths, commit, CI/CD status and Cloud Run traffic revision |
| 503 readiness | Model file, compatible dependencies and startup logs |
| 503 manifest/report | Generated files included in Docker context and image |
| 422 prediction | Pydantic input contract |
| 429 | Instance-local rate limits; respect Retry-After |
| HPA unknown CPU | Metrics Server, resource requests and pod readiness |
| High latency | Compare application and inference histograms, CPU/memory and request load |
| Stable inputs but degrading accuracy | Check observed outcomes and concept drift |

Use `gh run view RUN_ID --log-failed` for failed releases. Use the authorized personal GCP project only; inspect Cloud Run revisions before changing traffic. To pause cloud spending, review billing and remove unneeded services/images only after confirming the intended project and resource; deletion disables the live demo. Budget alerts are not hard spending limits.
