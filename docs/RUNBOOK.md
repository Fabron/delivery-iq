# Running and troubleshooting DeliveryIQ

This guide covers the steps I use to run the project locally, try it in Kubernetes, deploy to Google Cloud Run, and investigate common problems.

## 1. Start locally

Follow the [README quick start](../README.md#run-it-locally) to generate the dataset, train the model, produce monitoring and model-version files, and run the tests before building an image.

The generated model and report files are not checked into Git, so a fresh checkout needs to create them first.

## 2. Run the Docker image in local Kubernetes

The local Kubernetes setup uses **Kind**, which creates a Kubernetes cluster using Docker. **Helm** installs the project from a reusable set of Kubernetes configuration files called a chart.

If the Kind cluster is named `delivery-iq` and the kubectl context is `kind-delivery-iq`, run:

```bash
kind load docker-image delivery-iq:2.0.0 --name delivery-iq
helm upgrade --install delivery-iq infrastructure/helm/delivery-iq \
  --kube-context kind-delivery-iq --namespace delivery-iq-helm --create-namespace \
  --set-string image.tag=2.0.0
kubectl --context kind-delivery-iq -n delivery-iq-helm rollout status deployment/delivery-iq
kubectl --context kind-delivery-iq -n delivery-iq-helm port-forward svc/delivery-iq 8004:8000
```

The **horizontal pod autoscaler (HPA)** can add or remove application instances based on load, but it needs the Kubernetes Metrics Server to receive CPU measurements. Older Kubernetes manifests and the default Helm image tag may refer to older builds. That's why the command sets the version explicitly.

Local application metrics can be enabled through the Helm chart. Prometheus and Grafana setup files live in `infrastructure/monitoring`. Grafana needs its local admin secret. **Do not make Prometheus or Grafana publicly accessible.**

## 3. Release a new cloud version

GitHub Actions runs the continuous integration checks when code is pushed or a pull request is opened. The cloud release is a separate, manually started workflow on `main`.

That workflow rebuilds and checks the model, uploads the Docker image to Google Artifact Registry, deploys a **new Cloud Run version without sending it normal user traffic**, and tests it. If those checks pass, it routes traffic to the new version and verifies the live endpoint.

If a specified verification step fails after promotion, the workflow **attempts** to return traffic to the previous version. A complete rollback drill has not been performed, so I don't treat this as guaranteed recovery from every failure.

```bash
gh workflow run deploy.yml --ref main
gh run list --workflow deploy.yml --limit 5
# Replace RUN_ID with the actual run identifier:
gh run watch RUN_ID --exit-status
```

The cloud workflow requires configured Google Cloud permissions, GitHub variables and Workload Identity Federation (short-lived authentication without storing a permanent cloud key). It is not automatically deployable into someone else's Google Cloud project.

## 4. When something goes wrong

| Problem | What I'd check first |
|---|---|
| New page or API endpoint returns 404 | Is the path registered? Was the code pushed? Did deployment finish? Which Cloud Run version receives traffic? |
| `/ready` returns 503 | Is the model artifact present? Can dependencies load it? What do startup logs say? |
| Model details or monitoring endpoint returns 503 | Were the generated manifest and monitoring report copied into the Docker image? |
| Prediction returns 422 | Does the JSON follow the input rules in the Pydantic request schema? |
| Prediction returns 429 | Has the instance's request limit been reached? Check `Retry-After` and client behaviour. |
| Autoscaling shows unknown CPU usage | Is Metrics Server running? Are resource requests set? Are the pods ready? |
| Requests are slow | Compare overall API time with model inference time, then check CPU, memory and traffic. |
| Predictions become less accurate despite stable inputs | Check the actual delivery outcomes. The relationship between inputs and outcomes may have changed. |

For a failed GitHub workflow, inspect its logs:

```bash
gh run view RUN_ID --log-failed
```

The public site runs on Cloud Run, not on my laptop or the local Kind cluster. To reduce cloud spending, review the active Google Cloud project and billing first. Removing services or images can break the demo, and **budget alerts are notifications, not hard spending limits**.
