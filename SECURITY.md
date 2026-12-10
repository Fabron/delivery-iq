# Security notes and limits

DeliveryIQ is a personal demonstration using synthetic data. It is publicly accessible, but it is **not a security-hardened commercial application**.

If you find a possible vulnerability, please contact the repository owner privately through GitHub rather than posting details publicly.

## What protections are included?

- **Input validation:** Pydantic checks the fields and ranges in prediction requests.
- **Request size limit:** The prediction endpoint rejects request bodies above a defined size.
- **Optional rate limiting:** The application can limit how often requests are accepted by an individual running instance.
- **Security headers:** The API adds basic browser-facing security headers.
- **Non-root Docker container:** The application runs without root privileges inside the container.
- **Cloud deployment authentication:** GitHub Actions uses Workload Identity Federation to request short-lived access to Google Cloud instead of storing a permanent service-account key.
- **Ignored local credentials:** Configuration excludes common secret files from version control.

## What these protections do not cover

The public API does not require users to sign in. The rate limit exists **inside each application instance**, not as one shared limit across every instance. Correctly identifying clients can depend on how proxy headers are configured, and requests that are rejected by clients can still consume an overall quota.

I have **not** completed an independent penetration test, a full dependency or container security audit, or signed verification of model artifacts. These controls do not amount to a guarantee against denial-of-service attacks.

Saved Python models are loaded using `joblib`, which can execute code while loading. Only files from trusted sources should be loaded. Credentials, personal information and private datasets should not be committed to Git or copied into Docker images.

Prometheus metrics and Grafana are intended for local experiments and should stay private. Public-demo cloud alerting has been deferred.
