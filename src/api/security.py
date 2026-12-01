import logging
import math
import os
import time

from collections import defaultdict, deque

from starlette.responses import JSONResponse
from starlette.datastructures import MutableHeaders


logger = logging.getLogger(__name__)


class SlidingWindowLimiter:
    def __init__(self, limit, window=60):
        self.limit = limit
        self.window = window
        self.requests = deque()

    def allow(self, now):
        while (
            self.requests
            and now - self.requests[0] >= self.window
        ):
            self.requests.popleft()

        if len(self.requests) >= self.limit:
            retry_after = math.ceil(
                self.window - (now - self.requests[0])
            )
            return False, max(1, retry_after)

        self.requests.append(now)
        return True, 0


class SecurityMiddleware:
    def __init__(self, app):
        self.app = app

        self.enabled = (
            os.getenv("RATE_LIMIT_ENABLED", "false")
            .lower() == "true"
        )

        self.client_limit = int(
            os.getenv("RATE_LIMIT_PER_MINUTE", "60")
        )

        self.global_limit = int(
            os.getenv("GLOBAL_RATE_LIMIT_PER_MINUTE", "600")
        )

        self.max_body_bytes = int(
            os.getenv("MAX_REQUEST_BYTES", "16384")
        )

        if min(
            self.client_limit,
            self.global_limit,
            self.max_body_bytes
        ) <= 0:
            raise ValueError(
                "Security limits must be positive"
            )

        self.clients = defaultdict(
            lambda: SlidingWindowLimiter(
                self.client_limit
            )
        )

        self.global_limiter = SlidingWindowLimiter(
            self.global_limit
        )

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def secured_send(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)

                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"

                headers["Permissions-Policy"] = (
                    "camera=(), microphone=(), geolocation=()"
                )

            await send(message)

        async def reject(status, detail, headers=None):
            logger.warning(
                "security_rejection status=%s path=%s",
                status,
                scope["path"]
            )

            response = JSONResponse(
                status_code=status,
                content={"detail": detail},
                headers=headers
            )

            await response(scope, receive, secured_send)

        if (
            scope["path"] == "/predict"
            and scope["method"] == "POST"
        ):
            if self.enabled:
                now = time.monotonic()

                allowed, retry = self.global_limiter.allow(
                    now
                )

                if not allowed:
                    await reject(
                        429,
                        "Service rate limit exceeded",
                        {"Retry-After": str(retry)}
                    )
                    return

                expired = [
                    key
                    for key, limiter in self.clients.items()
                    if not limiter.requests
                    or now - limiter.requests[-1] >= 60
                ]

                for key in expired:
                    del self.clients[key]

                client = scope.get("client")
                client_key = (
                    client[0] if client else "unknown"
                )

                allowed, retry = self.clients[
                    client_key
                ].allow(now)

                if not allowed:
                    await reject(
                        429,
                        "Prediction rate limit exceeded",
                        {"Retry-After": str(retry)}
                    )
                    return

            body = bytearray()

            while True:
                message = await receive()

                if message["type"] == "http.disconnect":
                    return

                if message["type"] != "http.request":
                    continue

                chunk = message.get("body", b"")

                if (
                    len(body) + len(chunk)
                    > self.max_body_bytes
                ):
                    await reject(
                        413,
                        "Request body too large"
                    )
                    return

                body.extend(chunk)

                if not message.get("more_body", False):
                    break

            delivered = False

            async def replay_body():
                nonlocal delivered

                if not delivered:
                    delivered = True
                    return {
                        "type": "http.request",
                        "body": bytes(body),
                        "more_body": False
                    }

                return await receive()

            await self.app(
                scope,
                replay_body,
                secured_send
            )
            return

        await self.app(scope, receive, secured_send)
