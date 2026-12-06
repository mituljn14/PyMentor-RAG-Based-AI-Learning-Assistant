"""Optional internal service-to-service shared-token authentication middleware."""

from __future__ import annotations

import hmac

from flask import Flask, jsonify, request


def register_internal_auth_middleware(app: Flask, internal_token: str) -> None:
    """Protect /api/v1/* endpoints with X-Internal-Token when INTERNAL_API_TOKEN is set."""
    token = (internal_token or "").strip()
    if not token:
        return

    @app.before_request
    def _verify_internal_token():
        if not request.path.startswith("/api/"):
            return None

        provided = request.headers.get("X-Internal-Token", "")
        if not provided or not hmac.compare_digest(provided, token):
            return (
                jsonify(
                    {
                        "error": {
                            "code": "unauthorized",
                            "message": "Missing or invalid internal service token.",
                        }
                    }
                ),
                401,
            )
        return None
