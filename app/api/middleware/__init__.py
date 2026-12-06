"""HTTP middleware components for PyMentor Flask API."""

from app.api.middleware.internal_auth import register_internal_auth_middleware

__all__ = ["register_internal_auth_middleware"]
