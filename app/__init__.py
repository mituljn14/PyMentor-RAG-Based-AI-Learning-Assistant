"""PyMentor Flask application package."""

from __future__ import annotations

import atexit

from flask import Flask

from app.api.dependencies import ServiceContainer, build_container
from app.api.middleware import register_internal_auth_middleware
from app.api.routes.health import health_bp
from app.api.routes.questions import questions_bp
from app.api.routes.videos import videos_bp
from app.api.routes.web import web_bp
from app.core.config import Settings, get_settings
from app.core.exceptions import register_error_handlers
from app.core.logging import configure_logging
from app.core.security import configure_security


def create_app(
    settings_override: Settings | None = None,
    container_override: ServiceContainer | None = None,
) -> Flask:
    """Create and configure the PyMentor Flask application."""
    settings = settings_override or get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    configure_security(app, settings)
    register_error_handlers(app)
    register_internal_auth_middleware(app, settings.internal_api_token)

    container = container_override or build_container(settings)
    app.extensions["pymentor_container"] = container

    app.register_blueprint(health_bp)
    app.register_blueprint(videos_bp)
    app.register_blueprint(questions_bp)
    app.register_blueprint(web_bp)

    if container_override is None:
        atexit.register(container.shutdown)

    return app
