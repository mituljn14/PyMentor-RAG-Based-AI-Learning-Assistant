"""WSGI and CLI entry point for PyMentor."""

from __future__ import annotations

from app import create_app
from app.core.config import get_settings

app = create_app()


def main() -> None:
    """Run PyMentor locally (use Gunicorn in production containers)."""
    settings = get_settings()
    app.run(
        host=settings.host,
        port=settings.port,
        debug=settings.debug,
        threaded=True,
    )


if __name__ == "__main__":
    main()
