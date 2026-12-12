"""FastAPI application serving the Talent Market Scout Agent API and Web UI."""

from scout.api.app import app, create_app

__all__ = ["app", "create_app"]
