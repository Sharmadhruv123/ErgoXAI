"""
Flask + Socket.IO Application Entrypoint (Phase 7 & Phase 8).

Run locally:
    python -m backend.app
"""

from __future__ import annotations

import os
from typing import Any

from flask import Flask
from flask_cors import CORS
from flask_socketio import SocketIO

from backend.database.mysql_manager import MySQLManager
from backend.routes.api import api_bp
from backend.services.monitoring_service import MonitoringService
from backend.utils.config import ensure_project_directories
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def create_app(initialize_db: bool = True) -> tuple[Flask, SocketIO]:
    """Create and configure the Flask app and SocketIO server."""
    ensure_project_directories()

    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "local-dev-secret-key")
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

    db_manager = MySQLManager()
    if initialize_db:
        db_manager.initialize_schema()

    monitoring = MonitoringService(db_manager=db_manager, socketio=socketio)
    app.config["MONITORING_SERVICE"] = monitoring
    app.config["SOCKETIO"] = socketio

    app.register_blueprint(api_bp)
    return app, socketio


if __name__ == "__main__":
    flask_app, sio = create_app(initialize_db=True)
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    logger.info("Starting Flask + SocketIO backend at http://%s:%d", host, port)
    sio.run(flask_app, host=host, port=port, debug=debug, allow_unsafe_werkzeug=True)
