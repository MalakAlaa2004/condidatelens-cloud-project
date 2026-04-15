"""Entrypoint to run CandidateLens backend API.

If FastAPI is available, runs uvicorn.
Otherwise runs Flask fallback for Python runtime compatibility.
"""
from __future__ import annotations

import os

from backend_inference_api import FASTAPI_ENABLED, app, flask_app


if __name__ == "__main__":
    host = os.getenv("BACKEND_HOST", "0.0.0.0")
    port = int(os.getenv("BACKEND_PORT", "8000"))

    if FASTAPI_ENABLED:
        import uvicorn

        uvicorn.run(app, host=host, port=port, reload=False)
    else:
        flask_app.run(host=host, port=port, debug=False)
