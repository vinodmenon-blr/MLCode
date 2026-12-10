"""
Lightweight Web Server for GCP Cloud Run that hosts index.html (MRI Scan Classifier)
and securely proxies POST /api/predict to your Vertex AI HTTPS Endpoint using
Google Cloud Application Default Credentials (no tokens exposed to the browser, no CORS issues).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict

import google.auth
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from google.auth.transport.requests import Request
from pydantic import BaseModel
import uvicorn

APP_DIR = Path(__file__).resolve().parent
INDEX_HTML = APP_DIR / "index.html"

VERTEX_PROJECT_ID = os.environ.get("VERTEX_PROJECT_ID", "inceptionnet-tr-vin")
VERTEX_REGION = os.environ.get("VERTEX_REGION", "us-central1")
VERTEX_ENDPOINT_ID = os.environ.get("VERTEX_ENDPOINT_ID", "6026903168665780224")
# Optional override for local testing (e.g., http://localhost:8080/predict)
DIRECT_INFERENCE_URL = os.environ.get("DIRECT_INFERENCE_URL", "")

app = FastAPI(title="MRI Scan Classifier Web Server")


class PredictPayload(BaseModel):
    instances: list[Any]


def get_gcp_access_token() -> str:
    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    credentials.refresh(Request())
    return credentials.token


@app.get("/")
def serve_frontend() -> FileResponse:
    return FileResponse(INDEX_HTML, media_type="text/html")


@app.get("/healthz")
def healthz() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/predict")
def proxy_predict(payload: PredictPayload) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}

    if DIRECT_INFERENCE_URL:
        target_url = DIRECT_INFERENCE_URL
    else:
        if not VERTEX_PROJECT_ID or not VERTEX_ENDPOINT_ID:
            raise HTTPException(
                status_code=500,
                detail="Server misconfigured: set VERTEX_PROJECT_ID and VERTEX_ENDPOINT_ID env vars.",
            )
        target_url = (
            f"https://{VERTEX_REGION}-aiplatform.googleapis.com/v1/"
            f"projects/{VERTEX_PROJECT_ID}/locations/{VERTEX_REGION}/"
            f"endpoints/{VERTEX_ENDPOINT_ID}:predict"
        )
        headers["Authorization"] = f"Bearer {get_gcp_access_token()}"

    req = urllib.request.Request(
        target_url,
        data=json.dumps({"instances": payload.instances}).encode("utf-8"),
        method="POST",
        headers=headers,
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise HTTPException(status_code=exc.code, detail=body) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Inference request failed: {exc}") from exc


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
