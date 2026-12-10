"""
Vertex AI Custom Prediction Server (FastAPI) for Custom ResNet-50 Brain Tumor Classification.

Follows the Vertex AI Custom Container Contract:
- Listens on 0.0.0.0:$AIP_HTTP_PORT (default 8080)
- GET  $AIP_HEALTH_ROUTE  (default /health)  -> 200 when model is loaded
- POST $AIP_PREDICT_ROUTE (default /predict) -> accepts {"instances": [...]} and returns {"predictions": [...]}
- Downloads model.pt from $AIP_STORAGE_URI (gs://...) at startup and loads it into the custom ResNet50 model.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms

from ResNetNN import NORM_MEAN, NORM_STD, ResNet50

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

HEALTH_ROUTE = os.environ.get("AIP_HEALTH_ROUTE", "/health")
PREDICT_ROUTE = os.environ.get("AIP_PREDICT_ROUTE", "/predict")
HTTP_PORT = int(os.environ.get("AIP_HTTP_PORT", "8080"))


class ModelBundle:
    model: nn.Module | None = None
    class_names: List[str] = []
    transform: transforms.Compose | None = None
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


bundle = ModelBundle()

#download model from google blob store to container
def download_model_from_gcs(gcs_uri: str, dest_dir: Path) -> Path:
    from google.cloud import storage

    without_scheme = gcs_uri[len("gs://"):]
    parts = without_scheme.split("/", 1)
    bucket_name = parts[0]
    prefix = parts[1].strip("/") if len(parts) > 1 else ""

    client = storage.Client()
    bucket = client.bucket(bucket_name)

    dest_dir.mkdir(parents=True, exist_ok=True)
    blob_name = f"{prefix}/model.pt" if prefix else "model.pt"
    local_file = dest_dir / "model.pt"
    logger.info("Downloading gs://%s/%s -> %s", bucket_name, blob_name, local_file)
    bucket.blob(blob_name).download_to_filename(str(local_file))
    return local_file

#load the model
def load_model() -> None:
    storage_uri = os.environ.get("AIP_STORAGE_URI") or os.environ.get("MODEL_DIR", "./model_output")
    logger.info("Loading model artifacts from %s", storage_uri)

    if storage_uri.startswith("gs://"):
        model_path = download_model_from_gcs(storage_uri, Path(tempfile.mkdtemp()))
    else:
        model_path = Path(storage_uri) / "model.pt"

    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}")

    checkpoint = torch.load(model_path, map_location=bundle.device, weights_only=True)
    class_names: List[str] = checkpoint["class_names"]
    img_size: int = int(checkpoint.get("img_size", 224))
    dropout: float = float(checkpoint.get("dropout", 0.4))
    norm_mean: List[float] = checkpoint.get("norm_mean", NORM_MEAN)
    norm_std: List[float] = checkpoint.get("norm_std", NORM_STD)

    model = ResNet50(
        num_classes=len(class_names),
        in_channels=3,
        dropout=dropout,
        zero_init_residual=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(bundle.device)
    model.eval()

    bundle.model = model
    bundle.class_names = class_names
    #tranform the image as required
    bundle.transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std),
    ])
    logger.info("Custom ResNet-50 loaded on %s | classes=%s | img_size=%d", bundle.device, class_names, img_size)

"""
This defines FastAPI's startup and shutdown lifecycle handler (called a lifespan handler),
which is attached to the app on the next line via FastAPI(..., lifespan=lifespan).
"""
@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Custom ResNet-50 Brain Tumor Inference API", lifespan=lifespan)


class PredictRequest(BaseModel):
    instances: List[Any]


def decode_instance_to_tensor(instance: Any) -> torch.Tensor:
    if isinstance(instance, dict):
        b64_str = instance.get("image_b64") or instance.get("b64") or instance.get("content")
    elif isinstance(instance, str):
        b64_str = instance
    else:
        b64_str = None

    if not b64_str or not isinstance(b64_str, str):
        raise ValueError("Each instance must be a base64 string or dict with key 'image_b64' (or 'b64').")

    raw_bytes = base64.b64decode(b64_str)
    image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    assert bundle.transform is not None
    return bundle.transform(image)

"""
/health get request handling
"""
@app.get(HEALTH_ROUTE)
def health() -> Dict[str, str]:
    if bundle.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return {"status": "healthy"}

"""
/predict POST request handling 
"""
@app.post(PREDICT_ROUTE)
def predict(request: PredictRequest) -> Dict[str, List[Dict[str, Any]]]:
    if bundle.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not request.instances:
        raise HTTPException(status_code=400, detail="'instances' must be a non-empty list")

    try:
        tensors = [decode_instance_to_tensor(inst) for inst in request.instances]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc
    """
    This line combines all decoded input images for classification from the HTTP request 
    into a single 4D batch tensor and moves it to the model's compute device (GPU or CPU)
    """
    batch = torch.stack(tensors, dim=0).to(bundle.device)
    with torch.no_grad():
        #Infer from model
        logits = bundle.model(batch)
        #convert logits to class level probabilities using softmax
        probs = torch.softmax(logits, dim=1).cpu().tolist()

    predictions: List[Dict[str, Any]] = []
    for row in probs:
        best_idx = max(range(len(row)), key=lambda i: row[i])
        predictions.append({
            "predicted_class": bundle.class_names[best_idx],
            "confidence": round(row[best_idx], 6),
            "probabilities": {
                cls_name: round(p, 6) for cls_name, p in zip(bundle.class_names, row)
            },
        })

    return {"predictions": predictions}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=HTTP_PORT)
