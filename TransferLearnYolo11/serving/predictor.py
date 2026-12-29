import json
import logging
import os
import subprocess
import time
import uuid
from typing import List, Optional
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException
from google.cloud import storage
from pydantic import BaseModel
from ultralytics import YOLO


"""
from serving.violation_analyser import (
    Detection,
    FrameDetections,
    SceneConfig,
    TrafficViolationAnalyzer,
)
"""

# Configure structured JSON logging for Google Cloud Monitoring Log-Based Metrics
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("yolo11-predictor")

app = FastAPI(title="YOLO11 Video Object Detection Predictor")

storage_client = storage.Client()
model: Optional[YOLO] = None


class VideoInstance(BaseModel):
    video_uri: str                        # e.g., gs://bucket/uploads/clip.mp4
    conf_threshold: float = 0.15
    sample_stride: int = 1                # 1 = every frame, 5 = every 5th frame
    track_objects: bool = True            # True uses ByteTrack IDs across frames
    render_output_uri: str = "gs://inceptionnet-tr-vin-brain-tumor-ml/test_outputs/output_video.mp4"
 # Optional gs:// path for annotated video


class PredictRequest(BaseModel):
    instances: List[VideoInstance]


def download_from_gcs(gcs_uri: str, local_path: str):
    assert gcs_uri.startswith("gs://"), "URI must start with gs://"
    parts = gcs_uri[5:].split("/", 1)
    bucket = storage_client.bucket(parts[0])
    blob = bucket.blob(parts[1])
    blob.download_to_filename(local_path)


def upload_to_gcs(local_path: str, gcs_uri: str, content_type: str = "video/mp4"):
    parts = gcs_uri[5:].split("/", 1)
    bucket = storage_client.bucket(parts[0])
    blob = bucket.blob(parts[1])
    blob.upload_from_filename(local_path, content_type=content_type)


@app.on_event("startup")
def load_model():
    """Vertex AI sets AIP_STORAGE_URI to the GCS folder containing best.pt."""
    global model
    storage_uri = os.environ.get("AIP_STORAGE_URI", "")
    local_weights = "/tmp/best.pt"

    if storage_uri:
        #weights_uri = f"{storage_uri.rstrip('/')}/best.pt"
        weights_uri = "gs://inceptionnet-tr-vin-brain-tumor-ml/models/yolo11/yolo11s.pt"
        logger.info(json.dumps({"event": "loading_model", "uri": weights_uri}))
        download_from_gcs(weights_uri, local_weights)
    else:
        # Fallback for local testing
        local_weights = os.environ.get("LOCAL_WEIGHTS_PATH", "yolo11s.pt")

    model = YOLO(local_weights)
    # Warm up GPU
    logger.info(json.dumps({"event": "model_loaded", "classes": model.names}))


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy"}


@app.post("/predict")
def predict(request: PredictRequest):
    logger.info(json.dumps({"event": "predict_called"}))
    TRACKER_CONFIG = str(Path(__file__).resolve().parent / "custom_bytetrack.yaml")
    logger.info(f"TRACKER_CONFIG: {TRACKER_CONFIG}")

    if model is None:
        raise HTTPException(status_code=503, detail="Model not initialized")


    predictions = []

    for instance in request.instances:
        req_id = str(uuid.uuid4())
        in_path = f"/tmp/{req_id}_in.mp4"
        raw_out_path = f"/tmp/{req_id}_raw_out.mp4"
        h264_out_path = f"/tmp/{req_id}_h264_out.mp4"

        start_time = time.time()
        try:
            download_from_gcs(instance.video_uri, in_path)
            logger.info(f"Downloaded from {in_path}")

            cap = cv2.VideoCapture(in_path)
            if not cap.isOpened():
                raise HTTPException(status_code=400, detail=f"Cannot open video: {instance.video_uri}")

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            logger.info(f"fps: {fps}, width: {width}, height: {height}")

            writer = None
            logger.info(f"Writing to {h264_out_path}")
            logger.info(f"render output uri is {instance.render_output_uri}")
            if h264_out_path:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(raw_out_path, fourcc, fps / instance.sample_stride, (width, height))

            frame_idx = 0
            processed_frames = 0
            all_confidences = []
            class_counts = {}
            frame_detections = []

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % instance.sample_stride == 0:
                    logger.info(f"Processing frame {frame_idx}")
                    if instance.track_objects:
                        results = model.track(
                            frame, conf=instance.conf_threshold, persist=True, tracker=TRACKER_CONFIG, verbose=False
                        )[0]
                        logger.info(f"Tracking objects in frame {frame_idx}")
                    else:
                        results = model.predict(
                            frame, conf=instance.conf_threshold, verbose=False
                        )[0]

                    detections = []
                    if results.boxes is not None:
                        boxes_xyxy = results.boxes.xyxy.cpu().tolist()
                        logger.info(f"Found {len(boxes_xyxy)} boxes")
                        confs = results.boxes.conf.cpu().tolist()
                        cls_ids = results.boxes.cls.int().cpu().tolist()
                        logger.info(f"Found {len(cls_ids)} classes")
                        track_ids = (
                            results.boxes.id.int().cpu().tolist()
                            if results.boxes.id is not None
                            else [None] * len(cls_ids)
                        )
                        logger.info(f"Found {len(track_ids)} tracks")

                        for box, conf, cls_id, tid in zip(boxes_xyxy, confs, cls_ids, track_ids):
                            label = model.names[cls_id]
                            all_confidences.append(conf)
                            class_counts[label] = class_counts.get(label, 0) + 1
                            detections.append({
                                "track_id": tid,
                                "class_id": cls_id,
                                "label": label,
                                "confidence": round(conf, 4),
                                "bbox_xyxy": [round(coord, 2) for coord in box],
                            })
                            logger.info(
                                json.dumps(
                                    {
                                        "frame_id": frame_idx,
                                        "event": "frame_detections",
                                        "count": len(detections),
                                        "detections": detections,
                                    },
                                    default=str,
                                )
                            )

                    frame_detections.append({
                        "frame_index": frame_idx,
                        "timestamp_sec": round(frame_idx / fps, 3),
                        "objects": detections,
                    })

                    if writer is not None:
                        annotated_frame = results.plot()
                        writer.write(annotated_frame)
                        logger.info(f"Writing annotated frame {frame_idx}")

                    processed_frames += 1

                frame_idx += 1

            cap.release()
            if writer is not None:
                writer.release()
                # Transcode to browser-playable H.264
                subprocess.run(
                    ["ffmpeg", "-y", "-i", raw_out_path, "-vcodec", "libx264", "-pix_fmt", "yuv420p", h264_out_path],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                logger.info(f"ffmpeg encoding completed")
                upload_to_gcs(h264_out_path, instance.render_output_uri)
                logger.info("encoded file uploaded to gcs successfully")

            elapsed_sec = round(time.time() - start_time, 3)
            avg_conf = round(sum(all_confidences) / len(all_confidences), 4) if all_confidences else 0.0
            eff_fps = round(processed_frames / elapsed_sec, 2) if elapsed_sec > 0 else 0.0

           # analyzer = TrafficViolationAnalyzer(SceneConfig())
           # violation_report = analyzer.analyze(frame_detections)

            # Structured telemetry log for Cloud Monitoring
            logger.info(json.dumps({
                "metric_type": "yolo11_video_inference",
                "request_id": req_id,
                "frames_processed": processed_frames,
                "latency_sec": elapsed_sec,
                "effective_fps": eff_fps,
                "avg_confidence": avg_conf,
                "total_detections": len(all_confidences),
                "class_counts": class_counts,
            }))

            predictions.append({
                "request_id": req_id,
                "video_uri": instance.video_uri,
                "annotated_video_uri": instance.render_output_uri,
                "summary": {
                    "frames_processed": processed_frames,
                    "latency_sec": elapsed_sec,
                    "avg_confidence": avg_conf,
                    "class_counts": class_counts,
                },
                "frames": frame_detections,
            })

        finally:
            for p in (in_path, raw_out_path, h264_out_path):
                if os.path.exists(p):
                    os.remove(p)

    return {"predictions": predictions}

