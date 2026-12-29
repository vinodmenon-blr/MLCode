from google.cloud import aiplatform

PROJECT_ID = "inceptionnet-tr-vin"
REGION = "us-central1"
BUCKET_NAME = f"{PROJECT_ID}-brain-tumor-ml"
REPO_NAME = "ml-containers"

TRAIN_IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPO_NAME}/yolo11-trainer:v1"
SERVE_IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPO_NAME}/yolo11-server:v1"

aiplatform.init(
    project=PROJECT_ID,
    location=REGION,
    staging_bucket=f"gs://{BUCKET_NAME}",
)

# 1. Define the Custom Container Training Job (paired with Serving Container)
job = aiplatform.CustomContainerTrainingJob(
    display_name="yolo11-transfer-learning-job",
    container_uri=TRAIN_IMAGE,
    model_serving_container_image_uri=SERVE_IMAGE,
    model_serving_container_predict_route="/predict",
    model_serving_container_health_route="/health",
    model_serving_container_ports=[8080],
)

# 2. Launch GPU Training & Auto-Register into Vertex AI Model Registry
model = job.run(
    args=[
        f"--base-weights=/gcs/inceptionnet-tr-vin-brain-tumor-ml/models/yolo11/yolo11s.pt",
        f"--data-yaml=/gcs/inceptionnet-tr-vin-brain-tumor-ml/datasets/content/traffic_violation_v2/dataset/data.yaml",
        "--epochs=50",
        "--batch-size=16",
        "--imgsz=640",
        "--freeze=10",
        "--lr0=0.001",
    ],
    model_display_name="yolo11-custom-detector",
    min_replica_count=1,
    max_replica_count=1,
    traffic_split={"0",100},
    machine_type="n1-standard-4",
    accelerator_type="NVIDIA_TESLA_T4",
    accelerator_count=1,
    base_output_dir=f"gs://inceptionnet-tr-vin-brain-tumor-ml/models/yolo11/training-artifacts",
    sync=True,
)

print(f"Registered Model Resource Name: {model.resource_name}")

# 3. Create Endpoint & Deploy the Transfer-Learned Model
endpoint = aiplatform.Endpoint.create(display_name="yolo11-video-detector-endpoint")

"""
In pipeline_orchestrator.py, the link happens implicitly through Vertex AI's managed AIP_MODEL_DIR
 $\rightarrow$ AIP_STORAGE_URI handoff a cross those three steps:
 1. During Training (job.run(...)):You pass 
 base_output_dir=f"gs://{BUCKET_NAME}/training-artifacts" and model_display_name="yolo11-custom-detector".
Vertex AI creates a unique model artifact folder inside base_output_dir 
(e.g., gs://<bucket>/training-artifacts/<job-id>/model/) and injects that exact GCS path into your 
training container via the AIP_MODEL_DIR environment variable.Your train.py writes best.pt into
 AIP_MODEL_DIR.
 2. Model Registration (model = job.run(...)):
- Because model_serving_container_image_uri=SERVE_IMAGE was configured on CustomContainerTrainingJob,
 Vertex AI automatically registers best.pt into Vertex AI Model Registry 
as soon as training finishes and returns the registered aiplatform.Model object (model).
-Inside Model Registry, that model object stores two pointers:model.uri $\rightarrow$ the GCS folder containing
 best.ptserving_container_image_uri $\rightarrow$ yolo11-server:v1
 3. During Deployment 
 (model.deploy(endpoint=endpoint, ...)):Calling model.deploy(endpoint=endpoint) 
 links that registered model (and its model.uri pointing to best.pt) to the endpoint.When Vertex AI boots 
 yolo11-server:v1 on the endpoint, it automatically sets AIP_STORAGE_URI to model.uri, 
 which predictor.py's @app.on_event("startup") reads to download best.pt.
"""

model.deploy(
    endpoint=endpoint,
    deployed_model_display_name="yolo11-custom-detector",
    machine_type="n1-standard-4",
    accelerator_type="NVIDIA_TESLA_T4",
    accelerator_count=1,
    min_replica_count=1,
    max_replica_count=3,
    traffic_percentage=100,
    sync=True,
)

print(f"Endpoint Ready! Endpoint ID: {endpoint.name}")
