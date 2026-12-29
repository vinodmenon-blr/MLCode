import storage
from huggingface_hub import hf_hub_download
from google.cloud import storage

BUCKET_NAME = "inceptionnet-tr-vin-brain-tumor-ml"
MODEL_FILE = "yolo11s.pt"

# 1. Download from Hugging Face
local_path = hf_hub_download(repo_id="Ultralytics/YOLO11", filename=MODEL_FILE)
print(local_path)
