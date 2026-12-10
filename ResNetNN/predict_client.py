"""
Client script to call a deployed Vertex AI HTTPS Endpoint with a local Brain MRI image.

Usage:
    python predict_client.py \
        --project YOUR_PROJECT_ID \
        --region us-central1 \
        --endpoint-id 1234567890123456789 \
        --image path/to/mri_scan.jpg
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import urllib.request
from pathlib import Path


def get_access_token() -> str:
    return subprocess.check_output(
        ["gcloud", "auth", "print-access-token"],
        text=True,
        shell=(Path("C:/").exists()),
    ).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Vertex AI ResNet-50 HTTPS Endpoint")
    parser.add_argument("--project", required=True, help="GCP Project ID")
    parser.add_argument("--region", default="us-central1", help="Vertex AI region")
    parser.add_argument("--endpoint-id", required=True, help="Vertex AI Endpoint numeric ID")
    parser.add_argument("--image", required=True, help="Path to local MRI image file")
    args = parser.parse_args()

    img_bytes = Path(args.image).read_bytes()
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")

    url = (
        f"https://{args.region}-aiplatform.googleapis.com/v1/"
        f"projects/{args.project}/locations/{args.region}/endpoints/{args.endpoint_id}:predict"
    )
    payload = json.dumps({"instances": [{"image_b64": img_b64}]}).encode("utf-8")

    token = get_access_token()
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )

    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
