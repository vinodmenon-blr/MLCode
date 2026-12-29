import argparse
import os
import shutil
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-weights", type=str, required=True, help="GCS FUSE path to yolo11s.pt")
    parser.add_argument("--data-yaml", type=str, required=True, help="GCS FUSE path to data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--freeze", type=int, default=10, help="Number of backbone layers to freeze")
    parser.add_argument("--lr0", type=float, default=0.001)
    args = parser.parse_args()

    # Load pretrained YOLO11 weights (from Hugging Face staged in GCS)
    model = YOLO(args.base_weights)

    """
    ***************************************************************************************************
    EARLY STOP
    Suppose you set epochs=100, patience=15:

    Your model achieves its best validation score at epoch 40.
    If epochs 41–55 all fail to beat epoch 40's score, training stops early at epoch 55 
    instead of running all the way to 100.
    If epoch 48 does beat epoch 40's score, the patience counter resets to 0 and training continues.
    
    Why it's used
    Saves time and GPU compute once the model stops learning anything useful.
    Reduces overfitting by stopping before the model starts memorizing the training set.
    **************************************************************************************************
    
    """

    # Run transfer learning
    results = model.train(
        data=args.data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch_size,
        freeze=args.freeze,      # Freezes early backbone layers for small-dataset transfer learning
        lr0=args.lr0,
        patience=15,             # Early stopping
        project="/tmp/yolo_runs",
        name="transfer_run",
        exist_ok=True,
    )

    # Validate fine-tuned model
    metrics = model.val()
    print(f"Validation mAP50: {metrics.box.map50:.4f}, mAP50-95: {metrics.box.map:.4f}")

    # Export best weights to Vertex AI's AIP_MODEL_DIR so Model Registry picks it up
    best_weights = Path("/tmp/yolo_runs/transfer_run/weights/best.pt")
    aip_model_dir = os.environ.get("AIP_MODEL_DIR", "")

    if aip_model_dir.startswith("gs://"):
        fuse_model_dir = Path(aip_model_dir.replace("gs://", "/gcs/"))
        fuse_model_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, fuse_model_dir / "best.pt")
        print(f"Saved fine-tuned weights to {fuse_model_dir / 'best.pt'}")
    else:
        os.makedirs("./output_model", exist_ok=True)
        shutil.copy2(best_weights, "./output_model/best.pt")


if __name__ == "__main__":
    main()
