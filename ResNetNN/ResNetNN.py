"""
Custom ResNet-50 (Built & Trained From Scratch) for Brain Tumor MRI Classification on Vertex AI.

Architecture (He et al., 2015 - ResNet-50 v1.5):
- Stem: 7x7 Conv (stride 2) -> BN -> ReLU -> 3x3 MaxPool (stride 2)
- 4 Residual Bottleneck Stages: [3, 4, 6, 3] blocks (50 weighted layers total)
- Global Average Pooling -> Dropout -> Linear Classifier
- Kaiming He initialization + zero-initialized final BN in each residual block

Training & Vertex AI features:
- Zero pretrained weights; trained end-to-end from random initialization.
- Supports local directories, /gcs/... FUSE paths, or gs:// URIs (folder or .zip archive).
- Linear LR warmup + Cosine Annealing, AdamW, gradient clipping, label smoothing, and GPU AMP.
- Automatically uploads model.pt, class_names.json, and metrics.json to GCS (--model-dir / AIP_MODEL_DIR).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)




class Bottleneck(nn.Module):
    """
    ResNet-50 Bottleneck residual block (1x1 -> 3x3 -> 1x1).
    Uses ResNet v1.5 convention where spatial downsampling (stride) occurs in the 3x3 conv.
    """

    expansion: int = 4

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        out_channels = mid_channels * self.expansion

        ##squeeze layer
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)

        self.conv2 = nn.Conv2d(
            mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(mid_channels)

        #expansion layer
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.relu(out + identity)
        return out


class ResNet50(nn.Module):
    """
    Custom ResNet-50 built from scratch with [3, 4, 6, 3] Bottleneck blocks:
      1 (stem conv) + 3*(3 + 4 + 6 + 3) (bottleneck convs) + 1 (fc) = 50 layers.
    """

    def __init__(
        self,
        num_classes: int = 4,
        in_channels: int = 3,
        dropout: float = 0.4,
        zero_init_residual: bool = True,
    ) -> None:
        super().__init__()
        self.current_channels = 64

        # Initial layers before the residual blocks (stem conv)
        self.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Residual blocks in 4 stages. Each stage has multiple residual blocks
        self.layer1 = self._make_stage(mid_channels=64, num_blocks=3, stride=1)   # out: 256
        self.layer2 = self._make_stage(mid_channels=128, num_blocks=4, stride=2)  # out: 512
        self.layer3 = self._make_stage(mid_channels=256, num_blocks=6, stride=2)  # out: 1024
        self.layer4 = self._make_stage(mid_channels=512, num_blocks=3, stride=2)  # out: 2048

        # Classification Head
        #Adaptive means it adapts the pool size based on the input dimensions received
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(512 * Bottleneck.expansion, num_classes)

        self._init_weights(zero_init_residual=zero_init_residual)

    def _make_stage(self, mid_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        out_channels = mid_channels * Bottleneck.expansion
        downsample = None

        """
            if the skip connection output is not matching the number of channels from the bottleneck
            then skip connection will be a convolution block connection so adjust the input channels
            to that matches with the output of the bottleneck
        """
        if stride != 1 or self.current_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.current_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

        """
            This is a sequence of bottlenecks added to the stage. downdample could be identity block
            or conv block based on the situation on channel matching or mismatching
            Mid channels here is the number of channels after the squeeze which is the 
            1x1 conv layer in the bottleneck.
        """
        blocks: List[nn.Module] = [
            Bottleneck(
                in_channels=self.current_channels,
                mid_channels=mid_channels,
                stride=stride,
                downsample=downsample,
            )
        ]
        self.current_channels = out_channels

        for _ in range(1, num_blocks):
            blocks.append(
                Bottleneck(
                    in_channels=self.current_channels,
                    mid_channels=mid_channels,
                    stride=1,
                    downsample=None,
                )
            )

        return nn.Sequential(*blocks)

    def _init_weights(self, zero_init_residual: bool) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                """
                Initialisation of weights ie values in the kernels for Conv layers will be
                using Kaimin/He initialisation with relu applied for non linearity. What mode="fan_out" 
                means For a Conv2d weight tensor of shape (C_out, C_in, kernel_h, kernel_w):
                •
                fan_in  = C_in * kernel_h * kernel_w  (keeps activation variance stable in the forward pass)
                •
                fan_out = C_out * kernel_h * kernel_w (keeps gradient variance stable in the backward pass)
                ResNet uses mode="fan_out" because BatchNorm already stabilizes forward activations, 
                while fan_out keeps backward gradients well-scaled across deep layers.
                """
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                """
                Initialisation of weights and bias for batch norm layers
                """
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                """
                Initialisation of weights and bias for fully connected layers
                """
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

        # Zero-initialize the last BN in each bottleneck so each block starts as identity
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.zeros_(m.bn3.weight)


    #forward propagation
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


#parse the uri for google storage bucket
def parse_gcs_uri(uri: str) -> Tuple[str, str]:
    """Split 'gs://bucket/path/to/obj' into ('bucket', 'path/to/obj')."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got: {uri}")
    without_scheme = uri[len("gs://"):]
    parts = without_scheme.split("/", 1)
    bucket_name = parts[0]
    prefix = parts[1].strip("/") if len(parts) > 1 else ""
    return bucket_name, prefix

"""
    Data set used for training will be a zip in a cloud blob storage
    It has to be downloaded to the container so that the training
    has access to it
"""
def download_gcs_data(gcs_uri: str, local_root: Path) -> Path:

    from google.cloud import storage

    bucket_name, prefix = parse_gcs_uri(gcs_uri)
    client = storage.Client()
    bucket = client.bucket(bucket_name)

    local_root.mkdir(parents=True, exist_ok=True)

    # Case 1: Single .zip archive in GCS (fastest for thousands of MRI images)
    if prefix.endswith(".zip"):
        zip_path = local_root / Path(prefix).name
        logger.info("Downloading dataset archive %s -> %s", gcs_uri, zip_path)
        bucket.blob(prefix).download_to_filename(str(zip_path))

        extract_dir = local_root / "extracted"
        logger.info("Extracting %s -> %s", zip_path, extract_dir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        return extract_dir

    # Case 2: Directory prefix in GCS
    search_prefix = f"{prefix}/" if prefix else ""
    blobs = list(client.list_blobs(bucket_name, prefix=search_prefix))
    if not blobs:
        raise FileNotFoundError(f"No objects found under {gcs_uri}")

    logger.info("Downloading %d files from %s -> %s", len(blobs), gcs_uri, local_root)
    for blob in blobs:
        if blob.name.endswith("/"):
            continue
        rel_path = blob.name[len(search_prefix):] if search_prefix else blob.name
        dest_file = local_root / rel_path
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(dest_file))

    return local_root

#This it to upload outcome of model which will the trained model to the
#blob storage for future use
def upload_directory_to_gcs(local_dir: Path, gcs_uri: str) -> None:
    from google.cloud import storage

    bucket_name, prefix = parse_gcs_uri(gcs_uri)
    client = storage.Client()
    bucket = client.bucket(bucket_name)

    for file_path in local_dir.rglob("*"):
        if not file_path.is_file():
            continue
        rel_posix = file_path.relative_to(local_dir).as_posix()
        blob_name = f"{prefix}/{rel_posix}" if prefix else rel_posix
        logger.info("Uploading %s -> gs://%s/%s", file_path, bucket_name, blob_name)
        bucket.blob(blob_name).upload_from_filename(str(file_path))

#Once unzip of the data set is done we will have to have paths to training
# and test data sets
def resolve_train_test_dirs(root: Path) -> Tuple[Path, Path | None]:
    train_candidates = ("Training", "training", "train", "Train")
    test_candidates = ("Testing", "testing", "test", "Test")

    def find_subdir(base: Path, names: Tuple[str, ...]) -> Path | None:
        for name in names:
            candidate = base / name
            if candidate.is_dir():
                return candidate
        return None

    search_bases = [root] + [p for p in root.iterdir() if p.is_dir()]
    for base in search_bases:
        train_dir = find_subdir(base, train_candidates)
        if train_dir is not None:
            test_dir = find_subdir(base, test_candidates)
            return train_dir, test_dir

    return root, None


# ---------------------------------------------------------------------------
# Data Pipeline
# ---------------------------------------------------------------------------

NORM_MEAN = [0.5, 0.5, 0.5]
NORM_STD = [0.5, 0.5, 0.5]


def seed_everything(seed: int) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

#This is Data augmentation where we are generating more samples out the existing
#dataset which will help in reduction of overfitting
def build_transforms(img_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])
    return train_tf, eval_tf

#batch loaders of training data set
def create_dataloaders(
    train_dir: Path,
    test_dir: Path | None,
    img_size: int,
    batch_size: int,
    val_split: float,
    num_workers: int,
    seed: int,
) -> Tuple[DataLoader, DataLoader, DataLoader | None, List[str]]:
    from sklearn.model_selection import train_test_split

    train_tf, eval_tf = build_transforms(img_size)

    # Separate ImageFolder instances ensure train & val apply independent transforms
    full_train_ds = datasets.ImageFolder(root=str(train_dir), transform=train_tf)
    full_val_ds = datasets.ImageFolder(root=str(train_dir), transform=eval_tf)
    class_names = full_train_ds.classes

    indices = list(range(len(full_train_ds)))
    targets = full_train_ds.targets
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_split,
        random_state=seed,
        stratify=targets,
    )

    train_subset = Subset(full_train_ds, train_idx)
    val_subset = Subset(full_val_ds, val_idx)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,  # keeps BatchNorm statistics stable when training from scratch
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = None
    if test_dir is not None and test_dir.is_dir():
        test_ds = datasets.ImageFolder(root=str(test_dir), transform=eval_tf)
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    logger.info(
        "Dataset ready | classes=%s | train=%d | val=%d | test=%d",
        class_names,
        len(train_subset),
        len(val_subset),
        len(test_loader.dataset) if test_loader else 0,
    )
    return train_loader, val_loader, test_loader, class_names

#Training of the model with multiple epochs which each epoch having
#multiple mini batch gradient descent
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    max_grad_norm: float = 1.0,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        """
        These two lines handle gradient scaling for Automatic Mixed Precision (AMP) training on 
        GPU using torch.amp.GradScaler. Why this is needed: When training on GPU with autocast enabled, 
        many operations run in float16 (16-bit) instead of float32 to run faster and use less GPU memory. 
        However, float16 has a small numerical range, so very small gradients can underflow (round down to 0.0), 
        causing layers to stop learning.
        1.
        scaler.scale(loss).backward()
        •
        Multiplies the loss by a large scale factor (for example 65536) before running backpropagation (.backward()).
        •
        By the chain rule, all computed gradients are also multiplied by that scale factor.
        •
        This shifts tiny gradients up into float16's safe numeric range so they do not underflow to zero.
        2.
        scaler.unscale_(optimizer)
        •
        Divides all parameter gradients in-place by that same scale factor to restore their true 
        magnitudes before the very next line runs gradient clipping (clip_grad_norm_).
        •
        Why it must happen before clipping: If gradients were still scaled by 65536, 
        clip_grad_norm_(..., max_norm=1.0) would clip the inflated numbers instead of the true gradients.
        •
        It also checks if any gradient overflowed to inf or NaN. If so, scaler.step(optimizer) 
        safely skips updating the weights on that step, and scaler.update() automatically lowers the 
        scale factor for future steps.
        """

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        """
            Gradient clipping is done to avoid exploding gradients because it will lead to
            destabilisng the training
        """
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        """
        These two lines finish the mixed-precision (AMP) optimization step safely and adjust the 
        gradient scale factor for the next batch:
        1.
        scaler.step(optimizer)
        •
        Checks whether any gradients overflowed to inf or NaN during unscaling (if unscale_ had 
        not been called earlier, scaler.step would also unscale automatically).
        •
        If all gradients are finite (valid numbers): it runs optimizer.step() to update the model weights.
        •
        If any gradient is inf or NaN: it skips optimizer.step() so corrupted values do not 
        ruin the model weights.
        2.
        scaler.update()
        •
        Dynamically adjusts the scale factor used by GradScaler for the next iteration:
        ◦
        If an overflow (inf/NaN) occurred on this step: it cuts the scale factor in half 
        (backoff_factor = 0.5 by default) so the next step is less likely to overflow.
        ◦
        If no overflow has occurred for many consecutive steps (growth_interval = 2000 by default): 
        it doubles the scale factor (growth_factor = 2.0 by default) to keep small float16 gradients 
        well above underflow.
        """
        scaler.step(optimizer)
        scaler.update()

        batch_n = labels.size(0)
        running_loss += loss.item() * batch_n
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_n

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float, float, List[int], List[int]]:
    from sklearn.metrics import f1_score

    model.eval()
    running_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        running_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    total = max(len(all_labels), 1)
    avg_loss = running_loss / total
    acc = sum(p == y for p, y in zip(all_preds, all_labels)) / total
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro"))
    return avg_loss, acc, macro_f1, all_labels, all_preds

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train custom ResNet-50 from scratch for Brain Tumor MRI Classification on Vertex AI"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to dataset: local dir, /gcs/... FUSE path, gs://bucket/folder, or gs://bucket/dataset.zip",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("AIP_MODEL_DIR", "./model_output"),
        help="Output destination for trained model artifacts (defaults to AIP_MODEL_DIR on Vertex AI).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Total training epochs from scratch.")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Linear LR warmup epochs.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    from sklearn.metrics import classification_report

    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    logger.info("Using device=%s | AMP=%s", device, use_amp)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        # 1. Resolve dataset location
        if args.data_dir.startswith("gs://"):
            local_data_root = download_gcs_data(args.data_dir, tmp_path / "data")
        else:
            local_data_root = Path(args.data_dir)

        train_dir, test_dir = resolve_train_test_dirs(local_data_root)
        logger.info("Resolved train_dir=%s | test_dir=%s", train_dir, test_dir)

        #data loaders for training, validation and test data
        train_loader, val_loader, test_loader, class_names = create_dataloaders(
            train_dir=train_dir,
            test_dir=test_dir,
            img_size=args.img_size,
            batch_size=args.batch_size,
            val_split=args.val_split,
            num_workers=args.num_workers,
            seed=args.seed,
        )

        # 2. Build custom ResNet-50 from scratch (no pretrained weights)
        model = ResNet50(
            num_classes=len(class_names),
            in_channels=3,
            dropout=args.dropout,
            zero_init_residual=True,
        ).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        logger.info("Initialized custom ResNet-50 from scratch | parameters=%s", f"{total_params:,}")

        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

        warmup_epochs = max(0, min(args.warmup_epochs, args.epochs - 1))
        if warmup_epochs > 0:
            #For warm up epochs linear learning rate used
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
            )
            """
            For others LR is gradually brought down using cosine annealing
            Cosine annealing is a learning rate schedule that smoothly lowers the learning rate from a peak value down to a minimum value following the curve of the first half of a cosine wave (from 0 to pi).
            1.
            Formula lr(t) = eta_min + 0.5 * (lr_max - eta_min) * (1 + cos(pi * t / T_max))
            Where:
            •
            t       = current epoch (0 to T_max)
            •
            T_max   = total number of decay epochs
            •
            lr_max  = peak (starting) learning rate (0.001 in ResNetNN.py)
            •
            eta_min = final minimum learning rate (0.000001 in ResNetNN.py)
            """
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - warmup_epochs, eta_min=1e-6
            )
            scheduler: torch.optim.lr_scheduler.LRScheduler = (
                torch.optim.lr_scheduler.SequentialLR(
                    optimizer,
                    schedulers=[warmup_sched, cosine_sched],
                    milestones=[warmup_epochs],
                )
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs, eta_min=1e-6
            )

        # 3. Training loop with best-model checkpointing
        best_val_f1 = -1.0
        best_val_acc = 0.0
        best_state_dict = None
        history: List[Dict[str, float]] = []

        for epoch in range(1, args.epochs + 1):
            current_lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device, use_amp
            )
            val_loss, val_acc, val_f1, _, _ = evaluate(
                model, val_loader, criterion, device, use_amp
            )
            scheduler.step()

            logger.info(
                "Epoch %02d/%02d | lr=%.6f | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f val_f1=%.4f",
                epoch,
                args.epochs,
                current_lr,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                val_f1,
            )
            history.append({
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1": val_f1,
            })

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_acc = val_acc
                best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # 4. Evaluate best checkpoint on held-out test set (if present)
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        metrics: Dict[str, object] = {
            "arch": "custom_resnet50_from_scratch",
            "total_params": total_params,
            "best_val_acc": best_val_acc,
            "best_val_macro_f1": best_val_f1,
            "class_names": class_names,
            "history": history,
        }

        if test_loader is not None:
            test_loss, test_acc, test_f1, y_true, y_pred = evaluate(
                model, test_loader, criterion, device, use_amp
            )
            report = classification_report(
                y_true, y_pred, target_names=class_names, output_dict=True
            )
            logger.info(
                "Test Results | loss=%.4f acc=%.4f macro_f1=%.4f\n%s",
                test_loss,
                test_acc,
                test_f1,
                classification_report(y_true, y_pred, target_names=class_names),
            )
            metrics["test_loss"] = test_loss
            metrics["test_acc"] = test_acc
            metrics["test_macro_f1"] = test_f1
            metrics["test_classification_report"] = report

        # 5. Save artifacts locally then upload to GCS if --model-dir is gs://
        is_gcs_output = args.model_dir.startswith("gs://")
        local_export_dir = (tmp_path / "export") if is_gcs_output else Path(args.model_dir)
        local_export_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "arch": "custom_resnet50",
            "img_size": args.img_size,
            "dropout": args.dropout,
            "norm_mean": NORM_MEAN,
            "norm_std": NORM_STD,
            "class_names": class_names,
            "state_dict": best_state_dict or model.state_dict(),
        }
        #save model
        torch.save(checkpoint, local_export_dir / "model.pt")

        #dump metrics
        with open(local_export_dir / "class_names.json", "w", encoding="utf-8") as f:
            json.dump(class_names, f, indent=2)

        with open(local_export_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        logger.info("Saved model artifacts to %s", local_export_dir)

        if is_gcs_output:
            #upload the trained model to google blob store for future use
            upload_directory_to_gcs(local_export_dir, args.model_dir)
            logger.info("Successfully uploaded trained model to %s", args.model_dir)


if __name__ == "__main__":
    main()
