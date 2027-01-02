"""AMP-Enabled Training Engine for Industrial Surface Defect Semantic Segmentation.

Trains U-Net models with Automatic Mixed Precision (AMP), monitors foreground IoU and
Dice score, manages learning rate schedules, and saves best model checkpoints.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from src.checkpoint_io import save_checkpoint_atomic
from src.dataset import (
    SurfaceDefectDataset,
    get_training_transforms,
    get_validation_transforms,
    prepare_dataset_splits,
)
from src.history_io import save_training_history_atomic
from src.losses import get_loss_function
from src.metrics import FOREGROUND_METRIC_VERSION, ForegroundConfusion
from src.model import build_unet_model, count_parameters

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_batch_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> Tuple[float, float, float, float]:
    """Legacy smoothed per-batch metric retained for compatibility and smoke tests.

    Do not average these scores across batches for evaluation; use ForegroundConfusion.

    Args:
        logits: Raw logits tensor of shape (B, 1, H, W).
        targets: Binary ground truth tensor of shape (B, 1, H, W).
        threshold: Classification probability threshold.
        eps: Epsilon term to prevent division by zero.

    Returns:
        Tuple[float, float, float, float]: (mean_iou, mean_dice, precision, recall).
    """
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    targets = targets.float()

    # Flatten tensors
    preds_flat = preds.view(-1)
    targets_flat = targets.view(-1)

    tp = (preds_flat * targets_flat).sum().item()
    fp = (preds_flat * (1.0 - targets_flat)).sum().item()
    fn = ((1.0 - preds_flat) * targets_flat).sum().item()

    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)

    return iou, dice, precision, recall


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[float, float, float]:
    """Execute one training epoch with Automatic Mixed Precision.

    Args:
        model: PyTorch segmentation model.
        loader: Training DataLoader.
        optimizer: AdamW optimizer.
        criterion: Configured loss function.
        scaler: PyTorch GradScaler.
        device: Target torch device.
        use_amp: Whether to enable AMP autocasting.

    Returns:
        Tuple[float, float, float]: (avg_loss, pixel_micro_iou, pixel_micro_dice).
    """
    model.train()
    running_loss = 0.0
    confusion = ForegroundConfusion()
    num_batches = 0

    pbar = tqdm(loader, desc="Training Batch", leave=False)
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks)

        batch_confusion = ForegroundConfusion.from_logits(logits.detach(), masks)
        batch_iou, batch_dice, _, _ = batch_confusion.scores()
        confusion += batch_confusion

        if use_amp and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        num_batches += 1

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "iou": f"{batch_iou:.4f}",
            "dice": f"{batch_dice:.4f}",
        })

    iou, dice, _, _ = confusion.scores()
    return running_loss / num_batches, iou, dice


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[float, float, float, float, float]:
    """Evaluate model on validation or test dataset.

    Args:
        model: PyTorch segmentation model.
        loader: Validation/Test DataLoader.
        criterion: Configured loss function.
        device: Target torch device.
        use_amp: Whether to use AMP during evaluation.

    Returns:
        Tuple[float, float, float, float, float]: (avg_loss, pixel_micro_iou,
        pixel_micro_dice, pixel_micro_precision, pixel_micro_recall).
    """
    model.eval()
    running_loss = 0.0
    confusion = ForegroundConfusion()
    num_batches = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with autocast(enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks)

        confusion += ForegroundConfusion.from_logits(logits, masks)
        running_loss += loss.item()
        num_batches += 1

    iou, dice, prec, rec = confusion.scores()
    return running_loss / num_batches, iou, dice, prec, rec


def train_pipeline(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Execute end-to-end model training and checkpointing pipeline.

    Args:
        config_path: Filepath to YAML configuration file.

    Returns:
        Dict[str, Any]: Training history dictionary.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 1. Device & Seeds
    seed = int(config.get("dataset", {}).get("random_seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    requested_device = config.get("training", {}).get("device", "cuda")
    device = torch.device(requested_device if torch.cuda.is_available() and requested_device == "cuda" else "cpu")
    logger.info("Operating on compute device: %s", device)

    # 2. Data Preparation & Transforms
    raw_dir = config.get("dataset", {}).get("raw_dir", "data/raw")
    processed_dir = config.get("dataset", {}).get("processed_dir", "data/processed")
    img_size = tuple(config.get("dataset", {}).get("image_size", [256, 256]))

    splits = prepare_dataset_splits(
        data_dir=raw_dir,
        output_dir=processed_dir,
        seed=seed,
    )

    train_tf = get_training_transforms(image_size=img_size)
    val_tf = get_validation_transforms(image_size=img_size)

    train_ds = SurfaceDefectDataset(splits["train"][0], splits["train"][1], transform=train_tf)
    val_ds = SurfaceDefectDataset(splits["val"][0], splits["val"][1], transform=val_tf)

    batch_size = int(config.get("training", {}).get("batch_size", 16))
    num_workers = int(config.get("training", {}).get("num_workers", 2 if os.name == "nt" else 4))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) > batch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # 3. Model Architecture
    model_cfg = config.get("model", {})
    encoder_name = model_cfg.get("encoder_name", "resnet34")
    encoder_weights = model_cfg.get("encoder_weights", "imagenet")
    in_channels = int(model_cfg.get("in_channels", 3))
    classes = int(model_cfg.get("classes", 1))

    model = build_unet_model(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=None,
    ).to(device)

    total_params, trainable_params = count_parameters(model)
    logger.info("Model Parameters: Total = %d, Trainable = %d", total_params, trainable_params)

    # 4. Loss, Optimizer, Scaler, Scheduler
    criterion = get_loss_function(config)
    lr = float(config.get("training", {}).get("optimizer", {}).get("lr", 1e-4))
    weight_decay = float(config.get("training", {}).get("optimizer", {}).get("weight_decay", 1e-5))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    epochs = int(config.get("training", {}).get("epochs", 30))
    sched_cfg = config.get("training", {}).get("scheduler", {})
    sched_name = sched_cfg.get("name", "CosineAnnealingLR")

    if sched_name == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=float(sched_cfg.get("min_lr", 1e-6))
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=float(sched_cfg.get("factor", 0.5)), patience=int(sched_cfg.get("patience", 3))
        )

    use_amp = bool(config.get("training", {}).get("amp", True)) and (device.type == "cuda")
    scaler = GradScaler(enabled=use_amp)

    # 5. Checkpoint Directory
    ckpt_dir = config.get("training", {}).get("checkpoint_dir", "checkpoints")
    ckpt_name = config.get("training", {}).get("checkpoint_name", "best_unet_resnet34.pth")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, ckpt_name)

    best_val_dice = -1.0
    history: Dict[str, Any] = {
        "foreground_metric_version": FOREGROUND_METRIC_VERSION,
        "train_loss": [],
        "val_loss": [],
        "train_iou": [],
        "val_iou": [],
        "train_dice": [],
        "val_dice": [],
        "learning_rates": [],
    }

    # 6. Training Loop
    logger.info("Starting training loop for %d epochs (metrics: %s)...", epochs, FOREGROUND_METRIC_VERSION)
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        train_loss, train_iou, train_dice = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, use_amp=use_amp
        )
        val_loss, val_iou, val_dice, val_prec, val_rec = validate(
            model, val_loader, criterion, device, use_amp=use_amp
        )

        current_lr = optimizer.param_groups[0]["lr"]
        if sched_name == "CosineAnnealingLR":
            scheduler.step()
        else:
            scheduler.step(val_dice)

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_iou"].append(float(train_iou))
        history["val_iou"].append(float(val_iou))
        history["train_dice"].append(float(train_dice))
        history["val_dice"].append(float(val_dice))
        history["learning_rates"].append(float(current_lr))

        epoch_duration = time.time() - epoch_start
        logger.info(
            "Epoch [%02d/%02d] (%.1fs) | Train Loss: %.4f, IoU: %.4f, Dice: %.4f | "
            "Val Loss: %.4f, IoU: %.4f, Dice: %.4f, Prec: %.4f, Rec: %.4f | LR: %.2e",
            epoch, epochs, epoch_duration, train_loss, train_iou, train_dice,
            val_loss, val_iou, val_dice, val_prec, val_rec, current_lr
        )

        # Checkpointing best model
        if val_dice > best_val_dice:
            save_checkpoint_atomic({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_dice": val_dice,
                "foreground_metric_version": FOREGROUND_METRIC_VERSION,
                "val_iou": val_iou,
                "config": config,
            }, best_ckpt_path)
            best_val_dice = val_dice
            logger.info("--> Checkpoint saved: New best Val Dice = %.4f to %s", best_val_dice, best_ckpt_path)

    total_time = time.time() - start_time
    logger.info("Training completed in %.2f minutes. Peak Val Dice: %.4f", total_time / 60.0, best_val_dice)

    # Save training history JSON
    history_path = os.path.join(ckpt_dir, "training_history.json")
    save_training_history_atomic(history, history_path)
    logger.info("Saved training history to %s", history_path)

    return history


def run_synthetic_smoke() -> None:
    """Verify one CPU validation batch with generated inputs and controlled logits."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    height, width = 32, 48
    with TemporaryDirectory(prefix="unet-smoke-") as work_dir:
        root = Path(work_dir)
        raw_dir = root / "raw"
        # Explicit synthetic smoke only: the temporary directory is never
        # reused as real training input or written into a checkpoint directory.
        import cv2

        (raw_dir / "images").mkdir(parents=True)
        (raw_dir / "masks").mkdir()
        rng = np.random.RandomState(42)
        for i in range(16):
            image = rng.randint(100, 180, size=(64, 96, 3)).astype(np.uint8)
            mask = np.zeros((64, 96), dtype=np.uint8)
            x, y = 8 + i % 8, 12 + i % 4
            mask[y:y + 24, x:x + 32] = 255
            image[mask != 0] = 40
            name = f"smoke_{i:04d}.png"
            if not cv2.imwrite(str(raw_dir / "images" / name), image):
                raise RuntimeError("Unable to write synthetic smoke image.")
            if not cv2.imwrite(str(raw_dir / "masks" / name), mask):
                raise RuntimeError("Unable to write synthetic smoke mask.")
        splits = prepare_dataset_splits(str(raw_dir), str(root / "processed"), seed=42)
        images, masks = splits["val"]
        dataset = SurfaceDefectDataset(
            images, masks, transform=get_validation_transforms((height, width))
        )
        batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
        images, masks = batch["image"], batch["mask"]

        if images.shape != (2, 3, height, width) or masks.shape != (2, 1, height, width):
            raise RuntimeError(f"Unexpected batch shapes: images={images.shape}, masks={masks.shape}")
        if images.device.type != "cpu" or masks.device.type != "cpu":
            raise RuntimeError("Expected image and mask tensors on CPU")
        if images.dtype != torch.float32 or masks.dtype != torch.float32:
            raise RuntimeError("Expected float32 image and mask tensors")
        if not torch.isfinite(images).all() or not ((masks == 0) | (masks == 1)).all():
            raise RuntimeError("Expected finite images and binary masks")
        foreground_counts = masks.sum(dim=(1, 2, 3))
        if not ((foreground_counts > 0) & (foreground_counts < height * width)).all():
            raise RuntimeError("Expected foreground and background in both synthetic masks")

        logits = masks * 16 - 8
        torch.testing.assert_close(compute_batch_metrics(logits, masks), (1.0, 1.0, 1.0, 1.0))

        # Add two false positives and one false negative across the batch.
        flat_logits = logits.flatten()
        flat_masks = masks.flatten()
        flat_logits[(flat_masks == 0).nonzero(as_tuple=True)[0][:2]] = 8
        flat_logits[(flat_masks == 1).nonzero(as_tuple=True)[0][0]] = -8
        tp = int(foreground_counts.sum().item()) - 1
        torch.testing.assert_close(
            compute_batch_metrics(logits, masks),
            (tp / (tp + 3), 2 * tp / (2 * tp + 3), tp / (tp + 2), tp / (tp + 1)),
        )

    print("CPU synthetic smoke passed (validation batch shapes, masks, and foreground metrics).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Industrial Surface Defect U-Net Training")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--smoke-test", action="store_true", help="Check a synthetic CPU validation batch and exit"
    )
    args = parser.parse_args()
    if args.smoke_test:
        run_synthetic_smoke()
    else:
        train_pipeline(config_path=args.config)
