import argparse
import logging
import os
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from tqdm import tqdm

from dataset.datasets import WLFWDatasets
from models.pfld import PFLDInference, AuxiliaryNet
from pfld.loss import PFLDLoss
from pfld.utils import AverageMeter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if torch.cuda.is_available():
    # Reserve 10% GPU memory for other processes
    torch.cuda.set_per_process_memory_fraction(0.9, device=0)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """Training configuration parameters."""

    dataroot: str = "./output/train_data/list.txt"
    val_dataroot: str = "./output/test_data/list.txt"

    train_batchsize: int = 128
    val_batchsize: int = 256
    workers: int = 4

    base_lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer_type: str = "adamw"

    epochs: int = 300
    warmup_epochs: int = 5
    early_stop_patience: int = 80

    snapshot_dir: str = "./checkpoint/snapshot/"
    log_file: str = "./checkpoint/train.log"
    tensorboard_dir: str = "./checkpoint/tensorboard"
    resume: Optional[str] = None

    input_size: int = 192


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


class TqdmLoggingHandler(logging.Handler):
    """Route log records through tqdm.write() to avoid breaking progress bars."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record))
        except Exception:
            self.handleError(record)


def setup_logging(log_file: str) -> None:
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    fmt = "[%(asctime)s] [%(levelname)s] %(message)s"
    formatter = logging.Formatter(fmt)

    # File handler — plain text, no ANSI codes
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    # Console handler — routed through tqdm so progress bars stay intact
    console_handler = TqdmLoggingHandler()
    console_handler.setFormatter(formatter)

    # Configure root logger directly to ensure file handler is always added.
    # basicConfig() is a no-op if handlers already exist.
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(file_handler)
    root.addHandler(console_handler)


def log_config(config: TrainConfig) -> None:
    logging.info("=== Training Configuration ===")
    logging.info(f"Using device: {device}")
    for field in config.__dataclass_fields__:
        logging.info(f"  {field}: {getattr(config, field)}")
    logging.info("==============================")


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


def save_checkpoint(epoch: int, state: dict, filename: str) -> None:
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save(state, filename)
    logging.info(f"Epoch [{epoch}] Checkpoint saved → {filename}")


# ---------------------------------------------------------------------------
# Data / Model / Optimizer
# ---------------------------------------------------------------------------


def build_dataloaders(config: TrainConfig) -> Tuple[DataLoader, DataLoader]:
    train_dataset = WLFWDatasets(
        config.dataroot, input_size=config.input_size, is_train=True
    )
    val_dataset = WLFWDatasets(
        config.val_dataroot, input_size=config.input_size, is_train=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train_batchsize,
        shuffle=True,
        num_workers=config.workers,
        drop_last=True,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.val_batchsize,
        shuffle=False,
        num_workers=config.workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def build_models() -> Tuple[nn.Module, nn.Module]:
    return PFLDInference().to(device), AuxiliaryNet().to(device)


def build_optimizer(
    pfld: nn.Module, aux: nn.Module, config: TrainConfig
) -> torch.optim.Optimizer:
    params = [{"params": pfld.parameters()}, {"params": aux.parameters()}]
    cls = (
        torch.optim.AdamW
        if config.optimizer_type.lower() == "adamw"
        else torch.optim.Adam
    )
    return cls(params, lr=config.base_lr, weight_decay=config.weight_decay)


# ---------------------------------------------------------------------------
# NME (Normalized Mean Error)
# ---------------------------------------------------------------------------


def calculate_nme(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate NME for WFLW (98 points).

    Normalized by inter-ocular distance (landmarks #60 and #72).

    Returns:
        NME as a fraction (e.g., 0.05 = 5%)
    """
    B = predictions.size(0)
    predictions = predictions.view(B, -1, 2)
    targets = targets.view(B, -1, 2)

    # Inter-ocular distance
    dist_eye = torch.norm(targets[:, 60, :] - targets[:, 72, :], dim=1, keepdim=True)
    dist_eye = torch.clamp(dist_eye, min=1e-6)

    # Mean landmark error
    mean_error = torch.mean(
        torch.norm(predictions - targets, dim=2), dim=1, keepdim=True
    )
    return torch.mean(mean_error / dist_eye).item()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@torch.no_grad()
def validate(val_loader: DataLoader, pfld: nn.Module, epoch: int) -> float:
    """
    Evaluate model on validation set.

    Returns:
        Average NME over validation set
    """
    pfld.eval()
    total_nme, count = 0.0, 0

    val_bar = tqdm(
        val_loader,
        desc=f"  Val   [ep {epoch:03d}]",
        unit="batch",
        leave=False,
        dynamic_ncols=True,
    )

    for img, landmark_gt, _, _ in val_bar:
        img = img.to(device)
        landmark_gt = landmark_gt.to(device)

        _, landmark_pred = pfld(img)
        batch_nme = calculate_nme(landmark_pred, landmark_gt)

        total_nme += batch_nme * img.size(0)
        count += img.size(0)

        val_bar.set_postfix(nme=f"{batch_nme:.4f}")

    return total_nme / count


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_one_epoch(
    train_loader: DataLoader,
    pfld: nn.Module,
    aux: nn.Module,
    criterion: PFLDLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    total_epochs: int,
    writer: SummaryWriter,
    global_step: int,
) -> int:
    """
    Train for one epoch.

    Returns:
        Updated global step count
    """
    pfld.train()
    aux.train()

    loss_meter = AverageMeter()

    train_bar = tqdm(
        train_loader,
        desc=f"  Train [ep {epoch:03d}/{total_epochs}]",
        unit="batch",
        leave=False,
        dynamic_ncols=True,
    )

    for batch_idx, (img, landmark_gt, attr_gt, euler_gt) in enumerate(train_bar):
        img = img.to(device)
        landmark_gt = landmark_gt.to(device)
        attr_gt = attr_gt.to(device)
        euler_gt = euler_gt.to(device)

        optimizer.zero_grad()

        features, landmarks = pfld(img)
        angles = aux(features)

        weighted_loss, loss_val = criterion(
            attr_gt, landmark_gt, euler_gt, angles, landmarks
        )

        weighted_loss.backward()
        nn.utils.clip_grad_norm_(
            list(pfld.parameters()) + list(aux.parameters()), max_norm=5.0
        )
        optimizer.step()
        scheduler.step()

        loss_meter.update(loss_val.item(), img.size(0))
        global_step += 1

        train_bar.set_postfix(
            loss=f"{loss_val.item():.4f}",
            avg=f"{loss_meter.avg:.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )

        if batch_idx % 50 == 0:
            writer.add_scalar("Loss/Train_Batch", loss_val.item(), global_step)
            writer.add_scalar("LR", optimizer.param_groups[0]["lr"], global_step)

    logging.info(
        f"Epoch [{epoch:03d}/{total_epochs}] "
        f"Train Loss: {loss_meter.avg:.4f}  "
        f"LR: {optimizer.param_groups[0]['lr']:.2e}"
    )
    writer.add_scalar("Loss/Train_Epoch", loss_meter.avg, epoch)

    return global_step


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------


def train(config: TrainConfig) -> None:
    """Main training entry point."""
    os.makedirs(config.snapshot_dir, exist_ok=True)
    os.makedirs(config.tensorboard_dir, exist_ok=True)
    setup_logging(config.log_file)
    log_config(config)

    train_loader, val_loader = build_dataloaders(config)
    pfld, aux = build_models()
    criterion = PFLDLoss()
    optimizer = build_optimizer(pfld, aux, config)

    total_steps = len(train_loader) * config.epochs
    warmup_steps = len(train_loader) * config.warmup_epochs

    # Cosine annealing with warmup
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(1e-7 / config.base_lr, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 1
    global_step = 0
    best_nme = float("inf")
    no_improve_count = 0

    if config.resume and os.path.isfile(config.resume):
        logging.info(f"Resuming from: {config.resume}")
        ckpt = torch.load(config.resume, map_location=device)
        pfld.load_state_dict(ckpt["pfld_backbone"])
        aux.load_state_dict(ckpt["auxiliarynet"])
        start_epoch = ckpt.get("epoch", 1) + 1
        best_nme = ckpt.get("best_nme", float("inf"))
        logging.info(f"Resumed from epoch {start_epoch - 1}, best NME: {best_nme:.4f}")

    writer = SummaryWriter(config.tensorboard_dir)
    logging.info("Starting training...")

    epoch_bar = tqdm(
        range(start_epoch, config.epochs + 1),
        desc="Training",
        unit="epoch",
        dynamic_ncols=True,
    )

    for epoch in epoch_bar:
        global_step = train_one_epoch(
            train_loader,
            pfld,
            aux,
            criterion,
            optimizer,
            scheduler,
            epoch,
            config.epochs,
            writer,
            global_step,
        )

        val_nme = validate(val_loader, pfld, epoch)
        writer.add_scalar("Metric/Val_NME", val_nme, epoch)

        epoch_bar.set_postfix(
            val_nme=f"{val_nme:.4f}",
            best=f"{best_nme:.4f}",
            no_improve=no_improve_count,
        )

        logging.info(
            f"Epoch [{epoch:03d}/{config.epochs}] "
            f"Val NME: {val_nme:.4f}  "
            f"Best: {best_nme:.4f}  "
            f"No-improve: {no_improve_count}/{config.early_stop_patience}"
        )

        # Save best checkpoint
        if val_nme < best_nme:
            best_nme = val_nme
            no_improve_count = 0
            best_path = os.path.join(config.snapshot_dir, "checkpoint_best_nme.pth.tar")
            save_checkpoint(
                epoch,
                {
                    "epoch": epoch,
                    "pfld_backbone": pfld.state_dict(),
                    "auxiliarynet": aux.state_dict(),
                    "best_nme": best_nme,
                    "optimizer": optimizer.state_dict(),
                },
                best_path,
            )
            logging.info(f"Epoch [{epoch:03d}] ★ New best NME: {best_nme:.4f}")
        else:
            no_improve_count += 1
            if no_improve_count >= config.early_stop_patience:
                logging.info(
                    f"Early stopping at epoch {epoch} "
                    f"(no improvement for {config.early_stop_patience} epochs)."
                )
                break

        # Periodic checkpoint every 50 epochs
        if epoch % 50 == 0 or epoch == config.epochs:
            periodic_path = os.path.join(
                config.snapshot_dir, f"checkpoint_epoch_{epoch:03d}.pth.tar"
            )
            save_checkpoint(
                epoch,
                {
                    "epoch": epoch,
                    "pfld_backbone": pfld.state_dict(),
                    "auxiliarynet": aux.state_dict(),
                    "best_nme": best_nme,
                },
                periodic_path,
            )

    writer.close()
    logging.info(f"Training finished. Best NME: {best_nme:.4f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> TrainConfig:
    """Parse command line arguments and return TrainConfig."""
    parser = argparse.ArgumentParser(description="PFLD Training on WFLW")

    parser.add_argument("--dataroot", type=str, default="./output/train_data/list.txt")
    parser.add_argument(
        "--val_dataroot", type=str, default="./output/test_data/list.txt"
    )
    parser.add_argument("--train_batchsize", type=int, default=128)
    parser.add_argument("--val_batchsize", type=int, default=256)
    parser.add_argument("-j", "--workers", type=int, default=4)
    parser.add_argument("--input_size", type=int, default=192)
    parser.add_argument("--base_lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument(
        "--optimizer", type=str, default="adamw", choices=["adam", "adamw"]
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--early_stop", type=int, default=80)
    parser.add_argument("--snapshot", type=str, default="./checkpoint/snapshot/")
    parser.add_argument("--log_file", type=str, default="./checkpoint/train.log")
    parser.add_argument("--tensorboard", type=str, default="./checkpoint/tensorboard")
    parser.add_argument("--resume", type=str, default=None)

    args = parser.parse_args()

    return TrainConfig(
        dataroot=args.dataroot,
        val_dataroot=args.val_dataroot,
        train_batchsize=args.train_batchsize,
        val_batchsize=args.val_batchsize,
        workers=args.workers,
        input_size=args.input_size,
        base_lr=args.base_lr,
        weight_decay=args.weight_decay,
        optimizer_type=args.optimizer,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        early_stop_patience=args.early_stop,
        snapshot_dir=args.snapshot,
        log_file=args.log_file,
        tensorboard_dir=args.tensorboard,
        resume=args.resume,
    )


if __name__ == "__main__":
    config = parse_args()
    train(config)
