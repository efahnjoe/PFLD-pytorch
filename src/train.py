import argparse
import logging
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tensorboardX import SummaryWriter

from dataset.datasets import WLFWDatasets
from models.pfld import PFLDInference, AuxiliaryNet
from pfld.loss import PFLDLoss
from pfld.utils import AverageMeter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"device: {device}")


@dataclass
class TrainConfig:
    """Training configuration."""

    # data
    dataroot: str = "./output/train_data/list.txt"
    val_dataroot: str = "./output/test_data/list.txt"
    train_batchsize: int = 256
    val_batchsize: int = 256
    workers: int = 0

    # optimizer
    base_lr: float = 0.0001
    weight_decay: float = 1e-6

    # learning rate
    lr_patience: int = 10

    # epoch
    start_epoch: int = 1
    end_epoch: int = 80

    # paths
    snapshot: str = "./checkpoint/snapshot/"
    log_file: str = "./checkpoint/train.logs"
    tensorboard: str = "./checkpoint/tensorboard"
    resume: Optional[str] = None


def setup_logging(log_file: str) -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        format="[%(asctime)s] [p%(process)s] [%(pathname)s:%(lineno)d] [%(levelname)s] %(message)s",
        level=logging.INFO,
        handlers=[
            logging.FileHandler(log_file, mode="w"),
            logging.StreamHandler(),
        ],
    )


def log_config(config: TrainConfig) -> None:
    """Log configuration parameters."""
    logging.info("Training Configuration:")
    for field in config.__dataclass_fields__:
        value = getattr(config, field)
        logging.info(f"  {field}: {value}")


def save_checkpoint(state: dict, filename: str) -> None:
    """Save model checkpoint."""
    torch.save(state, filename)
    logging.info(f"Save checkpoint to {filename}")


def train_one_epoch(
    train_loader: DataLoader,
    pfld_backbone: torch.nn.Module,
    auxiliarynet: torch.nn.Module,
    criterion: PFLDLoss,
    optimizer: torch.optim.Optimizer,
    epoch: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Train for one epoch."""
    losses = AverageMeter()
    weighted_loss, loss = None, None

    for img, landmark_gt, attribute_gt, euler_angle_gt in train_loader:
        img = img.to(device)
        attribute_gt = attribute_gt.to(device)
        landmark_gt = landmark_gt.to(device)
        euler_angle_gt = euler_angle_gt.to(device)

        pfld_backbone.train()
        auxiliarynet.train()

        features, landmarks = pfld_backbone(img)
        angle = auxiliarynet(features)

        weighted_loss, loss = criterion(
            attribute_gt,
            landmark_gt,
            euler_angle_gt,
            angle,
            landmarks,
            train_loader.batch_size,
        )

        optimizer.zero_grad()
        weighted_loss.backward()
        optimizer.step()

        losses.update(loss.item())

    return weighted_loss, loss


@torch.no_grad()
def validate(
    val_loader: DataLoader,
    pfld_backbone: torch.nn.Module,
    auxiliarynet: torch.nn.Module,
    criterion: PFLDLoss,
) -> float:
    """Validate the model."""
    pfld_backbone.eval()
    auxiliarynet.eval()
    losses = []

    for img, landmark_gt, attribute_gt, euler_angle_gt in val_loader:
        img = img.to(device)
        landmark_gt = landmark_gt.to(device)

        _, landmark = pfld_backbone(img)
        loss = torch.mean(torch.sum((landmark_gt - landmark) ** 2, axis=1))
        losses.append(loss.cpu().numpy())

    avg_loss = np.mean(losses)
    logging.info(f"===> Evaluate: Average loss: {avg_loss:.4f}")
    return avg_loss


def load_checkpoint(
    resume_path: str,
    pfld_backbone: torch.nn.Module,
    auxiliarynet: torch.nn.Module,
) -> int:
    """Load checkpoint and return start epoch."""
    checkpoint = torch.load(resume_path, map_location=device)
    auxiliarynet.load_state_dict(checkpoint["auxiliarynet"])
    pfld_backbone.load_state_dict(checkpoint["pfld_backbone"])
    return checkpoint["epoch"]


def build_models() -> Tuple[torch.nn.Module, torch.nn.Module]:
    """Build and return models."""
    pfld_backbone = PFLDInference().to(device)
    auxiliarynet = AuxiliaryNet().to(device)
    return pfld_backbone, auxiliarynet


def build_optimizer(
    pfld_backbone: torch.nn.Module,
    auxiliarynet: torch.nn.Module,
    config: TrainConfig,
) -> torch.optim.Optimizer:
    """Build optimizer."""
    return torch.optim.Adam(
        [
            {"params": pfld_backbone.parameters()},
            {"params": auxiliarynet.parameters()},
        ],
        lr=config.base_lr,
        weight_decay=config.weight_decay,
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: TrainConfig
) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
    """Build learning rate scheduler."""
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=config.lr_patience
    )


def build_dataloaders(config: TrainConfig) -> Tuple[DataLoader, DataLoader]:
    """Build train and validation dataloaders."""
    transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = WLFWDatasets(config.dataroot, transform)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train_batchsize,
        shuffle=True,
        num_workers=config.workers,
        drop_last=False,
    )

    val_dataset = WLFWDatasets(config.val_dataroot, transform)
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.val_batchsize,
        shuffle=False,
        num_workers=config.workers,
    )

    return train_loader, val_loader


def train(config: TrainConfig) -> None:
    """Main training loop."""
    # Setup logging
    setup_logging(config.log_file)
    log_config(config)

    # Build models
    pfld_backbone, auxiliarynet = build_models()

    # Build criterion, optimizer, scheduler
    criterion = PFLDLoss()
    optimizer = build_optimizer(pfld_backbone, auxiliarynet, config)
    scheduler = build_scheduler(optimizer, config)

    # Load checkpoint if resume
    start_epoch = config.start_epoch
    if config.resume:
        start_epoch = load_checkpoint(config.resume, pfld_backbone, auxiliarynet)
        logging.info(f"Resumed from epoch {start_epoch}")

    # Build dataloaders
    train_loader, val_loader = build_dataloaders(config)

    # Training loop
    writer = SummaryWriter(config.tensorboard)

    for epoch in range(start_epoch, config.end_epoch + 1):
        # Train
        weighted_train_loss, train_loss = train_one_epoch(
            train_loader, pfld_backbone, auxiliarynet, criterion, optimizer, epoch
        )

        # Save checkpoint
        checkpoint_path = os.path.join(
            config.snapshot, f"checkpoint_epoch_{epoch}.pth.tar"
        )
        save_checkpoint(
            {
                "epoch": epoch,
                "pfld_backbone": pfld_backbone.state_dict(),
                "auxiliarynet": auxiliarynet.state_dict(),
            },
            checkpoint_path,
        )

        # Validate
        val_loss = validate(val_loader, pfld_backbone, auxiliarynet, criterion)

        # Update learning rate
        scheduler.step(val_loss)

        # Log to tensorboard
        writer.add_scalar("data/weighted_loss", weighted_train_loss, epoch)
        writer.add_scalars(
            "data/loss", {"val_loss": val_loss, "train_loss": train_loss}, epoch
        )

    writer.close()
    logging.info("Training completed!")


def parse_args() -> TrainConfig:
    """Parse command line arguments and return TrainConfig."""
    parser = argparse.ArgumentParser(description="PFLD Training")

    # data
    parser.add_argument("--dataroot", default="./output/train_data/list.txt", type=str)
    parser.add_argument(
        "--val_dataroot", default="./output/test_data/list.txt", type=str
    )
    parser.add_argument("--train_batchsize", default=256, type=int)
    parser.add_argument("--val_batchsize", default=256, type=int)
    parser.add_argument("-j", "--workers", default=0, type=int)

    # optimizer
    parser.add_argument("--base_lr", default=0.0001, type=float)
    parser.add_argument("--weight-decay", "--wd", default=1e-6, type=float)

    # learning rate
    parser.add_argument("--lr_patience", default=10, type=int)

    # epoch
    parser.add_argument("--start_epoch", default=1, type=int)
    parser.add_argument("--end_epoch", default=80, type=int)

    # paths
    parser.add_argument("--snapshot", default="./checkpoint/snapshot/", type=str)
    parser.add_argument("--log_file", default="./checkpoint/train.logs", type=str)
    parser.add_argument("--tensorboard", default="./checkpoint/tensorboard", type=str)
    parser.add_argument("--resume", default="", type=str)

    args = parser.parse_args()

    return TrainConfig(
        dataroot=args.dataroot,
        val_dataroot=args.val_dataroot,
        train_batchsize=args.train_batchsize,
        val_batchsize=args.val_batchsize,
        workers=args.workers,
        base_lr=args.base_lr,
        weight_decay=args.weight_decay,
        lr_patience=args.lr_patience,
        start_epoch=args.start_epoch,
        end_epoch=args.end_epoch,
        snapshot=args.snapshot,
        log_file=args.log_file,
        tensorboard=args.tensorboard,
        resume=args.resume if args.resume else None,
    )


if __name__ == "__main__":
    config = parse_args()
    train(config)
