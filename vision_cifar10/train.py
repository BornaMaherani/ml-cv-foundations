"""CIFAR-10 training and Grad-CAM evaluation CLI (CustomCNN, ResNetCustom, ResNet-18)."""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from vision_cifar10.gradcam import GradCAM, save_gradcam_overlay
from vision_cifar10.models import CustomCNN, ResNetCustom, build_resnet18_transfer

CIFAR10_CLASSES = (
    "plane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
CIFAR10_STATS = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloaders(
    model_name: str,
    data_dir: str,
    batch_size: int,
    val_size: int = 5000,
    seed: int = 42,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, DataLoader, tuple]:
    """Create leak-free train/val/test loaders with augmentation ONLY on train split."""
    if model_name == "resnet18":
        stats = IMAGENET_STATS
        train_tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(*stats),
            ]
        )
        eval_tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(*stats),
            ]
        )
    else:
        stats = CIFAR10_STATS
        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(*stats),
            ]
        )
        eval_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(*stats),
            ]
        )

    # Instantiate two datasets sharing indices so validation never receives training augmentation.
    full_train_aug = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
    full_train_clean = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=eval_tf)
    test_ds = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=eval_tf)

    n_total = len(full_train_aug)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=generator).tolist()
    val_indices = perm[:val_size]
    train_indices = perm[val_size:]

    train_ds = Subset(full_train_aug, train_indices)
    val_ds = Subset(full_train_clean, val_indices)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader, stats


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += labels.size(0)

    return total_loss / max(1, len(loader)), 100.0 * correct / max(1, total)


def train_and_evaluate(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"
    print(f"Model: {args.model} | Device: {device} | AMP: {use_amp}")

    train_loader, val_loader, test_loader, stats = build_dataloaders(
        model_name=args.model,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    if args.model == "custom_cnn":
        model: nn.Module = CustomCNN(num_classes=10)
        optimizer: optim.Optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)
        step_per_batch = False
    elif args.model == "resnet_custom":
        model = ResNetCustom(num_classes=10)
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)
        step_per_batch = False
    else:
        model = build_resnet18_transfer(num_classes=10, pretrained=True)
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr * 10, steps_per_epoch=len(train_loader), epochs=args.epochs
        )
        step_per_batch = True

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_val_acc = 0.0
    os.makedirs(args.output_dir, exist_ok=True)
    best_ckpt = os.path.join(args.output_dir, f"{args.model}_best.pth")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if step_per_batch:
                scheduler.step()

            running_loss += loss.item()
            correct += int((outputs.argmax(dim=1) == labels).sum().item())
            total += labels.size(0)

        train_loss = running_loss / max(1, len(train_loader))
        train_acc = 100.0 * correct / max(1, total)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        if not step_per_batch:
            scheduler.step(val_loss)

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_ckpt)

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Final Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.2f}%")

    if args.save_gradcam:
        if args.model == "resnet18":
            target_layer = model.layer4[-1]
        elif args.model == "resnet_custom":
            target_layer = model.layer3[-1]
        else:
            target_layer = model.conv6

        grad_cam = GradCAM(model, target_layer)
        images, labels = next(iter(test_loader))
        sample_img = images[0].unsqueeze(0).to(device)
        true_idx = int(labels[0].item())
        heatmap, pred_idx = grad_cam(sample_img, class_idx=true_idx)
        grad_cam.remove_hooks()

        save_gradcam_overlay(
            img_tensor=images[0],
            heatmap=heatmap,
            true_label=CIFAR10_CLASSES[true_idx],
            pred_label=CIFAR10_CLASSES[pred_idx],
            mean=stats[0],
            std=stats[1],
            save_path=args.save_gradcam,
        )
        print(f"Saved Grad-CAM visualization to {args.save_gradcam}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-10 classifiers with Grad-CAM.")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet_custom",
        choices=["custom_cnn", "resnet_custom", "resnet18"],
    )
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA automatic mixed precision.")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-gradcam", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    train_and_evaluate(parse_args())
