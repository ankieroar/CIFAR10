"""Script huấn luyện, đánh giá và trực quan hóa TinyCNN trên bộ dữ liệu CIFAR-10."""

import argparse
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

try:
    from src.model import CLASSES, TinyCNN, count_parameters
except ImportError:
    from model import CLASSES, TinyCNN, count_parameters


def get_dataloaders(
    data_dir: str, batch_size: int, num_workers: int
) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, test_loader


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epochs: int,
) -> list[float]:
    train_losses: list[float] = []
    start_all = time.time()

    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()              # 1. Xóa gradient cũ
            outputs = model(images)            # 2. Lan truyền xuôi (Forward)
            loss = criterion(outputs, labels)  # 3. Tính loss
            loss.backward()                    # 4. Lan truyền ngược (Backward)
            optimizer.step()                   # 5. Cập nhật trọng số

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)
        elapsed = time.time() - epoch_start
        print(
            f"Epoch [{epoch + 1}/{epochs}] - Loss: {avg_loss:.4f} - Thời gian: {elapsed:.1f}s"
        )

    total_time = time.time() - start_all
    print(f"Hoàn tất huấn luyện trong {total_time:.1f}s")
    return train_losses


def evaluate_model(
    model: nn.Module, test_loader: DataLoader, device: torch.device
) -> tuple[float, dict[str, float]]:
    model.eval()
    correct = 0
    total = 0
    class_correct = [0] * len(CLASSES)
    class_total = [0] * len(CLASSES)

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            for label, pred in zip(labels, predicted):
                idx = label.item()
                class_total[idx] += 1
                if pred.item() == idx:
                    class_correct[idx] += 1

    accuracy = 100.0 * correct / total
    per_class_acc = {
        cls_name: 100.0 * class_correct[i] / max(class_total[i], 1)
        for i, cls_name in enumerate(CLASSES)
    }

    print(f"\nTest Accuracy: {accuracy:.2f}% ({correct}/{total})")
    print("Độ chính xác theo từng lớp:")
    for cls_name, cls_acc in per_class_acc.items():
        print(f"  - {cls_name:<6}: {cls_acc:.2f}%")
    return accuracy, per_class_acc


def save_plots(
    model: nn.Module,
    test_loader: DataLoader,
    train_losses: list[float],
    device: torch.device,
    output_dir: Path,
) -> None:
    # 1. Biểu đồ Loss theo Epoch
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker="o")
    plt.title("Training Loss theo Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    loss_path = output_dir / "loss_curve.png"
    plt.savefig(loss_path, dpi=150)
    plt.close()
    print(f"Đã lưu biểu đồ loss: {loss_path}")

    # 2. Trực quan hóa 8 ảnh mẫu trên tập test
    model.eval()
    images, labels = next(iter(test_loader))
    with torch.no_grad():
        outputs = model(images.to(device))
        _, preds = torch.max(outputs, 1)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        img = images[i].numpy() * 0.5 + 0.5
        img = np.clip(np.transpose(img, (1, 2, 0)), 0, 1)
        true_label = CLASSES[labels[i].item()]
        pred_label = CLASSES[preds[i].item()]
        color = "green" if true_label == pred_label else "red"
        ax.imshow(img)
        ax.set_title(f"Thật: {true_label}\nDự đoán: {pred_label}", color=color)
        ax.axis("off")

    plt.tight_layout()
    pred_path = output_dir / "sample_predictions.png"
    plt.savefig(pred_path, dpi=150)
    plt.close()
    print(f"Đã lưu ảnh dự đoán mẫu: {pred_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình TinyCNN trên CIFAR-10 bằng PyTorch."
    )
    parser.add_argument("--epochs", type=int, default=8, help="Số epoch huấn luyện")
    parser.add_argument("--batch-size", type=int, default=64, help="Kích thước batch")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--data-dir", type=str, default="./data", help="Thư mục lưu dữ liệu CIFAR-10"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Thư mục lưu trọng số và biểu đồ",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0 if os.name == "nt" else 2,
        help="Số worker nạp dữ liệu (mặc định 0 trên Windows để tránh lỗi multiprocessing)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(0)}")

    train_loader, test_loader = get_dataloaders(
        args.data_dir, args.batch_size, args.num_workers
    )
    print(
        f"Số ảnh train: {len(train_loader.dataset)} | Số ảnh test: {len(test_loader.dataset)}"
    )

    model = TinyCNN(num_classes=len(CLASSES)).to(device)
    print(f"Tổng số tham số TinyCNN: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    train_losses = train_model(
        model, train_loader, criterion, optimizer, device, args.epochs
    )
    evaluate_model(model, test_loader, device)
    save_plots(model, test_loader, train_losses, device, output_dir)

    weights_path = output_dir / "cifar10_cnn.pth"
    torch.save(model.state_dict(), weights_path)
    print(f"Đã lưu trọng số mô hình: {weights_path}")


if __name__ == "__main__":
    main()
