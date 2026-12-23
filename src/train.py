"""Script huấn luyện, đánh giá và trực quan hóa TinyCNN trên bộ dữ liệu CIFAR-10.

Bản dòng lệnh (CLI) tương đương với Kaggle Notebook, dùng khi muốn train trên máy local.
Cách chạy ví dụ:
    py src/train.py --epochs 8 --batch-size 64 --lr 0.001 --output-dir outputs
"""

import argparse
import os
import time
from pathlib import Path

import matplotlib

# Dùng backend "Agg" để vẽ và lưu file ảnh (.png) mà không cần mở cửa sổ GUI
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

# Hỗ trợ cả 2 cách chạy:
# - Chạy như package: `python -m src.train`  -> import qua `src.model`
# - Chạy trực tiếp:   `python src/train.py`   -> import thẳng `model`
try:
    from src.model import CLASSES, TinyCNN, count_parameters
except ImportError:
    from model import CLASSES, TinyCNN, count_parameters


def get_dataloaders(
    data_dir: str, batch_size: int, num_workers: int
) -> tuple[DataLoader, DataLoader]:
    """Tải dữ liệu CIFAR-10, tiền xử lý ảnh và đóng gói thành DataLoader theo batch."""
    # Pipeline tiền xử lý áp dụng cho từng ảnh:
    # 1. ToTensor(): chuyển ảnh PIL (0..255, HxWxC) -> Tensor (0..1, CxHxW)
    # 2. Normalize((0.5,0.5,0.5), (0.5,0.5,0.5)): đưa 3 kênh RGB từ [0, 1] về [-1, 1]
    #    giúp mô hình hội tụ nhanh và ổn định hơn khi huấn luyện.
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    # Tải 50.000 ảnh tập huấn luyện (nếu đã có sẵn trong data_dir thì không tải lại)
    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )
    # Tải 10.000 ảnh tập kiểm tra (chỉ dùng để đánh giá, không dùng để học)
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )

    # DataLoader gom ảnh thành từng batch (mặc định 64 ảnh/batch):
    # - Tập train: shuffle=True để xáo trộn dữ liệu mỗi epoch, tránh học vẹt thứ tự
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    # - Tập test: shuffle=False để giữ thứ tự cố định khi đánh giá và vẽ ảnh mẫu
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
    """Chạy vòng lặp huấn luyện chuẩn 5 bước trong PyTorch và trả về lịch sử Loss."""
    train_losses: list[float] = []
    start_all = time.time()

    for epoch in range(epochs):
        epoch_start = time.time()
        # Bật chế độ huấn luyện (train mode) trước khi chạy mỗi epoch
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            # Chuyển ảnh và nhãn của batch sang cùng thiết bị (GPU cuda hoặc CPU) với model
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()              # 1. Xóa gradient cũ từ batch trước (nếu không sẽ bị cộng dồn)
            outputs = model(images)            # 2. Lan truyền xuôi (Forward): dự đoán logits cho batch
            loss = criterion(outputs, labels)  # 3. Tính sai số (Loss) giữa dự đoán và nhãn thật
            loss.backward()                    # 4. Lan truyền ngược (Backward): tính gradient cho mọi tham số
            optimizer.step()                   # 5. Cập nhật trọng số mô hình theo gradient

            # .item() lấy giá trị số thực thuần Python ra khỏi tensor (tránh giữ graph gây tốn RAM)
            running_loss += loss.item()

        # Tính Loss trung bình trên toàn bộ các batch của epoch hiện tại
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
    """Đánh giá Accuracy tổng thể và Accuracy từng lớp trên tập test."""
    # Bật chế độ đánh giá (ổn định hành vi của các lớp như Dropout/BatchNorm nếu có)
    model.eval()
    correct = 0
    total = 0

    # Hai mảng đếm số ảnh đoán đúng và tổng số ảnh của từng lớp (0..9)
    class_correct = [0] * len(CLASSES)
    class_total = [0] * len(CLASSES)

    # Tắt tính gradient khi đánh giá để chạy nhanh hơn và tiết kiệm bộ nhớ GPU/RAM
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            # torch.max(..., 1) trả về (giá_trị_lớn_nhất, chỉ_số_lớp) trên từng ảnh.
            # Đặt `_` vì ta không dùng tới giá trị lớn nhất, chỉ cần chỉ số lớp `predicted`.
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Cộng dồn kết quả đúng/tổng cho từng lớp riêng lẻ
            for label, pred in zip(labels, predicted):
                idx = label.item()
                class_total[idx] += 1
                if pred.item() == idx:
                    class_correct[idx] += 1

    accuracy = 100.0 * correct / total
    # Dùng max(class_total[i], 1) để tránh lỗi chia cho 0 nếu lớp nào đó rỗng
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
    """Vẽ và lưu biểu đồ Training Loss cùng 8 ảnh dự đoán mẫu ra thư mục output_dir."""
    # --- Biểu đồ 1: Training Loss giảm dần theo Epoch ---
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker="o")
    plt.title("Training Loss theo Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    loss_path = output_dir / "loss_curve.png"
    plt.savefig(loss_path, dpi=150)
    plt.close()  # Đóng figure để giải phóng RAM
    print(f"Đã lưu biểu đồ loss: {loss_path}")

    # --- Biểu đồ 2: Trực quan hóa 8 ảnh mẫu trên tập test ---
    model.eval()
    # Lấy batch đầu tiên từ tập test để minh họa
    images, labels = next(iter(test_loader))
    with torch.no_grad():
        outputs = model(images.to(device))
        _, preds = torch.max(outputs, 1)  # Bỏ qua điểm lớn nhất, chỉ lấy nhãn dự đoán

    # Tạo lưới 2 hàng x 4 cột = 8 ô ảnh
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        # Giải chuẩn hóa ngược từ [-1, 1] về [0, 1] để hiển thị đúng màu gốc
        img = images[i].numpy() * 0.5 + 0.5
        # Đổi thứ tự trục từ PyTorch (C, H, W) sang Matplotlib (H, W, C) và kẹp biên [0, 1]
        img = np.clip(np.transpose(img, (1, 2, 0)), 0, 1)

        true_label = CLASSES[labels[i].item()]
        pred_label = CLASSES[preds[i].item()]
        # Đoán đúng tô chữ xanh lá, đoán sai tô chữ đỏ
        color = "green" if true_label == pred_label else "red"

        ax.imshow(img)
        ax.set_title(f"Thật: {true_label}\nDự đoán: {pred_label}", color=color)
        ax.axis("off")  # Ẩn trục tọa độ pixel cho gọn

    plt.tight_layout()
    pred_path = output_dir / "sample_predictions.png"
    plt.savefig(pred_path, dpi=150)
    plt.close()
    print(f"Đã lưu ảnh dự đoán mẫu: {pred_path}")


def parse_args() -> argparse.Namespace:
    """Khai báo và đọc các tham số dòng lệnh khi chạy script."""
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
        # os.name == "nt" nghĩa là Windows; mặc định 0 tiến trình con để tránh lỗi multiprocessing
        default=0 if os.name == "nt" else 2,
        help="Số worker nạp dữ liệu (mặc định 0 trên Windows để tránh lỗi multiprocessing)",
    )
    return parser.parse_args()


def main() -> None:
    """Điều phối toàn bộ quy trình: cấu hình -> nạp dữ liệu -> train -> đánh giá -> lưu file."""
    args = parse_args()
    # Cố định seed ngẫu nhiên để chạy lại cho kết quả tương đương
    torch.manual_seed(args.seed)

    # Tự động tạo thư mục lưu kết quả (ví dụ ./outputs) nếu chưa tồn tại
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Ưu tiên chạy GPU (cuda) nếu máy có, không thì tự động fallback về CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(0)}")

    # 1. Nạp dữ liệu
    train_loader, test_loader = get_dataloaders(
        args.data_dir, args.batch_size, args.num_workers
    )
    print(
        f"Số ảnh train: {len(train_loader.dataset)} | Số ảnh test: {len(test_loader.dataset)}"
    )

    # 2. Khởi tạo mô hình, hàm mất mát và bộ tối ưu
    model = TinyCNN(num_classes=len(CLASSES)).to(device)
    print(f"Tổng số tham số TinyCNN: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()  # Chuẩn cho bài toán phân loại nhiều lớp
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # 3. Huấn luyện
    train_losses = train_model(
        model, train_loader, criterion, optimizer, device, args.epochs
    )

    # 4. Đánh giá trên tập test và lưu biểu đồ
    evaluate_model(model, test_loader, device)
    save_plots(model, test_loader, train_losses, device, output_dir)

    # 5. Lưu chỉ phần trọng số (state_dict) ra file .pth (nhẹ và an toàn hơn lưu cả object)
    weights_path = output_dir / "cifar10_cnn.pth"
    torch.save(model.state_dict(), weights_path)
    print(f"Đã lưu trọng số mô hình: {weights_path}")


# Chỉ chạy main() khi file được thực thi trực tiếp (không chạy nếu bị file khác import)
if __name__ == "__main__":
    main()
