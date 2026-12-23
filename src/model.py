"""Định nghĩa kiến trúc mạng TinyCNN cho bài toán phân loại ảnh màu CIFAR-10."""

import torch
import torch.nn as nn

CLASSES = (
    "plane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


class TinyCNN(nn.Module):
    """Mạng tích chập gọn nhẹ gồm 2 khối Conv-ReLU-MaxPool và 2 tầng Linear.

    Input shape:  (N, 3, 32, 32)
    Output shape: (N, num_classes)
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # (32, 32, 32)
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                           # (32, 16, 16)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # (64, 16, 16)
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                           # (64, 8, 8)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Đếm tổng số tham số huấn luyện được của mô hình."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
