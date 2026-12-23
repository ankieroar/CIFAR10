"""Định nghĩa kiến trúc mạng TinyCNN cho bài toán phân loại ảnh màu CIFAR-10.

File này chỉ chứa "khung xương" mô hình và danh sách nhãn 10 lớp để cả
src/train.py (huấn luyện) và src/predict.py (dự đoán) cùng dùng chung.
"""

import torch
import torch.nn as nn

# Thứ tự 10 nhãn phải khớp đúng với chỉ số 0..9 mà torchvision CIFAR-10 quy định.
# Ví dụ: mô hình dự đoán ra số 3 -> CLASSES[3] == "cat" (mèo).
CLASSES = (
    "plane",  # 0: máy bay
    "car",    # 1: ô tô
    "bird",   # 2: chim
    "cat",    # 3: mèo
    "deer",   # 4: hươu
    "dog",    # 5: chó
    "frog",   # 6: ếch
    "horse",  # 7: ngựa
    "ship",   # 8: tàu thủy
    "truck",  # 9: xe tải
)


class TinyCNN(nn.Module):
    """Mạng tích chập gọn nhẹ gồm 2 khối Conv-ReLU-MaxPool và 2 tầng Linear.

    Luồng kích thước dữ liệu (với 1 ảnh 3 kênh màu RGB kích thước 32x32):
      Đầu vào  : (N, 3, 32, 32)   -- N là số ảnh trong 1 batch
      features : (N, 64, 8, 8)    -- 64 bản đồ đặc trưng kích thước 8x8
      Flatten  : (N, 4096)        -- duỗi phẳng 64 * 8 * 8 = 4096 số
      Đầu ra   : (N, num_classes) -- điểm số thô (logits) cho 10 lớp
    """

    def __init__(self, num_classes: int = 10) -> None:
        # Gọi hàm khởi tạo của lớp cha nn.Module (bắt buộc để PyTorch quản lý tham số)
        super().__init__()

        # Phần 1: Khối trích xuất đặc trưng không gian (cạnh, màu sắc, hình khối)
        self.features = nn.Sequential(
            # Tầng tích chập 1: 3 kênh RGB -> 32 bộ lọc 3x3; padding=1 giữ nguyên 32x32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # (N, 32, 32, 32)
            # Hàm kích hoạt ReLU: biến các giá trị âm thành 0 để mạng học quan hệ phi tuyến
            nn.ReLU(),
            # Giảm một nửa chiều rộng & chiều cao (giữ giá trị lớn nhất trong mỗi ô 2x2)
            nn.MaxPool2d(2, 2),                           # (N, 32, 16, 16)

            # Tầng tích chập 2: kết hợp 32 đặc trưng cũ thành 64 đặc trưng phức tạp hơn
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # (N, 64, 16, 16)
            nn.ReLU(),
            # Giảm một nửa kích thước lần nữa -> còn 8x8
            nn.MaxPool2d(2, 2),                           # (N, 64, 8, 8)
        )

        # Phần 2: Khối phân loại (từ đặc trưng đã rút gọn -> 10 điểm số dự đoán)
        self.classifier = nn.Sequential(
            # Duỗi tensor 3D (64, 8, 8) thành vector 1D dài 64 * 8 * 8 = 4096
            nn.Flatten(),
            # Tầng kết nối đầy đủ (fully connected): nén 4096 đặc trưng xuống 128 nút ẩn
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            # Tầng đầu ra: trả về điểm logits cho từng lớp (không cần Softmax vì CrossEntropyLoss tự tính)
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Định nghĩa đường đi dữ liệu khi gọi model(x) (lan truyền xuôi)."""
        # Bước 1: trích xuất đặc trưng ảnh bằng các tầng tích chập
        x = self.features(x)
        # Bước 2: duỗi phẳng và phân loại ra 10 điểm logits
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Đếm tổng số tham số có thể học (weight + bias) của mô hình."""
    # p.numel() là số phần tử của tensor tham số p; chỉ đếm tham số có requires_grad=True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
