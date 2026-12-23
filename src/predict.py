"""Script suy luận (inference) dự đoán nhãn cho 1 ảnh bất kỳ từ trọng số đã huấn luyện.

Cách chạy ví dụ (sau khi tải cifar10_cnn.pth từ GitHub Releases về thư mục outputs/):
    py src/predict.py --image "path/to/cat.jpg" --weights outputs/cifar10_cnn.pth --top-k 3
"""

import argparse
from pathlib import Path

from PIL import Image
import torch
import torchvision.transforms as transforms

# Hỗ trợ cả 2 cách chạy:
# - Chạy như package: `python -m src.predict` -> import qua `src.model`
# - Chạy trực tiếp:   `python src/predict.py`  -> import thẳng `model`
try:
    from src.model import CLASSES, TinyCNN
except ImportError:
    from model import CLASSES, TinyCNN


def load_model(weights_path: Path, device: torch.device) -> TinyCNN:
    """Khởi tạo kiến trúc TinyCNN rồi nạp bộ trọng số từ file .pth."""
    # Phải khởi tạo đúng cùng kiến trúc TinyCNN như lúc huấn luyện
    model = TinyCNN(num_classes=len(CLASSES)).to(device)

    # map_location=device đảm bảo model train trên GPU vẫn nạp chạy được trên máy chỉ có CPU.
    # weights_only=True tăng bảo mật, chỉ nạp tensor trọng số chứ không chạy code lạ.
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    # Chuyển sang chế độ đánh giá (inference) trước khi dự đoán
    model.eval()
    return model


def predict_image(
    model: TinyCNN, image_path: Path, device: torch.device, top_k: int = 3
) -> list[tuple[str, float]]:
    """Tiền xử lý 1 ảnh đầu vào và trả về danh sách top-k cặp (tên_lớp, xác_suất_%)."""
    # Tiền xử lý PHẢI giống hệt lúc huấn luyện, chỉ thêm Resize về đúng 32x32 pixel
    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    # Ép về hệ màu RGB 3 kênh (đề phòng ảnh PNG có kênh trong suốt RGBA hoặc ảnh xám L)
    image = Image.open(image_path).convert("RGB")
    # transform(image) có shape (3, 32, 32).
    # .unsqueeze(0) thêm chiều batch ở đầu -> (1, 3, 32, 32) đúng định dạng model yêu cầu.
    tensor = transform(image).unsqueeze(0).to(device)

    # Tắt tính gradient vì chỉ dự đoán, không huấn luyện
    with torch.no_grad():
        logits = model(tensor)
        # Chuyển điểm thô logits -> xác suất [0, 1] có tổng = 1 bằng Softmax;
        # [0] để lấy kết quả của ảnh duy nhất trong batch (batch size = 1).
        probs = torch.softmax(logits, dim=1)[0]
        # Lấy top_k lớp có xác suất cao nhất (kẹp không vượt quá 10 lớp)
        top_probs, top_indices = torch.topk(probs, k=min(top_k, len(CLASSES)))

    # Đổi chỉ số lớp -> tên nhãn và đổi xác suất từ [0, 1] sang phần trăm (%)
    return [
        (CLASSES[idx.item()], prob.item() * 100.0)
        for idx, prob in zip(top_indices, top_probs)
    ]


def parse_args() -> argparse.Namespace:
    """Đọc các tham số dòng lệnh: đường dẫn ảnh, file trọng số và số nhãn top-k."""
    parser = argparse.ArgumentParser(
        description="Dự đoán nhãn một ảnh bất kỳ bằng mô hình TinyCNN đã huấn luyện."
    )
    parser.add_argument("--image", type=str, required=True, help="Đường dẫn file ảnh")
    parser.add_argument(
        "--weights",
        type=str,
        default="./outputs/cifar10_cnn.pth",
        help="Đường dẫn file trọng số .pth",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Số nhãn xác suất cao nhất")
    return parser.parse_args()


def main() -> None:
    """Kiểm tra file đầu vào, nạp model, chạy dự đoán và in kết quả."""
    args = parse_args()
    weights_path = Path(args.weights)
    image_path = Path(args.image)

    # Báo lỗi sớm với thông báo dễ hiểu nếu thiếu file trọng số hoặc ảnh
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số: {weights_path}. "
            "Hãy chạy src/train.py hoặc tải cifar10_cnn.pth từ Kaggle về trước."
        )
    if not image_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(weights_path, device)
    results = predict_image(model, image_path, device, top_k=args.top_k)

    print(f"Kết quả dự đoán cho ảnh: {image_path}")
    for rank, (label, prob) in enumerate(results, start=1):
        print(f"  {rank}. {label:<6} - {prob:.2f}%")


if __name__ == "__main__":
    main()
