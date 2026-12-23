"""Script suy luận (inference) từ trọng số TinyCNN đã huấn luyện."""

import argparse
from pathlib import Path

from PIL import Image
import torch
import torchvision.transforms as transforms

try:
    from src.model import CLASSES, TinyCNN
except ImportError:
    from model import CLASSES, TinyCNN


def load_model(weights_path: Path, device: torch.device) -> TinyCNN:
    model = TinyCNN(num_classes=len(CLASSES)).to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_image(
    model: TinyCNN, image_path: Path, device: torch.device, top_k: int = 3
) -> list[tuple[str, float]]:
    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        top_probs, top_indices = torch.topk(probs, k=min(top_k, len(CLASSES)))

    return [
        (CLASSES[idx.item()], prob.item() * 100.0)
        for idx, prob in zip(top_indices, top_probs)
    ]


def parse_args() -> argparse.Namespace:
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
    args = parse_args()
    weights_path = Path(args.weights)
    image_path = Path(args.image)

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
