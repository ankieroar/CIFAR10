"""Ứng dụng web cơ bản cho phép tải lên nhiều ảnh và dự đoán bằng TinyCNN (CIFAR-10).

Không cần cài thêm framework web ngoài (dùng sẵn http.server của Python).
Cách chạy:
    py app/app.py
Hoặc chỉ định đường dẫn trọng số & cổng riêng:
    py app/app.py --weights outputs/cifar10_cnn.pth --port 5000
"""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import webbrowser

from PIL import Image
import torch
import torchvision.transforms as transforms

# Thêm thư mục gốc dự án vào sys.path để import được src.model và src.predict
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import CLASSES, TinyCNN
from src.predict import load_model

# Bảng dịch tên 10 lớp CIFAR-10 sang tiếng Việt để hiển thị trực quan trên giao diện
CLASS_LABELS_VI = {
    "plane": "Máy bay",
    "car": "Ô tô",
    "bird": "Chim",
    "cat": "Mèo",
    "deer": "Hươu",
    "dog": "Chó",
    "frog": "Ếch",
    "horse": "Ngựa",
    "ship": "Tàu thủy",
    "truck": "Xe tải",
}

# Đường dẫn tới file giao diện HTML đặt cùng thư mục app/
INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"

# Giới hạn dung lượng tối đa 1 request JSON (50 MB) khi gửi nhiều ảnh cùng lúc
MAX_CONTENT_LENGTH = 50 * 1024 * 1024

# Pipeline tiền xử lý ảnh giống hệt lúc huấn luyện và src/predict.py
PREPROCESS = transforms.Compose(
    [
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)


def decode_base64_image(data_url: str) -> Image.Image:
    """Giải mã chuỗi Data URL / Base64 từ trình duyệt thành ảnh PIL hệ màu RGB."""
    # Nếu chuỗi có phần đầu dạng "data:image/jpeg;base64,...", cắt lấy phần dữ liệu sau dấu phẩy
    if "," in data_url:
        _, encoded = data_url.split(",", 1)
    else:
        encoded = data_url

    raw_bytes = base64.b64decode(encoded)
    return Image.open(io.BytesIO(raw_bytes)).convert("RGB")


def predict_top1_batch(
    model: TinyCNN, device: torch.device, items: list[dict]
) -> list[dict]:
    """Dự đoán đồng loạt nhiều ảnh và chỉ trả về 1 nhãn có xác suất cao nhất cho mỗi ảnh."""
    results: list[dict] = []
    valid_tensors: list[torch.Tensor] = []
    valid_indices: list[int] = []

    # Bước 1: Giải mã và tiền xử lý từng ảnh; ảnh nào lỗi thì ghi nhận riêng, không làm crash cả lô
    for idx, item in enumerate(items):
        item_id = item.get("id", str(idx))
        name = item.get("name", f"image_{idx + 1}")
        data_url = item.get("data", "")

        try:
            image = decode_base64_image(data_url)
            tensor = PREPROCESS(image)
            valid_tensors.append(tensor)
            valid_indices.append(len(results))
            results.append({"id": item_id, "name": name})
        except Exception as exc:
            results.append(
                {
                    "id": item_id,
                    "name": name,
                    "error": f"Không đọc được ảnh: {exc}",
                }
            )

    # Bước 2: Chạy suy luận gộp 1 batch cho tất cả ảnh hợp lệ (nhanh hơn chạy từng ảnh)
    if valid_tensors:
        batch = torch.stack(valid_tensors).to(device)
        with torch.no_grad():
            logits = model(batch)
            probs = torch.softmax(logits, dim=1)
            # Chỉ lấy đúng 1 lựa chọn có xác suất cao nhất (top-1) cho từng ảnh
            top_probs, top_classes = torch.max(probs, dim=1)

        for result_pos, prob, cls_idx in zip(valid_indices, top_probs, top_classes):
            label = CLASSES[cls_idx.item()]
            results[result_pos].update(
                {
                    "label": label,
                    "label_vi": CLASS_LABELS_VI.get(label, label),
                    "confidence": round(prob.item() * 100.0, 2),
                }
            )

    return results


def make_handler(model: TinyCNN, device: torch.device, weights_path: Path):
    """Tạo class xử lý HTTP request có gắn sẵn mô hình đã nạp vào RAM."""

    class AppHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            # Trang chủ: trả về giao diện web app/index.html
            if self.path in ("/", "/index.html"):
                if not INDEX_HTML_PATH.exists():
                    self._send_json(500, {"error": "Không tìm thấy file app/index.html"})
                    return
                html_bytes = INDEX_HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            # Endpoint kiểm tra trạng thái server & model
            if self.path == "/api/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "device": str(device),
                        "weights": str(weights_path),
                        "classes": [
                            {"en": cls, "vi": CLASS_LABELS_VI.get(cls, cls)}
                            for cls in CLASSES
                        ],
                    },
                )
                return

            self._send_json(404, {"error": "Không tìm thấy đường dẫn"})

        def do_POST(self) -> None:
            if self.path != "/api/predict":
                self._send_json(404, {"error": "Không tìm thấy API"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Content-Length không hợp lệ"})
                return

            if content_length <= 0:
                self._send_json(400, {"error": "Không có dữ liệu ảnh gửi lên"})
                return

            if content_length > MAX_CONTENT_LENGTH:
                self._send_json(
                    413, {"error": "Tổng dung lượng ảnh quá lớn (tối đa 50 MB mỗi lần gửi)"}
                )
                return

            try:
                raw_body = self.rfile.read(content_length)
                data = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Dữ liệu JSON không hợp lệ"})
                return

            images = data.get("images")
            if not isinstance(images, list) or len(images) == 0:
                self._send_json(400, {"error": "Danh sách ảnh trống"})
                return

            predictions = predict_top1_batch(model, device, images)
            self._send_json(200, {"predictions": predictions})

        def log_message(self, format: str, *args) -> None:
            # In log ngắn gọn, dễ đọc hơn trên terminal
            print(f"[WebApp] {self.address_string()} - {format % args}")

    return AppHandler


def parse_args() -> argparse.Namespace:
    """Đọc các tham số dòng lệnh khi khởi chạy web app."""
    parser = argparse.ArgumentParser(
        description="Khởi chạy giao diện web dự đoán nhiều ảnh CIFAR-10 bằng TinyCNN."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "cifar10_cnn.pth"),
        help="Đường dẫn file trọng số .pth (mặc định: outputs/cifar10_cnn.pth)",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Địa chỉ lắng nghe")
    parser.add_argument("--port", type=int, default=5000, help="Cổng chạy web server")
    parser.add_argument(
        "--open",
        action="store_true",
        help="Tự động mở trình duyệt web sau khi khởi chạy server",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights_path = Path(args.weights)

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số: {weights_path}\n"
            "Hãy tải cifar10_cnn.pth từ GitHub Releases và đặt vào thư mục outputs/ trước."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang nạp mô hình TinyCNN từ: {weights_path} (device: {device}) ...")
    model = load_model(weights_path, device)

    handler_cls = make_handler(model, device, weights_path)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    url = f"http://{args.host}:{args.port}"

    print(f"Web App đang chạy tại: {url}")
    print("Nhấn Ctrl + C để dừng server.")

    if args.open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
