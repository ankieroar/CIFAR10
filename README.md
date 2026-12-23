# Phân Loại Ảnh Màu CIFAR-10 Bằng CNN (PyTorch trên Kaggle)

Dự án Deep Learning phân loại 10 lớp ảnh màu thực tế từ bộ dữ liệu **CIFAR-10** ($32 \times 32$ pixel, 3 kênh RGB) bằng mạng tích chập gọn nhẹ **`TinyCNN`** viết trên **PyTorch**, tối ưu để chạy nhanh trong **1–2 phút** trên GPU miễn phí của Kaggle (**GPU T4 x2**).

---

## 1. Tổng Quan Bài Toán
- **Bộ dữ liệu:** `torchvision.datasets.CIFAR10` gồm **50.000 ảnh train** và **10.000 ảnh test**, tải tự động bằng 1 dòng lệnh.
- **10 lớp phân loại:** `plane`, `car`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`.
- **Vì sao dùng CNN thay cho Machine Learning truyền thống?** Ảnh màu CIFAR-10 có nền phức tạp, nhiều góc chụp và điều kiện ánh sáng khác nhau. Các tầng tích chập (`nn.Conv2d`) giúp mô hình tự động học đặc trưng không gian (cạnh, hình khối, màu sắc) thay vì phải trích xuất thủ công.

---

## 2. Cấu Trúc Thư Mục Dự Án

```text
cifar10/
├── notebooks/
│   └── cifar10_tinycnn.ipynb   # Kaggle Notebook hoàn chỉnh (5 ô code + 7 ô Markdown giải thích)
├── src/
│   ├── __init__.py
│   ├── model.py                # Định nghĩa kiến trúc TinyCNN & danh sách 10 lớp CLASSES
│   ├── train.py                # Script chạy full pipeline trên local (train, eval, vẽ biểu đồ, lưu model)
│   └── predict.py              # Script suy luận (inference) dự đoán ảnh bất kỳ từ file .pth
├── outputs/                    # Chứa trọng số & ảnh kết quả sau khi chạy (cifar10_cnn.pth, *.png)
├── requirements.txt            # Thư viện Python cần thiết khi chạy local
├── .gitignore                  # Bỏ qua thư mục data/ và cache khi đẩy lên Git
├── plan.md                     # Kế hoạch dự án, khung code & checklist theo dõi tiến độ
└── README.md                   # Tài liệu hướng dẫn sử dụng dự án
```

---

## 3. Kiến Trúc Mô Hình `TinyCNN`

Tổng số tham số huấn luyện: **545,098** tham số.

| Khối | Tầng (Layer) | Đầu vào | Đầu ra | Tham số |
| :--- | :--- | :--- | :--- | ---: |
| **Features** | `Conv2d(3, 32, kernel_size=3, padding=1)` + `ReLU` | `(3, 32, 32)` | `(32, 32, 32)` | 896 |
| | `MaxPool2d(2, 2)` | `(32, 32, 32)` | `(32, 16, 16)` | 0 |
| | `Conv2d(32, 64, kernel_size=3, padding=1)` + `ReLU` | `(32, 16, 16)` | `(64, 16, 16)` | 18,496 |
| | `MaxPool2d(2, 2)` | `(64, 16, 16)` | `(64, 8, 8)` | 0 |
| **Classifier** | `Flatten()` | `(64, 8, 8)` | `(4096,)` | 0 |
| | `Linear(4096, 128)` + `ReLU` | `(4096,)` | `(128,)` | 524,416 |
| | `Linear(128, 10)` | `(128,)` | `(10,)` | 1,290 |

- **Hàm mất mát:** `nn.CrossEntropyLoss()`
- **Bộ tối ưu:** `torch.optim.Adam(model.parameters(), lr=0.001)`
- **Cấu hình mặc định:** `batch_size = 64`, `epochs = 8`, chuẩn hóa ảnh về `[-1, 1]` bằng `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`.

---

## 4. Hướng Dẫn Chạy Dự Án

### Cách 1: Chạy trên Kaggle Notebook *(Khuyên dùng — 1–2 phút)*
1. Đăng nhập [Kaggle](https://www.kaggle.com/) (tài khoản đã xác minh số điện thoại).
2. Tạo Notebook mới → chọn **File → Import Notebook** → tải lên file [`notebooks/cifar10_tinycnn.ipynb`](notebooks/cifar10_tinycnn.ipynb).
3. Ở thanh **Settings / Session options** bên phải:
   - **Accelerator:** chọn **`GPU T4 x2`** (hoặc `GPU P100`).
   - **Internet:** bật **`On`**.
4. Điền tên thành viên nhóm vào ô Markdown đầu tiên.
5. Nhấn **Run All** để chạy lần lượt 5 ô code, kiểm tra biểu đồ Loss và 8 ảnh dự đoán mẫu.
6. Nhấn **Save Version → Save & Run All (Commit)** để xuất bản bản nộp hoàn chỉnh, sau đó chỉnh **Share** theo yêu cầu giảng viên.

### Cách 2: Chạy trên máy Local (Python)
Cài đặt thư viện cần thiết:
```bash
pip install -r requirements.txt
```

Huấn luyện và đánh giá mô hình:
```bash
python src/train.py --epochs 8 --batch-size 64 --lr 0.001 --output-dir outputs
```

Sau khi chạy xong, các kết quả sẽ nằm trong thư mục `outputs/`:
- `outputs/cifar10_cnn.pth` — trọng số mô hình đã lưu.
- `outputs/loss_curve.png` — biểu đồ `Training Loss` theo từng epoch.
- `outputs/sample_predictions.png` — 8 ảnh màu mẫu kèm nhãn thật & nhãn dự đoán.

Dự đoán thử một ảnh bất kỳ bằng trọng số đã huấn luyện:
```bash
python src/predict.py --image path/to/image.jpg --weights outputs/cifar10_cnn.pth --top-k 3
```

---

## 5. Kết Quả Thực Nghiệm *(Cập nhật sau khi chạy trên Kaggle)*

| Hạng mục | Giá trị |
| :--- | :--- |
| Phần cứng | Kaggle GPU Tesla T4 x2 (CUDA 13.0) |
| Số Epochs | 8 |
| Thời gian huấn luyện | *(Điền sau khi chạy Ô code 4)* |
| Test Accuracy | *(Điền sau khi chạy Ô code 5, kỳ vọng ~65%–75%)* |
| Trọng số đã lưu | `outputs/cifar10_cnn.pth` |

---

## 6. Ghi Chú & Tài Liệu Liên Quan
- Xem chi tiết lộ trình thực hiện, phân công nhóm, tiến độ hiện tại và bộ câu hỏi vấn đáp tại [`plan.md`](plan.md).
