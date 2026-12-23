# Phân Loại Ảnh Màu CIFAR-10 Bằng CNN (PyTorch)

Dự án Deep Learning phân loại 10 lớp ảnh màu thực tế từ bộ dữ liệu **CIFAR-10** ($32 \times 32$ pixel, 3 kênh RGB) bằng mạng tích chập gọn nhẹ **`TinyCNN`** viết trên **PyTorch**, chạy nhanh trong **1–2 phút** trên GPU miễn phí của Kaggle (**GPU T4 x2**).

---

## 1. Tổng Quan & Kiến Trúc Mô Hình
- **Bộ dữ liệu:** `torchvision.datasets.CIFAR10` (**50.000** ảnh train, **10.000** ảnh test).
- **10 lớp phân loại:** `plane`, `car`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`.
- **Kiến trúc `TinyCNN`** (tổng cộng **545,098** tham số):
  - **Features:** `Conv2d(3→32, 3×3)` + `ReLU` + `MaxPool2d(2,2)` → `Conv2d(32→64, 3×3)` + `ReLU` + `MaxPool2d(2,2)`
  - **Classifier:** `Flatten()` → `Linear(4096→128)` + `ReLU` → `Linear(128→10)`
- **Huấn luyện mặc định:** `CrossEntropyLoss`, `Adam(lr=0.001)`, `batch_size=64`, `epochs=8`.

---

## 2. Cấu Trúc Thư Mục Repo

```text
cifar10/
├── app/
│   ├── app.py                  # Web server cơ bản (dùng sẵn http.server, không cần cài thêm thư viện)
│   └── index.html              # Giao diện web gửi nhiều ảnh, dự đoán Top-1 và đánh dấu Đúng / Sai
├── notebooks/
│   └── cifar10_tinycnn.ipynb   # Notebook hoàn chỉnh (5 ô code + 7 ô Markdown) để chạy trên Kaggle
├── src/
│   ├── __init__.py
│   ├── model.py                # Định nghĩa kiến trúc TinyCNN & danh sách 10 lớp CLASSES
│   ├── train.py                # Script train & đánh giá trên máy local (tùy chọn)
│   └── predict.py              # Script dự đoán nhãn cho 1 ảnh bất kỳ từ file .pth
├── requirements.txt            # Các thư viện Python cần thiết khi chạy local
├── .gitignore                  # Bỏ qua data/, outputs/ (trọng số .pth sẽ tải từ GitHub Releases)
├── plan.md                     # Kế hoạch dự án, khung code & checklist
└── README.md                   # Hướng dẫn cài đặt và chạy dự án
```

> **Lưu ý:** Thư mục `outputs/` không lưu trực tiếp trên GitHub để giữ repo nhẹ và sạch; khi chạy `src/train.py` hoặc tải trọng số từ **GitHub Releases**, bạn đặt file `cifar10_cnn.pth` vào `outputs/cifar10_cnn.pth`.

---

## 3. Hướng Dẫn Chạy Dự Án

### Cách 1: Chạy nhanh trên Kaggle Notebook *(Khuyên dùng để train — 1–2 phút)*
1. Tải file [`notebooks/cifar10_tinycnn.ipynb`](notebooks/cifar10_tinycnn.ipynb) về máy *(hoặc clone repo)*.
2. Đăng nhập [Kaggle](https://www.kaggle.com/) (đã xác minh SĐT) → **Create → New Notebook**.
3. Chọn **File → Import Notebook** → tab **Notebook (Upload)** → chọn file `cifar10_tinycnn.ipynb` vừa tải.
4. Ở thanh **Settings** bên phải:
   - **Accelerator:** chọn **`GPU T4 x2`** (hoặc `GPU P100`).
   - **Internet:** bật **`On`**.
5. Bấm **Run → Run all** để chạy 5 ô code, xem `Test Accuracy`, biểu đồ `loss_curve.png`, ảnh dự đoán `sample_predictions.png` và xuất `cifar10_cnn.pth`.

---

### Cách 2: Dự đoán ảnh trên máy Local (Windows dùng `py`)

#### Bước 1: Cài đặt thư viện
> Trên Windows nên dùng `py` (Python Launcher) thay cho `python` hoặc `pip` trực tiếp để tránh lỗi alias của Microsoft Store.

```powershell
py -m pip install Pillow
py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```
*(Nếu muốn chạy cả train & vẽ biểu đồ trên local thì cài đầy đủ bằng: `py -m pip install -r requirements.txt`)*

#### Bước 2: Tải trọng số đã huấn luyện
- Vào mục **[Releases](https://github.com/ankieroar/CIFAR10/releases)** của repo, tải file **`cifar10_cnn.pth`**.
- Tạo thư mục `outputs` trong thư mục dự án và đặt file vào `outputs/cifar10_cnn.pth`.

#### Bước 3: Chạy dự đoán bằng giao diện Web *(Khuyên dùng — gửi nhiều ảnh cùng lúc)*
```powershell
py app/app.py
```
Sau đó mở trình duyệt tại **`http://127.0.0.1:5000`** *(hoặc chạy `py app/app.py --open` để tự mở trình duyệt)*. Bạn có thể kéo thả nhiều ảnh cùng lúc, xem **1 nhãn dự đoán cao nhất** cho mỗi ảnh và bấm **Đúng / Sai** để thống kê độ chính xác thực tế.

#### Hoặc chạy dự đoán 1 ảnh qua dòng lệnh (CLI)
> Nếu đường dẫn ảnh có dấu cách, nhớ bọc trong dấu ngoặc kép `"..."`.

```powershell
py src/predict.py --image "path/to/image.jpg" --weights outputs/cifar10_cnn.pth --top-k 3
```

Ví dụ:
```powershell
py src/predict.py --image "D:\AnhTest\con meo.jpg" --weights outputs/cifar10_cnn.pth --top-k 3
```

---

### Cách 3: Tự train lại trên máy Local *(Nếu không dùng Kaggle)*
```powershell
py src/train.py --epochs 8 --batch-size 64 --lr 0.001 --output-dir outputs
```
Sau khi chạy xong, kết quả được lưu vào `outputs/`:
- `outputs/cifar10_cnn.pth` — trọng số mô hình
- `outputs/loss_curve.png` — biểu đồ Training Loss
- `outputs/sample_predictions.png` — 8 ảnh test kèm nhãn thật & nhãn dự đoán

---

## 4. Tài Liệu Tham Khảo Nội Bộ
- Chi tiết lộ trình làm bài, phân công nhóm và câu hỏi vấn đáp xem tại [`plan.md`](plan.md).
