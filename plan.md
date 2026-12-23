# Kế Hoạch Dự Án: Phân Loại Ảnh Màu CIFAR-10 Bằng CNN (PyTorch trên Kaggle)

## 1. Tổng Quan & Mục Tiêu
* **Sản phẩm:** Ứng dụng Deep Learning phân loại 10 loại ảnh màu thực tế ($32 \times 32$ pixel, 3 kênh màu RGB): máy bay, ô tô, chim, mèo, hươu, chó, ếch, ngựa, tàu thủy, xe tải.
* **Lý do chọn bài toán (Điểm cộng khi vấn đáp):** Khác với dữ liệu bảng hay ảnh đen trắng đơn giản (MNIST), CIFAR-10 là ảnh màu có nền phức tạp, góc chụp và ánh sáng thay đổi liên tục. ML truyền thống gần như không xử lý tốt được, nên **bắt buộc phải dùng Deep Learning (mạng tích chập CNN)**.
* **Tiêu chí tối giản:** Toàn bộ dự án gói gọn trong **1 Kaggle Notebook duy nhất (5 ô code)**, dữ liệu tải tự động bằng 1 dòng lệnh, thời gian huấn luyện chỉ **1–2 phút** trên GPU miễn phí của Kaggle.

---

## 0. Trạng Thái Tiến Độ Hiện Tại (Cập nhật ngày 23/12/2026)

| Hạng mục | Trạng thái | Chi tiết |
| :--- | :--- | :--- |
| **Thiết lập Kaggle & GPU** | ✅ Đã xong | Đã xác minh SĐT, bật `GPU T4 x2`, chạy `!nvidia-smi` xác nhận 2x Tesla T4 (CUDA 13.0). |
| **Khung dự án & mã nguồn local** | ✅ Đã xong | Đã tạo hoàn chỉnh `notebooks/cifar10_tinycnn.ipynb`, `src/model.py`, `src/train.py`, `src/predict.py`, `requirements.txt`, `.gitignore`, `README.md`. |
| **Chạy huấn luyện & đánh giá trên Kaggle** | ⏳ Cần thực hiện trên Kaggle | Import `notebooks/cifar10_tinycnn.ipynb` lên Kaggle, bật `Internet: On`, chạy Ô code 1–5 và ghi lại kết quả Accuracy. |
| **Chốt bài nộp & vấn đáp** | ⏳ Chờ hoàn tất | Điền tên nhóm & kết quả vào phần Kết luận, bấm `Save Version (Save & Run All)`, chia sẻ link và ôn mục 8. |

---

## 2. Checklist Đáp Ứng Yêu Cầu Môn Học
- [x] Có tài khoản Kaggle (đã xác minh số điện thoại để bật GPU & Internet).
- [x] Tạo Notebook, bật bộ tăng tốc **GPU T4 x2** (hoặc P100) và bật **Internet** *(đã bật thành công GPU T4 x2; kiểm tra lại nút `Internet: On` trước khi chạy Ô code 2)*.
- [x] Chạy lệnh kiểm tra cấu hình phần cứng (`nvidia-smi` đã hiện 2x Tesla T4; chạy đủ Ô code 1 để in `torch.cuda.is_available()`).
- [ ] Xây dựng và huấn luyện thành công mô hình PyTorch (TinyCNN) trên Kaggle *(đã chuẩn bị sẵn code trong `notebooks/cifar10_tinycnn.ipynb`)*.
- [ ] Hiển thị trực quan ảnh thật kèm kết quả dự đoán và bấm **Save Version** để lưu bài nộp.

---

## 3. Cấu Trúc Kỹ Thuật Tối Giản
* **Dữ liệu:** `torchvision.datasets.CIFAR10` (50.000 ảnh train, 10.000 ảnh test).
* **Kiến trúc mô hình (`TinyCNN`):**
  * Khối trích xuất đặc trưng: 2 tầng `nn.Conv2d` + `nn.ReLU` + `nn.MaxPool2d(2, 2)`.
  * Khối phân loại: `nn.Flatten()` $\rightarrow$ `nn.Linear` $\rightarrow$ `nn.ReLU` $\rightarrow$ `nn.Linear(..., 10)`.
* **Huấn luyện:**
  * Hàm mất mát: `nn.CrossEntropyLoss()` (chuẩn cho phân loại đa lớp).
  * Bộ tối ưu: `torch.optim.Adam(model.parameters(), lr=0.001)`.
  * Số vòng lặp (Epochs): **5–10 epochs** (đạt độ chính xác khoảng 65%–70%, đủ trực quan và chạy cực nhanh).

---

## 4. Lộ Trình Thực Hiện (Tổng Thời Gian ~30 Phút)

### Bước 1: Thiết lập môi trường Kaggle (5 phút)
* Tạo Notebook mới trên Kaggle.
* Ở bảng **Settings** bên phải:
  * **Accelerator:** Chọn `GPU T4 x2` (hoặc `GPU P100`).
  * **Internet:** Bật `On` (để PyTorch tự tải bộ CIFAR-10).
* **Ô code 1:** Chạy `!nvidia-smi` và kiểm tra `torch.cuda.is_available()` để đáp ứng yêu cầu kiểm tra cấu hình.

### Bước 2: Tải và nạp dữ liệu (5 phút)
* **Ô code 2:** Dùng `torchvision.datasets.CIFAR10(root='./data', download=True, ...)` kết hợp `DataLoader` (batch size = 64) và chuẩn hóa ảnh về Tensor.

### Bước 3: Xây dựng TinyCNN và Huấn luyện (10 phút)
* **Ô code 3:** Khai báo class `TinyCNN(nn.Module)` và chuyển mô hình sang GPU bằng `.to(device)`.
* **Ô code 4:** Chạy vòng lặp huấn luyện chuẩn 5 bước trong PyTorch (`zero_grad` $\rightarrow$ `forward` $\rightarrow$ `loss` $\rightarrow$ `backward` $\rightarrow$ `step`) qua 5–10 epochs, in ra giá trị `Loss` sau mỗi epoch để chứng minh mô hình đang học.

### Bước 4: Đánh giá, Trực quan hóa và Lưu bài (10 phút)
* **Ô code 5:**
  * Chuyển sang `model.eval()` và `with torch.no_grad():` để tính độ chính xác (Accuracy %) trên tập test.
  * Dùng `matplotlib` vẽ ra **5–8 ảnh màu** kèm dòng chữ so sánh: `Thật: Cat | Dự đoán: Cat` để trình diễn trực quan trên lớp.
  * Lưu trọng số `torch.save(model.state_dict(), "cifar10_cnn.pth")`.
* Nhấn **Save Version** (chọn *Save & Run All*) để chốt bản nộp.

---

## 5. Phân Công Nhóm (Gợi Ý Cho 2–4 Thành Viên)
| Thành viên | Nhiệm vụ chính | Đầu ra cần bàn giao |
| :--- | :--- | :--- |
| **Người 1** | Thiết lập Kaggle, kiểm tra GPU, lấy API token (nếu cần), nạp dữ liệu CIFAR-10. | Ô code 1 & 2 chạy không lỗi. |
| **Người 2** | Viết lớp `TinyCNN` và vòng lặp huấn luyện 5 bước. | Ô code 3 & 4, log Loss giảm dần. |
| **Người 3** | Viết code đánh giá Accuracy, vẽ hình ảnh dự đoán và lưu model. | Ô code 5, hình ảnh demo trực quan. |
| **Người 4** *(nếu có)* | Tổng hợp Notebook, viết các ô Markdown giải thích, chuẩn bị câu trả lời vấn đáp. | Notebook hoàn chỉnh đã `Save Version`. |

---

## 6. Khung Project Mẫu (Cấu Trúc & Code Khung Kaggle Notebook)

### 6.1. Cấu trúc thư mục dự án (Quản lý trên Local / GitHub)
```text
cifar10/
├── data/                       # Tự động tạo khi tải CIFAR-10 bằng torchvision (đã ignore trên Git)
│   └── cifar-10-batches-py/
├── notebooks/
│   └── cifar10_tinycnn.ipynb   # Notebook hoàn chỉnh (5 ô code + 7 ô Markdown, import thẳng lên Kaggle)
├── src/
│   ├── __init__.py
│   ├── model.py                # Class TinyCNN (545,098 tham số) & danh sách 10 lớp CLASSES
│   ├── train.py                # Script huấn luyện, đánh giá & lưu biểu đồ/trọng số trên local
│   └── predict.py              # Script dự đoán nhãn ảnh bất kỳ từ file .pth
├── outputs/                    # Thư mục lưu kết quả sau khi chạy (trọng số, biểu đồ, ảnh demo)
│   ├── cifar10_cnn.pth         # Trọng số mô hình sau khi huấn luyện
│   ├── loss_curve.png          # Biểu đồ hàm mất mát theo epoch
│   └── sample_predictions.png  # Ảnh minh họa kết quả dự đoán
├── requirements.txt            # Danh sách thư viện Python cần thiết
├── .gitignore                  # Quy tắc bỏ qua file tạm & dataset
├── README.md                   # Hướng dẫn chạy, kiến trúc mô hình, kết quả đạt được
└── plan.md                     # File kế hoạch & theo dõi tiến độ này
```

### 6.2. Khung 5 ô code mẫu cho Kaggle Notebook

#### Ô code 1: Kiểm tra môi trường & GPU
```python
!nvidia-smi

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# Cố định seed để tái lập kết quả
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch version:", torch.__version__)
print("Using device:", device)
if device.type == "cuda":
    print("GPU name:", torch.cuda.get_device_name(0))
```

#### Ô code 2: Tải và nạp dữ liệu CIFAR-10
```python
CLASSES = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform
)
test_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=2)

print(f"Số ảnh train: {len(train_dataset)} | Số ảnh test: {len(test_dataset)}")
```

#### Ô code 3: Khai báo mô hình `TinyCNN`
```python
class TinyCNN(nn.Module):
    def __init__(self, num_classes=10):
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

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

model = TinyCNN(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print(model)
```

#### Ô code 4: Vòng lặp huấn luyện chuẩn 5 bước
```python
EPOCHS = 8
train_losses = []

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()          # 1. Xóa gradient cũ
        outputs = model(images)        # 2. Lan truyền xuôi (Forward)
        loss = criterion(outputs, labels)  # 3. Tính loss
        loss.backward()                # 4. Lan truyền ngược (Backward)
        optimizer.step()               # 5. Cập nhật trọng số

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)
    print(f"Epoch [{epoch + 1}/{EPOCHS}] - Loss: {avg_loss:.4f}")
```

#### Ô code 5: Đánh giá Accuracy, trực quan hóa & lưu model
```python
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100.0 * correct / total
print(f"Test Accuracy: {accuracy:.2f}% ({correct}/{total})")

# Vẽ biểu đồ Loss
plt.figure(figsize=(6, 4))
plt.plot(range(1, EPOCHS + 1), train_losses, marker="o")
plt.title("Training Loss theo Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=150)
plt.show()

# Trực quan hóa 8 ảnh mẫu trên tập test
images, labels = next(iter(test_loader))
with torch.no_grad():
    outputs = model(images.to(device))
    _, preds = torch.max(outputs, 1)

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    img = images[i].numpy() * 0.5 + 0.5  # Giải chuẩn hóa về [0, 1]
    img = np.clip(np.transpose(img, (1, 2, 0)), 0, 1)
    true_label = CLASSES[labels[i].item()]
    pred_label = CLASSES[preds[i].item()]
    color = "green" if true_label == pred_label else "red"
    ax.imshow(img)
    ax.set_title(f"Thật: {true_label}\nDự đoán: {pred_label}", color=color)
    ax.axis("off")

plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150)
plt.show()

# Lưu trọng số mô hình
torch.save(model.state_dict(), "cifar10_cnn.pth")
print("Đã lưu mô hình: cifar10_cnn.pth")
```

---

## 7. Danh Sách Việc Cần Làm Chi Tiết (To-Do List)

### Giai đoạn 0: Chuẩn bị khung dự án & mã nguồn local *(Đã hoàn tất)*
- [x] Tạo Notebook hoàn chỉnh [`notebooks/cifar10_tinycnn.ipynb`](notebooks/cifar10_tinycnn.ipynb) gồm đủ 5 ô code + 7 ô Markdown giải thích và phần Kết luận mẫu.
- [x] Tạo bộ script Python tái sử dụng tại [`src/model.py`](src/model.py), [`src/train.py`](src/train.py), [`src/predict.py`](src/predict.py).
- [x] Tạo [`requirements.txt`](requirements.txt), [`.gitignore`](.gitignore) và thư mục `outputs/`.
- [x] Kiểm tra cú pháp toàn bộ file `.py` và cấu trúc JSON / code của `.ipynb` không lỗi.
- [x] Viết hoàn chỉnh [`README.md`](README.md).

### Giai đoạn 1: Chuẩn bị & Thiết lập môi trường Kaggle (5–10 phút)
- [x] Đăng nhập Kaggle và xác minh số điện thoại (bắt buộc để bật GPU & Internet).
- [x] Tạo Notebook mới trên Kaggle (có thể chọn **File → Import Notebook** và tải lên `notebooks/cifar10_tinycnn.ipynb`).
- [ ] Kiểm tra lại bảng **Settings** bên phải sau khi import:
  - [x] Chọn **Accelerator**: `GPU T4 x2` *(đã kiểm tra nhận 2x Tesla T4)*.
  - [ ] Bật **Internet**: `On`.
- [x] Ô Markdown mở đầu đã được soạn sẵn trong `notebooks/cifar10_tinycnn.ipynb` *(chỉ cần điền thêm tên thành viên nhóm)*.
- [x] Chạy `!nvidia-smi` xác nhận 2x Tesla T4 *(nhớ chạy đủ cả phần `import torch` trong Ô code 1 để in `Using device: cuda`)*.

### Giai đoạn 2: Tải & Kiểm tra dữ liệu trên Kaggle (5 phút)
- [ ] Chạy **Ô code 2** để tải bộ CIFAR-10 tự động về `./data`.
- [ ] Kiểm tra output in đúng: `Số ảnh train: 50000 | Số ảnh test: 10000` và shape 1 batch `[64, 3, 32, 32]`.

### Giai đoạn 3: Xây dựng mô hình & Huấn luyện trên Kaggle (10 phút)
- [ ] Chạy **Ô code 3** để khai báo `TinyCNN` (545,098 tham số), `CrossEntropyLoss`, `Adam(lr=0.001)`.
- [ ] Chạy **Ô code 4** để huấn luyện trong `EPOCHS = 8` (có thể giảm xuống `5` nếu cần chạy nhanh hơn hoặc tăng lên `10` để tăng độ chính xác).
- [ ] Theo dõi log mỗi epoch: đảm bảo giá trị `Loss` **giảm đều** (ví dụ từ ~1.4 xuống ~0.6–0.8).
- [ ] Ghi lại thời gian huấn luyện thực tế trên GPU vào `README.md` và phần Kết luận của Notebook.

### Giai đoạn 4: Đánh giá, Trực quan hóa & Lưu kết quả trên Kaggle (10 phút)
- [ ] Chạy **Ô code 5** để tính `Test Accuracy` tổng thể và Accuracy từng lớp.
- [ ] Kiểm tra độ chính xác đạt mức mục tiêu (**~65%–75%** với 8 epochs).
- [ ] Kiểm tra biểu đồ `loss_curve.png` và ảnh dự đoán `sample_predictions.png` hiển thị rõ nét (nhãn đúng màu xanh, sai màu đỏ).
- [ ] Kiểm tra file trọng số `cifar10_cnn.pth` đã được tạo trong thư mục làm việc (`/kaggle/working/`).

### Giai đoạn 5: Hoàn thiện Notebook & Chốt bài nộp (5 phút)
- [x] Đã soạn sẵn ô Markdown giải thích trước mỗi ô code và khung ô Markdown **Kết luận** trong `notebooks/cifar10_tinycnn.ipynb`.
- [ ] Điền số liệu thực tế (`Test Accuracy`, thời gian chạy, lớp dễ nhầm) vào ô Markdown **Kết luận** và mục 5 của `README.md`.
- [ ] Chọn **Save Version** → **Save & Run All (Commit)** để xuất bản Notebook sạch không lỗi.
- [ ] Chỉnh quyền chia sẻ (Share → Public hoặc link theo yêu cầu giảng viên) và kiểm tra mở link ẩn danh xem có thấy đủ output không.
- [ ] *(Tùy chọn)* Tải `cifar10_cnn.pth`, `loss_curve.png`, `sample_predictions.png` từ Kaggle về thư mục `outputs/` local để lưu trữ và thử `python src/predict.py`.

### Giai đoạn 6: Chuẩn bị vấn đáp trước khi lên lớp (5 phút)
- [ ] Cả nhóm đọc lại mục **8. Bộ Câu Hỏi Vấn Đáp Nhanh** bên dưới.
- [ ] Mỗi thành viên nắm được 5 bước vòng lặp huấn luyện PyTorch và lý do dùng CNN + GPU.
- [ ] Mở sẵn bản Notebook đã Save Version (hoặc chụp sẵn ảnh kết quả phòng mất mạng khi thuyết trình).

---

## 8. Bộ Câu Hỏi Vấn Đáp Nhanh (Chuẩn Bị Trước Khi Lên Lớp)
1. **Tại sao không dùng ML truyền thống mà dùng PyTorch/CNN?**
   * *Trả lời:* Vì CIFAR-10 là ảnh màu 3 kênh có nền phức tạp, CNN có các bộ lọc tích chập (`Conv2d`) giúp tự động học đặc trưng không gian (cạnh, hình khối, màu sắc) mà không cần trích xuất thủ công.
2. **Vòng lặp huấn luyện PyTorch gồm 5 bước nào?**
   * *Trả lời:* `optimizer.zero_grad()` (xóa gradient cũ) $\rightarrow$ `model(x)` (lan truyền xuôi) $\rightarrow$ `criterion(...)` (tính loss) $\rightarrow$ `loss.backward()` (lan truyền ngược) $\rightarrow$ `optimizer.step()` (cập nhật trọng số).
3. **Tại sao phải bật GPU trên Kaggle?**
   * *Trả lời:* Phép toán tích chập trên 50.000 ảnh màu tốn rất nhiều phép nhân ma trận; chạy GPU giúp rút ngắn thời gian huấn luyện từ vài chục phút xuống còn khoảng 1–2 phút.
4. **Tại sao khi đánh giá lại cần `model.eval()` và `with torch.no_grad():`?**
   * *Trả lời:* `model.eval()` đưa mô hình về chế độ đánh giá (ổn định các lớp như Dropout/BatchNorm nếu có), còn `torch.no_grad()` tắt tính gradient giúp chạy nhanh hơn và tiết kiệm VRAM.
5. **Ý nghĩa của `transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` là gì?**
   * *Trả lời:* Chuẩn hóa giá trị pixel 3 kênh RGB từ `[0, 1]` về `[-1, 1]`, giúp mô hình hội tụ nhanh và ổn định hơn khi huấn luyện.