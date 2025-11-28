# 🚗 Ứng dụng nhận diện hư hỏng xe

Ứng dụng web sử dụng Python và Detectron2 để nhận diện hư hỏng trên xe ô tô từ ảnh.

## ✨ Tính năng

- 📤 Upload ảnh xe để kiểm tra hư hỏng
- 🔍 Tự động phát hiện và đánh dấu các vùng hư hỏng
- 📊 Hiển thị thông tin chi tiết về từng hư hỏng (độ tin cậy, vị trí, kích thước)
- ⚙️ Điều chỉnh ngưỡng độ tin cậy để tối ưu kết quả

## 📋 Yêu cầu hệ thống

- Python 3.8 trở lên
- Môi trường ảo (virtual environment) - **Khuyến nghị mạnh**
- CUDA (tùy chọn, để tăng tốc với GPU)
- Đã có model đã train sẵn tại: `detectron2-model/detectron2/output/model_final.pth`

## 🚀 Cài đặt

### Bước 1: Tạo và kích hoạt môi trường ảo

**Tạo môi trường ảo:**
```bash
python -m venv venv
```

**Kích hoạt môi trường ảo:**

*Trên Windows:*
```bash
venv\Scripts\activate
```

*Trên Linux/Mac:*
```bash
source venv/bin/activate
```

**Lưu ý:** Bạn sẽ thấy `(venv)` xuất hiện ở đầu dòng lệnh khi môi trường ảo được kích hoạt.

### Bước 2: Cài đặt Detectron2

Detectron2 cần được cài đặt từ source. Tham khảo [hướng dẫn chính thức](https://github.com/facebookresearch/detectron2/blob/main/INSTALL.md).

**Trên Windows (với Visual Studio Build Tools):**
```bash
# Cài đặt từ git (khuyến nghị)
pip install git+https://github.com/facebookresearch/detectron2.git
```

**Hoặc build từ source:**
```bash
git clone https://github.com/facebookresearch/detectron2.git
cd detectron2
pip install -e .
```

**Lưu ý:** Trên Windows, bạn cần cài đặt Visual Studio Build Tools với C++ compiler.

### Bước 3: Cài đặt các dependencies khác

```bash
pip install -r requirements.txt
```

## 💻 Chạy ứng dụng

**Đảm bảo môi trường ảo đã được kích hoạt:**
```bash
# Nếu chưa kích hoạt, chạy lệnh sau:
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

**Chạy ứng dụng:**
```bash
streamlit run app/app.py
```

Ứng dụng sẽ mở tự động trong trình duyệt tại địa chỉ `http://localhost:8501`

## 📁 Cấu trúc thư mục

```
.
├── app/
│   ├── __init__.py             # Đánh dấu thư mục app là một package Python
│   └── app.py                  # File chính của ứng dụng Streamlit (giao diện)
├── backend/
│   ├── __init__.py             # Package backend
│   └── model_inference.py      # Module load model Detectron2 và inference
├── detectron2-model/
│   └── detectron2/
│       ├── output/
│       │   └── model_final.pth    # Model đã train
│       ├── configs/
│       │   └── COCO-InstanceSegmentation/
│       │       └── mask_rcnn_R_50_FPN_3x.yaml
│       ├── img/                    # Thư mục ảnh
│       └── val/                    # Thư mục validation
│           └── COCO_val_annos.json
├── requirements.txt            # Danh sách dependencies
└── README.md                   # File hướng dẫn này
```

## 🎯 Cách sử dụng

1. **Khởi động ứng dụng**: Chạy lệnh `streamlit run app/app.py` từ thư mục gốc của dự án
2. **Upload ảnh**: Click vào "Browse files" và chọn ảnh xe cần kiểm tra
3. **Điều chỉnh ngưỡng**: Sử dụng slider trong sidebar để điều chỉnh ngưỡng độ tin cậy
4. **Xem kết quả**: Ứng dụng sẽ tự động phân tích và hiển thị:
   - Ảnh gốc và ảnh đã đánh dấu hư hỏng
   - Số lượng hư hỏng phát hiện được
   - Chi tiết từng vùng hư hỏng

## 🔧 Xử lý lỗi

### Lỗi: "Module not found" hoặc "No module named..."
- Đảm bảo môi trường ảo đã được kích hoạt
- Kiểm tra xem bạn đang ở đúng môi trường ảo: `(venv)` phải xuất hiện ở đầu dòng lệnh
- Cài đặt lại dependencies trong môi trường ảo đã kích hoạt

### Lỗi: "Không tìm thấy file model"
- Kiểm tra đường dẫn đến file `model_final.pth` trong `model_inference.py`
- Đảm bảo model đã được train và lưu tại đúng vị trí

### Lỗi: "Module detectron2 not found"
- Cài đặt lại detectron2 theo hướng dẫn ở trên
- Kiểm tra Python version (cần >= 3.8)
- Trên Windows, đảm bảo đã cài Visual Studio Build Tools

### Lỗi: "CUDA out of memory"
- Giảm kích thước ảnh đầu vào
- Hoặc chạy trên CPU bằng cách set `MODEL.DEVICE = "cpu"` trong `model_inference.py`

### Lỗi khi import detectron2
- Thử cài đặt lại: `pip uninstall detectron2 -y && pip install git+https://github.com/facebookresearch/detectron2.git`
- Kiểm tra version PyTorch tương thích
- Xem thêm tại: https://detectron2.readthedocs.io/en/latest/tutorials/install.html

## 📝 Ghi chú

- **Luôn sử dụng môi trường ảo** để tránh xung đột dependencies
- Để tắt môi trường ảo: `deactivate`
- Model được train với dataset COCO format
- Model chỉ nhận diện 1 class: "damage" (hư hỏng)
- Ảnh đầu vào nên có độ phân giải tốt để kết quả chính xác hơn
- Ngưỡng độ tin cậy mặc định là 0.7, có thể điều chỉnh tùy nhu cầu

## 🤝 Đóng góp

Mọi đóng góp và đề xuất đều được chào đón!

## 📄 License

Dự án này được phát triển cho mục đích học tập và nghiên cứu.

