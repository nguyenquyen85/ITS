import streamlit as st
import cv2
import numpy as np
from PIL import Image
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.model_inference import CarDamageDetector


# ======================
# Cấu hình & tiện ích
# ======================

st.set_page_config(
    page_title="Nhận diện hư hỏng ô tô",  # Tiêu đề tab trình duyệt
    page_icon="🚗",                        # Icon nhỏ bên cạnh tiêu đề
    layout="wide",                        # Giao diện full chiều ngang
)

# Tiêu đề lớn trên giao diện
st.title("🚗 Ứng dụng nhận diện hư hỏng ô tô")
# Đường gạch ngang phân tách phần đầu trang với nội dung
st.markdown("---")


def estimate_damage_type(part_name: str, severity: str) -> str:
    """Đoán loại hư hỏng (trầy/nứt/móp/biến dạng) dựa trên tên lớp (class) và mức độ."""
    name = (part_name or "").lower()
    if "scratch" in name or "trầy" in name or "tray" in name:
        return "Trầy xước"
    if "crack" in name or "nứt" in name or "nut" in name:
        return "Nứt"
    if "dent" in name or "móp" in name or "bẹp" in name:
        return "Móp"
    if "deform" in name or "biến dạng" in name or "bien dang" in name:
        return "Biến dạng"

    # Suy đoán theo mức độ
    if severity == "Minor":
        return "Trầy xước nhẹ"
    if severity == "Moderate":
        return "Móp / trầy vừa"
    return "Biến dạng / nứt nặng"


def classify_severity(area_ratio: float, confidence: float) -> str:
    """Phân loại mức độ hư hỏng theo % diện tích vùng hư hỏng so với toàn ảnh và độ tin cậy."""
    if area_ratio < 0.03 and confidence < 0.7:
        return "Minor"
    if area_ratio < 0.1:
        return "Moderate"
    return "Severe"


def recommendation_from_severity(severity: str) -> str:
    """Trả về khuyến nghị (sửa/thay) tương ứng với mức độ hư hỏng."""
    if severity == "Severe":
        return "Thay mới"
    if severity == "Moderate":
        return "Sửa chữa + sơn"
    return "Sơn dặm / xử lý nhẹ"


def estimate_cost_and_time(severity: str) -> tuple[int, str]:
    """(Không còn dùng trong bảng) – Hàm ví dụ ước lượng chi phí & thời gian theo mức độ."""
    if severity == "Minor":
        return 500_000, "1–2 giờ"
    if severity == "Moderate":
        return 1_500_000, "3–4 giờ"
    return 4_000_000, "0.5–1 ngày"


# ======================
# Khởi tạo & load model AI
# ======================

@st.cache_resource
def load_model():
    """Load model Detectron2 một lần và cache lại để không phải load nhiều lần (tốn thời gian)."""
    try:
        detector = CarDamageDetector()
        return detector
    except Exception as e:
        st.error(f"Lỗi khi load model: {str(e)}")
        return None


with st.spinner("Đang tải model AI phân tích hư hỏng..."):
    detector = load_model()  # Gọi hàm load model

if detector is None:
    # Nếu không load được model thì hiển thị hướng dẫn kiểm tra
    st.error("❌ Không thể tải model. Vui lòng kiểm tra lại:")
    st.markdown(
        """
        1. Model file có tồn tại tại: `GTTM/detectron2-model/detectron2/output/model_final.pth`  
        2. Detectron2 đã được cài đặt đúng cách  
        3. Chạy `python setup.py` để kiểm tra môi trường  
        4. Chạy `python test_model.py` để test model  
        """
    )
    st.stop()


# ======================
# Sidebar: Cài đặt phân tích
# ======================

st.sidebar.header("⚙️ Cài đặt phân tích")
confidence_threshold = st.sidebar.slider(
    "Ngưỡng độ tin cậy (confidence)",
    min_value=0.0,
    max_value=1.0,
    value=0.7,
    step=0.05,
    help=(
        "Chỉ giữ lại các vùng hư hỏng có độ tin cậy lớn hơn ngưỡng này. "
        "Kéo sang phải thì kết quả ít hơn nhưng chắc chắn hơn."
    ),
)


# ======================
# Khu vực upload ảnh (tự động phân tích khi có ảnh)
# ======================

st.subheader("📤 Tải ảnh ô tô lên hệ thống")
uploaded_file = st.file_uploader(
    "Chọn hoặc kéo thả ảnh xe ô tô (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
    help="Ảnh nên chụp toàn bộ khu vực thân xe cần kiểm tra.",
)

result_image = None           # Ảnh sau khi model vẽ khung hư hỏng
report_rows: list[dict] = []  # Danh sách dòng báo cáo chi tiết
summary_text = ""             # Chuỗi mô tả/khuyến nghị tổng quan
num_damages = 0               # Số vùng hư hỏng phát hiện được

if uploaded_file is not None:
    # Đã có file: đọc ảnh từ file uploader
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    # Ngay khi có ảnh, tự động chạy phân tích
    # Chuyển sang BGR cho OpenCV / detectron2
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    with st.spinner("Đang phân tích ảnh bằng AI..."):
        try:
            # Gọi model để nhận diện hư hỏng
            result_image, num_damages, damage_info = detector.detect_damage(
                image_bgr,
                confidence_threshold=confidence_threshold,
            )
        except Exception as e:
            st.error(f"Lỗi khi xử lý ảnh: {str(e)}")
            st.exception(e)
            st.stop()

    # ======================
    # Hiển thị 2 ảnh song song: ảnh gốc & ảnh đã phân tích
    # ======================
    st.markdown("### 🔎 So sánh ảnh gốc & ảnh sau phân tích")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Ảnh gốc (Original)**")
        st.image(image, use_container_width=True)

    with col_right:
        st.markdown("**Ảnh sau phân tích (Analyzed)**")
        st.image(result_image, use_container_width=True)

    # ======================
    # Tính toán & tạo bảng báo cáo chi tiết hư hỏng
    # ======================
    st.markdown("---")
    st.markdown("### 📊 Báo cáo thống kê hư hỏng")

    img_area = image_np.shape[0] * image_np.shape[1]  # Tổng diện tích ảnh (pixel)

    if num_damages > 0 and damage_info:
        st.success(f"✅ Phát hiện {num_damages} vùng hư hỏng trên thân xe.")

        total_damage_area = 0.0
        report_rows = []

        for info in damage_info:
            # Bbox ở dạng [x, y, w, h] theo pixel
            x, y, w, h = info["bbox"]
            area = w * h
            total_damage_area += area
            area_ratio = area / img_area if img_area else 0.0

            # Mức độ hư hỏng (Minor/Moderate/Severe) và chuyển sang tiếng Việt
            severity = classify_severity(area_ratio, info["confidence"])
            severity_vi = {
                "Minor": "Nhẹ",
                "Moderate": "Trung bình",
                "Severe": "Nặng",
            }.get(severity, severity)

            # Loại hư hỏng (trầy/nứt/móp/biến dạng)
            damage_type = estimate_damage_type(info.get("part"), severity)
            # Khuyến nghị sửa chữa/thay mới
            rec = recommendation_from_severity(severity)

            # Ước lượng kích thước theo mm (giả định đơn giản 0.5 mm / pixel)
            max_edge_px = max(w, h)
            approx_mm = max_edge_px * 0.5
            size_text = f"~{approx_mm:.0f} mm"

            # Một dòng trong bảng báo cáo
            row = {
                "Bộ phận cần sửa chữa": info.get("part", "Không xác định"),
                "Loại hư hỏng": damage_type,
                "Mức độ": severity_vi,
                "Kích thước ước tính": size_text,
                "% diện tích": f"{area_ratio * 100:.1f}%",
                "Khuyến nghị": rec,
                "Độ tin cậy": f"{info['confidence'] * 100:.0f}%",
                "Ghi chú": "Kích thước chỉ mang tính ước lượng theo ảnh.",
            }
            report_rows.append(row)

        # Tổng phần trăm diện tích hư hỏng trên toàn ảnh
        damage_ratio = total_damage_area / img_area if img_area else 0.0
        st.metric("Tổng % diện tích hư hỏng ước tính", f"{damage_ratio * 100:.1f}%")

        # Hiển thị bảng báo cáo chi tiết
        st.dataframe(
            report_rows,
            use_container_width=True,
            hide_index=True,
        )

        # Tách danh sách tên các bộ phận xe bị hư (không trùng lặp)
        damaged_parts = sorted(
            {
                row["Bộ phận cần sửa chữa"]
                for row in report_rows
                if row.get("Bộ phận cần sửa chữa") and row["Bộ phận cần sửa chữa"] != "Không xác định"
            }
        )
        
        # Đưa ra khuyến nghị tổng quan dựa trên tổng diện tích & số lượng vùng hư hỏng
        st.markdown("### 🛠️ Khuyến nghị tổng quan")
        if damage_ratio > 0.25 or num_damages >= 5:
            summary_text = (
                "Khuyến nghị **thay mới** một số/bộ phận lớn trên thân xe.\n"
                f"- Diện tích hư hỏng tương đối lớn: khoảng {damage_ratio * 100:.1f}% bề mặt ảnh.\n"
                f"- Số vùng hư hỏng được phát hiện: {num_damages}."
            )
            st.warning(summary_text)
        else:
            summary_text = (
                "Có thể ưu tiên **sửa chữa** và dặm sơn tại các khu vực hư hỏng.\n"
                f"- Diện tích hư hỏng ước tính: {damage_ratio * 100:.1f}% bề mặt ảnh.\n"
                f"- Số vùng hư hỏng được phát hiện: {num_damages}."
            )
            st.info(summary_text)

    else:
        # Model chạy xong nhưng không tìm thấy vùng hư hỏng nào
        st.info("ℹ️ Không phát hiện hư hỏng nào trong ảnh này.")

else:
    # Chưa chọn ảnh: hiển thị hướng dẫn đơn giản
    st.info("Vui lòng tải ảnh xe ô tô lên để bắt đầu phân tích.")


# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray; font-size: 0.85rem;'>
        Ứng dụng nhận diện hư hỏng ô tô sử dụng Detectron2 & Streamlit.
    </div>
    """,
    unsafe_allow_html=True,
)
