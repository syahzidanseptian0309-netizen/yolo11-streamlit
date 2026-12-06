
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from collections import Counter
import os

# ==============================
# KONFIGURASI DASHBOARD
# ==============================

st.set_page_config(
    page_title="YOLO11 TBS Detection",
    page_icon="🌴",
    layout="wide"
)

st.title("🌴 YOLO11 TBS Detection & Counting")
st.write("Dashboard Deteksi dan Penghitungan Tandan Buah Segar Kelapa Sawit")

# ==============================
# DAFTAR MODEL
# ==============================

MODEL_PATHS = {
    "YOLO11n": ["yolov11n.pt", "models/yolov11n.pt"],
    "YOLO11s": ["yolov11s.pt", "models/yolov11s.pt"],
    "YOLO11m": ["yolov11m.pt", "models/yolov11m.pt"]
}

available_models = {}

for model_name, paths in MODEL_PATHS.items():
    for path in paths:
        if os.path.exists(path):
            available_models[model_name] = path
            break

if not available_models:
    st.error("Tidak ada model YOLO yang ditemukan. Periksa file model di repository.")
    st.stop()

# ==============================
# LOAD MODEL
# ==============================

@st.cache_resource
def load_model(model_path):
    return YOLO(model_path)

# ==============================
# SIDEBAR
# ==============================

st.sidebar.header("⚙️ Pengaturan Deteksi")

selected_model = st.sidebar.selectbox(
    "Pilih Model YOLO",
    list(available_models.keys())
)

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.25,
    step=0.05
)

st.sidebar.info(
    "Pilih model dan atur tingkat confidence sebelum melakukan deteksi."
)

# ==============================
# UPLOAD GAMBAR
# ==============================

st.subheader("📷 Upload Gambar TBS")

uploaded_file = st.file_uploader(
    "Masukkan gambar untuk dideteksi",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gambar Original")
        st.image(image, use_container_width=True)

    if st.button("🔍 Mulai Deteksi", type="primary"):

        with st.spinner("Model sedang melakukan deteksi..."):

            model_path = available_models[selected_model]
            model = load_model(model_path)

            results = model.predict(
                image,
                conf=confidence
            )

            result = results[0]
            annotated_image = result.plot()

            with col2:
                st.subheader("Hasil Deteksi")
                st.image(
                    annotated_image[:, :, ::-1],
                    use_container_width=True
                )

            # ==============================
            # PERHITUNGAN OBJEK
            # ==============================

            if result.boxes is not None and len(result.boxes) > 0:

                class_ids = result.boxes.cls.cpu().numpy().astype(int)

                class_names = [
                    result.names[class_id]
                    for class_id in class_ids
                ]

                counts = Counter(class_names)
                total_objects = len(class_ids)

            else:
                counts = Counter()
                total_objects = 0

            # ==============================
            # HASIL DASHBOARD
            # ==============================

            st.divider()
            st.subheader("📊 Hasil Perhitungan")

            metric1, metric2 = st.columns(2)

            with metric1:
                st.metric("Total Objek Terdeteksi", total_objects)

            with metric2:
                st.metric("Model Digunakan", selected_model)

            st.subheader("Jumlah Objek Berdasarkan Kelas")

            if counts:
                st.dataframe(
                    [
                        {"Kelas": name, "Jumlah": count}
                        for name, count in counts.items()
                    ],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.warning("Tidak ada objek yang terdeteksi.")

            st.success("Proses deteksi selesai!")
