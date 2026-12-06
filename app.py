import streamlit as st
from ultralytics import YOLO
from PIL import Image
from collections import Counter
import os

st.set_page_config(
    page_title="YOLO11 TBS Detection",
    page_icon="🌴",
    layout="wide"
)

st.title("🌴 YOLO11 TBS Detection & Counting")
st.write("Dashboard Deteksi dan Penghitungan Tandan Buah Segar Kelapa Sawit")

# Daftar model
MODEL_PATHS = {
    "YOLO11n": "yolov11n.pt",
    "YOLO11s": "yolov11s.pt",
    "YOLO11m": "yolov11m.pt"
}

available_models = {
    name: path
    for name, path in MODEL_PATHS.items()
    if os.path.isfile(path)
}

if not available_models:
    st.error("File model YOLO tidak ditemukan.")
    st.stop()

@st.cache_resource
def load_model(model_path):
    return YOLO(model_path)

# Sidebar
st.sidebar.header("⚙️ Pengaturan Deteksi")

selected_model = st.sidebar.selectbox(
    "Pilih Model YOLO",
    list(available_models.keys())
)

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.1, 1.0, 0.25, 0.05
)

st.sidebar.success(f"{len(available_models)} model tersedia")

# Upload gambar
st.subheader("📷 Upload Gambar TBS")

uploaded_file = st.file_uploader(
    "Pilih gambar TBS",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gambar Original")
        st.image(image, use_container_width=True)

    if st.button("🔍 Mulai Deteksi", type="primary"):

        try:
            with st.spinner("Sedang melakukan deteksi..."):

                model = load_model(available_models[selected_model])

                result = model.predict(
                    image,
                    conf=confidence,
                    verbose=False
                )[0]

                annotated_image = result.plot()

            with col2:
                st.subheader("Hasil Deteksi")
                st.image(
                    annotated_image[:, :, ::-1],
                    use_container_width=True
                )

            counts = Counter()

            if result.boxes is not None and len(result.boxes) > 0:
                class_ids = result.boxes.cls.cpu().numpy().astype(int)

                for class_id in class_ids:
                    counts[result.names[class_id]] += 1

            st.divider()
            st.subheader("📊 Hasil Perhitungan")

            metric1, metric2 = st.columns(2)

            with metric1:
                st.metric("Total Objek", sum(counts.values()))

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

            st.success("Deteksi berhasil diselesaikan!")

        except Exception as e:
            st.error(f"Terjadi kesalahan saat deteksi: {e}")
