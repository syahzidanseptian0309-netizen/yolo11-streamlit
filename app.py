
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from collections import Counter
from io import BytesIO
import os
import pandas as pd

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="YOLO11 TBS Detection & Counting",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #F5F7F4;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #123D2D 0%, #1B503A 100%);
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] {
    background-color: #FFFFFF;
    border-radius: 10px;
}

section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {
    color: #173F2D !important;
}

section[data-testid="stSidebar"] [data-testid="stSlider"] {
    padding-top: 8px;
}

/* Header */
.header-card {
    background: linear-gradient(115deg, #123D2D, #276344);
    padding: 30px 34px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 24px rgba(18, 61, 45, 0.12);
}

.header-label {
    color: #D4E6D9;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

.header-title {
    font-size: 30px;
    font-weight: 800;
    margin: 0;
    color: white;
}

.header-subtitle {
    color: #E0EBE3;
    font-size: 14px;
    margin-top: 9px;
}

.status-pill {
    display: inline-block;
    background: rgba(255,255,255,0.14);
    color: #E5F4E9;
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 30px;
    padding: 7px 13px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

/* Section */
.section-heading {
    color: #173F2D;
    font-size: 19px;
    font-weight: 800;
    margin: 8px 0 5px 0;
}

.section-caption {
    color: #758279;
    font-size: 13px;
    margin-bottom: 18px;
}

/* Metric cards */
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #E8EDE8;
    box-shadow: 0 3px 12px rgba(30,60,40,0.035);
    min-height: 125px;
}

.metric-label {
    color: #78847C;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 12px;
}

.metric-value {
    color: #173F2D;
    font-size: 29px;
    font-weight: 800;
}

.metric-icon {
    font-size: 20px;
    margin-bottom: 8px;
}

/* Upload */
div[data-testid="stFileUploader"] {
    background: white;
    border: 1.5px dashed #A9BEAD;
    border-radius: 15px;
    padding: 15px;
}

/* Buttons */
.stButton > button {
    background: #1E6845;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 11px 22px;
    font-weight: 700;
    min-height: 45px;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #154B33;
    color: white;
    border: none;
}

/* Result container */
.result-box {
    background: white;
    padding: 18px;
    border-radius: 15px;
    border: 1px solid #E8EDE8;
}

.footer {
    text-align: center;
    color: #89958C;
    font-size: 11px;
    padding-top: 30px;
    border-top: 1px solid #E4EAE4;
    margin-top: 35px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E8EDE8;
    border-radius: 12px;
    overflow: hidden;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="header-card">
    <div class="header-label">SMART AGRICULTURE • COMPUTER VISION</div>
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:15px;">
        <div>
            <h1 class="header-title">🌴 YOLO11 TBS Detection & Counting</h1>
            <div class="header-subtitle">
                Dashboard Deteksi dan Penghitungan Tandan Buah Segar Kelapa Sawit
            </div>
        </div>
        <div class="status-pill">● SYSTEM READY</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# MODEL YOLO
# ==========================================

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

@st.cache_resource
def load_model(model_path):
    return YOLO(model_path)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:15px 5px 25px 5px;">
        <div style="font-size:38px;">🌴</div>
        <div style="font-size:20px; font-weight:800;">TBS GRADING AI</div>
        <div style="font-size:11px; color:#C7DCCE;">
            DETECTION CONTROL PANEL
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### ⚙️ Pengaturan Deteksi")

    if not available_models:
        st.error("File model YOLO tidak ditemukan.")
        st.info("Pastikan file model tersedia di repository.")
        st.stop()

    selected_model = st.selectbox(
        "Pilih Model YOLO",
        list(available_models.keys())
    )

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=1.00,
        value=0.25,
        step=0.05
    )

    st.markdown("---")

    st.markdown("### 📦 Model Tersedia")

    for model_name in available_models:
        st.markdown(f"✓ {model_name}")

    st.markdown("---")

    st.caption("YOLO11 • TBS Detection System")
    st.caption("Palm Oil Fresh Fruit Bunch Classification")


# ==========================================
# UPLOAD GAMBAR
# ==========================================

st.markdown(
    '<div class="section-heading">📷 Area Deteksi TBS</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-caption">Unggah gambar tandan buah segar untuk memulai proses deteksi dan penghitungan.</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Pilih gambar TBS",
    type=["jpg", "jpeg", "png"],
    help="Format yang didukung: JPG, JPEG, PNG"
)


# ==========================================
# PROSES DETEKSI
# ==========================================

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.markdown("#### Preview Gambar")

    preview_col, info_col = st.columns([2, 1])

    with preview_col:
        st.image(
            image,
            caption="Gambar TBS yang diunggah",
            use_container_width=True
        )

    with info_col:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">INFORMASI FILE</div>
            <div style="color:#173F2D; font-size:17px; font-weight:700;">
                Gambar TBS
            </div>
            <div style="color:#78847C; font-size:12px; margin-top:12px;">
                Format: JPG / JPEG / PNG
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")
        st.write(f"**Nama file:** {uploaded_file.name}")
        st.write(f"**Ukuran gambar:** {image.width} × {image.height} px")
        st.write(f"**Model:** {selected_model}")
        st.write(f"**Confidence:** {confidence:.2f}")

    st.write("")

    detect_button = st.button(
        "🔍  MULAI DETEKSI TBS",
        type="primary",
        use_container_width=True
    )

    if detect_button:

        try:
            with st.spinner("Model sedang menganalisis gambar TBS..."):

                model = load_model(available_models[selected_model])

                result = model.predict(
                    image,
                    conf=confidence,
                    verbose=False
                )[0]

                annotated_array = result.plot()
                annotated_image = Image.fromarray(
                    annotated_array[:, :, ::-1]
                )

                counts = Counter()

                if result.boxes is not None and len(result.boxes) > 0:
                    class_ids = (
                        result.boxes.cls.cpu().numpy().astype(int)
                    )

                    for class_id in class_ids:
                        counts[result.names[class_id]] += 1

                    confidence_values = (
                        result.boxes.conf.cpu().numpy()
                    )
                    avg_confidence = float(confidence_values.mean())

                else:
                    avg_confidence = 0

                total_objects = sum(counts.values())

                # Simpan hasil ke session
                st.session_state["detection_result"] = {
                    "image": annotated_image,
                    "counts": dict(counts),
                    "total": total_objects,
                    "confidence": avg_confidence,
                    "model": selected_model
                }

            st.success("Deteksi berhasil diselesaikan!")

        except Exception as e:
            st.error(f"Terjadi kesalahan saat deteksi: {e}")


# ==========================================
# HASIL DETEKSI
# ==========================================

if "detection_result" in st.session_state:

    data = st.session_state["detection_result"]

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">📊 Hasil Deteksi dan Penghitungan</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">Ringkasan hasil analisis berdasarkan objek yang berhasil dideteksi oleh model.</div>',
        unsafe_allow_html=True
    )

    counts = data["counts"]
    total = data["total"]

    # Identifikasi kelas matang dan mentah
    matang_count = sum(
        value for name, value in counts.items()
        if "matang" in name.lower()
    )

    mentah_count = sum(
        value for name, value in counts.items()
        if "mentah" in name.lower()
    )

    matang_percent = (
        (matang_count / total) * 100 if total > 0 else 0
    )

    mentah_percent = (
        (mentah_count / total) * 100 if total > 0 else 0
    )

    # Metric cards
    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">📦</div>
            <div class="metric-label">TOTAL OBJEK</div>
            <div class="metric-value">{total}</div>
        </div>
        """, unsafe_allow_html=True)

    with metric2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🟢</div>
            <div class="metric-label">TBS MATANG</div>
            <div class="metric-value">{matang_count}</div>
        </div>
        """, unsafe_allow_html=True)

    with metric3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🟡</div>
            <div class="metric-label">TBS MENTAH</div>
            <div class="metric-value">{mentah_count}</div>
        </div>
        """, unsafe_allow_html=True)

    with metric4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🎯</div>
            <div class="metric-label">RATA-RATA CONFIDENCE</div>
            <div class="metric-value">{data['confidence']:.1%}</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Visualisasi Hasil Deteksi")

    original_col, result_col = st.columns(2)

    with original_col:
        st.markdown("**Gambar Original**")
        st.image(image, use_container_width=True)

    with result_col:
        st.markdown("**Gambar Hasil Deteksi**")
        st.image(data["image"], use_container_width=True)

    # Download hasil
    buffer = BytesIO()
    data["image"].save(buffer, format="PNG")

    st.download_button(
        label="⬇️ Download Hasil Deteksi",
        data=buffer.getvalue(),
        file_name="hasil_deteksi_tbs.png",
        mime="image/png"
    )

    st.markdown("---")

    # Analisis kelas
    chart_col, table_col = st.columns([1, 1])

    with chart_col:
        st.markdown("#### Komposisi Hasil Grading")

        if total > 0:
            chart_data = pd.DataFrame({
                "Kategori": ["Matang", "Mentah"],
                "Jumlah": [matang_count, mentah_count]
            })

            st.bar_chart(
                chart_data.set_index("Kategori"),
                color="#28734B"
            )

            st.markdown(f"""
            **Persentase TBS Matang:** {matang_percent:.1f}%

            **Persentase TBS Mentah:** {mentah_percent:.1f}%
            """)
        else:
            st.info("Belum ada objek yang terdeteksi.")

    with table_col:
        st.markdown("#### Rincian Jumlah Objek")

        if counts:
            table_data = pd.DataFrame([
                {"Kategori": name, "Jumlah Terdeteksi": count}
                for name, count in counts.items()
            ])

            st.dataframe(
                table_data,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("Tidak ada objek yang terdeteksi.")

    st.caption(
        f"Model yang digunakan: {data['model']} | "
        f"Confidence threshold: {confidence:.2f}"
    )


else:

    st.markdown("""
    <div style="
        background:white;
        border:1px solid #E8EDE8;
        border-radius:15px;
        padding:35px 20px;
        text-align:center;
        margin-top:20px;
    ">
        <div style="font-size:42px;">🌴</div>
        <div style="
            color:#173F2D;
            font-size:18px;
            font-weight:800;
            margin-top:10px;
        ">
            Sistem Siap Digunakan
        </div>
        <div style="
            color:#78847C;
            font-size:13px;
            margin-top:8px;
        ">
            Unggah gambar TBS dan tekan tombol Mulai Deteksi
            untuk melihat hasil klasifikasi.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <b>YOLO11 TBS Detection & Counting</b><br>
    Sistem Deteksi dan Penghitungan Tandan Buah Segar Kelapa Sawit<br>
    Computer Vision Based Monitoring System
</div>
""", unsafe_allow_html=True)
