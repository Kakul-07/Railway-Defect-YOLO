import requests
import streamlit as st
from PIL import Image
import io
from collections import Counter

API_URL = "https://railway-defect-yolo.onrender.com"

CLASSES = [
    "Cracks",
    "Flakings",
    "Grooves",
    "Joints",
    "Shellings",
    "Spallings",
    "Squats"
]

st.set_page_config(
    page_title="Railway Defect Detection",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.hero {
    background: linear-gradient(120deg, #142b45, #203e59);
    padding: 30px;
    border-radius: 14px;
    margin-bottom: 25px;
    border: 1px solid #35516d;
}
.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}
.hero p {
    color: #c5d4e3;
    font-size: 16px;
}
.section-title {
    font-size: 23px;
    font-weight: 600;
    margin-top: 25px;
    margin-bottom: 15px;
}
.info-card {
    background: #192536;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #30445c;
    margin-bottom: 15px;
}
.info-card h3 {
    color: #8bbcff;
    font-size: 17px;
}
div[data-testid="stMetric"] {
    background: #192536;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #30445c;
}
div[data-testid="stFileUploader"] {
    background: #192536;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


st.sidebar.title("Railway Defect Detection")
st.sidebar.markdown("---")
st.sidebar.subheader("Model Information")

st.sidebar.info("""
**Model:** YOLO11

**Framework:** Ultralytics

**Backend:** FastAPI

**Frontend:** Streamlit

**Defect Classes:** 7
""")

st.sidebar.markdown("---")
st.sidebar.subheader("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05
)

st.sidebar.markdown("---")
st.sidebar.subheader("Supported Defects")

for class_name in CLASSES:
    st.sidebar.markdown(f"• {class_name}")


st.markdown("""
<div class="hero">
    <h1>🚆 Railway Track Defect Detection</h1>
    <p>
    An AI-powered railway inspection system using YOLO
    to identify and locate surface defects in railway tracks.
    </p>
</div>
""", unsafe_allow_html=True)


col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Detection Model", "YOLO11")

with col2:
    st.metric("Defect Categories", "7")

with col3:
    st.metric("Detection Mode", "Image")


st.markdown(
    '<div class="section-title">Upload Railway Track Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a railway track image",
    type=["jpg", "jpeg", "png", "webp"]
)


if uploaded_file:

    image_bytes = uploaded_file.getvalue()

    try:
        original_image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

    except Exception:
        st.error("Invalid image file.")
        st.stop()

    st.markdown("---")

    with st.spinner("Analyzing railway track image..."):

        try:

            response = requests.post(
                f"{API_URL}/predict",
                files={
                    "file": (
                        uploaded_file.name,
                        image_bytes,
                        uploaded_file.type
                    )
                },
                params={"conf": confidence},
                timeout=120
            )

            response.raise_for_status()
            data = response.json()

            image_response = requests.post(
                f"{API_URL}/predict/image",
                files={
                    "file": (
                        uploaded_file.name,
                        image_bytes,
                        uploaded_file.type
                    )
                },
                params={"conf": confidence},
                timeout=120
            )

            image_response.raise_for_status()

            annotated_image = Image.open(
                io.BytesIO(image_response.content)
            ).convert("RGB")

        except requests.exceptions.ConnectionError:
            st.error("Backend is not running. Start FastAPI first.")
            st.stop()

        except requests.exceptions.RequestException as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

    detections = data["detections"]

    counts = Counter(
        detection["class_name"]
        for detection in detections
    )

    st.success("Image analysis completed successfully!")

    st.markdown(
        '<div class="section-title">Image Comparison</div>',
        unsafe_allow_html=True
    )

    image_col1, image_col2 = st.columns(2)

    with image_col1:
        st.subheader("Original Image")
        st.image(
            original_image,
            use_container_width=True
        )

    with image_col2:
        st.subheader("Detected Image")
        st.image(
            annotated_image,
            use_container_width=True
        )

    image_buffer = io.BytesIO()

    annotated_image.save(
        image_buffer,
        format="JPEG"
    )

    st.download_button(
        label="Download Detected Image",
        data=image_buffer.getvalue(),
        file_name="railway_defect_detection.jpg",
        mime="image/jpeg",
        use_container_width=True
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Detection Summary</div>',
        unsafe_allow_html=True
    )

    total = len(detections)

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric("Total Defects", total)

    with metric2:
        categories_found = sum(
            1 for name in CLASSES
            if counts.get(name, 0) > 0
        )
        st.metric("Categories Found", categories_found)

    with metric3:
        avg_confidence = (
            sum(d["confidence"] for d in detections) / total * 100
            if total else 0
        )

        st.metric(
            "Average Confidence",
            f"{avg_confidence:.2f}%"
        )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Defect-wise Statistics</div>',
        unsafe_allow_html=True
    )

    stat_columns = st.columns(4)

    for index, class_name in enumerate(CLASSES):

        with stat_columns[index % 4]:
            st.metric(
                class_name,
                counts.get(class_name, 0)
            )

    if detections:

        st.markdown("---")

        st.markdown(
            '<div class="section-title">Detection Details</div>',
            unsafe_allow_html=True
        )

        table_data = []

        for index, detection in enumerate(detections, 1):

            table_data.append({
                "Detection": index,
                "Defect": detection["class_name"],
                "Confidence": f"{detection['confidence'] * 100:.2f}%",
                "X1": detection["bbox"]["x1"],
                "Y1": detection["bbox"]["y1"],
                "X2": detection["bbox"]["x2"],
                "Y2": detection["bbox"]["y2"]
            })

        st.dataframe(
            table_data,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No defects detected in this image.")

else:

    st.markdown("""
    <div class="info-card">
        <h3>How to use this application</h3>
        <p>
        1. Upload a railway track image.<br><br>
        2. Adjust the detection confidence threshold.<br><br>
        3. Wait for the YOLO model to analyze the image.<br><br>
        4. View detected defects, confidence scores and statistics.<br><br>
        5. Download the annotated detection image.
        </p>
    </div>
    """, unsafe_allow_html=True)


st.markdown("---")

st.markdown(
    "<center>Railway Track Defect Detection | Powered by YOLO and FastAPI</center>",
    unsafe_allow_html=True
)