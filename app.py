import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, UnidentifiedImageError

st.set_page_config(
    page_title="PneumoScan AI",
    page_icon="🫁",
    layout="wide"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "pneumonia_vgg16.keras",
        compile=False
    )

model = load_model()

st.markdown("""
<style>
.main {
    background: linear-gradient(135deg, #eef7ff, #ffffff);
}

.title {
    text-align: center;
    font-size: 48px;
    font-weight: 800;
    color: #075985;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 19px;
    color: #475569;
    margin-bottom: 30px;
}

.card {
    background: white;
    padding: 25px;
    border-radius: 20px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.08);
    border: 1px solid #e2e8f0;
}

.result-normal {
    background: linear-gradient(135deg, #dcfce7, #f0fdf4);
    border: 2px solid #22c55e;
    border-radius: 20px;
    padding: 25px;
    text-align: center;
}

.result-pneumonia {
    background: linear-gradient(135deg, #fee2e2, #fff1f2);
    border: 2px solid #ef4444;
    border-radius: 20px;
    padding: 25px;
    text-align: center;
}

.confidence {
    background: linear-gradient(135deg, #e0f2fe, #f0f9ff);
    border-radius: 18px;
    padding: 20px;
    margin-top: 20px;
    text-align: center;
    font-size: 20px;
    font-weight: 600;
    color: #075985;
}

.confidence-value {
    font-size: 38px;
    font-weight: 800;
    margin-top: 8px;
}

.footer {
    text-align: center;
    color: #64748b;
    margin-top: 40px;
    font-size: 14px;
}

.warning {
    background: #fff7ed;
    border: 1px solid #fb923c;
    border-radius: 12px;
    padding: 15px;
    color: #9a3412;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="title">🫁 PneumoScan AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Chest X-Ray Pneumonia Detection using VGG16 Transfer Learning</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.markdown("### 📤 Upload Chest X-Ray")

uploaded_file = st.file_uploader(
    "Choose a chest X-ray image",
    type=["jpg", "jpeg", "png"]
)

st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file is not None:

    if uploaded_file.name.startswith("._"):
        st.error(
            "❌ Invalid file selected. "
            "This is a macOS hidden metadata file. "
            "Please select the actual X-ray image, not the file starting with '._'."
        )
        st.stop()

    if uploaded_file.size < 1000:
        st.error(
            "❌ This file is too small to be a valid X-ray image. "
            "Please select the original image."
        )
        st.stop()

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error(
            "❌ Unable to read this image. "
            "Please upload a valid JPG, JPEG or PNG chest X-ray."
        )
        st.stop()

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:

        st.markdown(
            '<div class="card">',
            unsafe_allow_html=True
        )

        st.markdown("### 🩻 Uploaded X-Ray")

        st.image(
            image,
            caption="Chest X-Ray",
            use_container_width=True
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:

        st.markdown(
            '<div class="card">',
            unsafe_allow_html=True
        )

        st.markdown("### 🔬 AI Analysis")

        st.write(
            "Upload a chest X-ray and click the button below "
            "to analyze it using the trained VGG16 model."
        )

        analyze = st.button(
            "🔮 Analyze X-Ray",
            use_container_width=True
        )

        if analyze:

            with st.spinner("🧠 VGG16 is analyzing the X-ray..."):

                img = image.resize((224, 224))

                img_array = np.array(img).astype("float32")
                img_array = img_array / 255.0
                img_array = np.expand_dims(img_array, axis=0)

                prediction = model.predict(
                    img_array,
                    verbose=0
                )

                score = float(prediction[0][0])

            if score >= 0.5:

                confidence = score * 100

                st.markdown(
                    f"""
                    <div class="result-pneumonia">
                        <div style="font-size:55px;">⚠️</div>
                        <h2>PNEUMONIA DETECTED</h2>
                        <p>
                        The VGG16 model predicts the uploaded
                        X-ray as Pneumonia.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                confidence = (1 - score) * 100

                st.markdown(
                    f"""
                    <div class="result-normal">
                        <div style="font-size:55px;">✅</div>
                        <h2>NORMAL</h2>
                        <p>
                        The VGG16 model predicts the uploaded
                        X-ray as Normal.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown(
                f"""
                <div class="confidence">
                    <div>🤖 Prediction Confidence</div>
                    <div class="confidence-value">
                        {confidence:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(
                min(confidence / 100, 1.0)
            )

        st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="footer">
        🧠 Powered by VGG16 Transfer Learning |
        🫁 PneumoScan AI |
        For educational and demonstration purposes only
    </div>
    """,
    unsafe_allow_html=True
)