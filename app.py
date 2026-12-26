

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MNIST AI Digit Recognition",
    page_icon="🔢",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #2563EB;
}
.subtitle {
    text-align: center;
    font-size: 17px;
    color: gray;
}
.result-box {
    padding: 20px;
    border-radius: 12px;
    background-color: #E8F5E9;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_cnn_model():
    return tf.keras.models.load_model(
        "mnist_cnn_model.keras"
    )

model = load_cnn_model()

# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🔢 MNIST Handwritten Digit Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Deep Learning powered by Convolutional Neural Networks</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Upload a handwritten digit image to predict "
    "the digit using our trained CNN model."
)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("About Project")

    st.write(
        "This project uses a Convolutional Neural "
        "Network to recognize handwritten digits."
    )

    st.subheader("Technologies")

    st.write("- Python")
    st.write("- TensorFlow")
    st.write("- Keras")
    st.write("- Streamlit")
    st.write("- NumPy")
    st.write("- Matplotlib")

    st.divider()

    if st.button("Clear Prediction History"):
        st.session_state.history = []
        st.rerun()

# ==========================================
# MAIN LAYOUT
# ==========================================

left_col, right_col = st.columns(2)

with left_col:

    st.subheader("Upload Handwritten Digit")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"],
        key="digit_upload"
    )

# ==========================================
# PREPROCESSING
# ==========================================

def preprocess_image(uploaded_image):

    image = Image.open(uploaded_image).convert("L")

    image = ImageOps.autocontrast(image)

    image_array = np.array(image)

    if np.mean(image_array) > 127:
        binary = image_array < 160
    else:
        binary = image_array > 160

    coords = np.argwhere(binary)

    if len(coords) == 0:
        return None, None

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    cropped = binary[
        y_min:y_max + 1,
        x_min:x_max + 1
    ]

    digit_image = (cropped * 255).astype("uint8")

    digit_pil = Image.fromarray(digit_image)

    digit_pil.thumbnail((20, 20))

    canvas = Image.new("L", (28, 28), 0)

    x_offset = (28 - digit_pil.width) // 2
    y_offset = (28 - digit_pil.height) // 2

    canvas.paste(digit_pil, (x_offset, y_offset))

    processed = np.array(canvas).astype("float32") / 255.0

    processed = processed.reshape(1, 28, 28, 1)

    return processed, canvas

# ==========================================
# PREDICTION
# ==========================================

if uploaded_file is not None:

    original = Image.open(
        uploaded_file
    ).convert("RGB")

    with left_col:

        st.image(
            original,
            caption="Uploaded Image",
            width=250
        )

    processed, preview = preprocess_image(
        uploaded_file
    )

    if processed is not None:

        prediction = model.predict(
            processed,
            verbose=0
        )

        probabilities = prediction[0]

        predicted_digit = int(
            np.argmax(probabilities)
        )

        confidence = float(
            np.max(probabilities) * 100
        )

        with right_col:

            st.subheader("Prediction Result")

            st.metric(
                "Predicted Digit",
                predicted_digit
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            st.image(
                preview,
                caption="Processed CNN Input",
                width=150
            )

        # Save prediction history once per upload
        if "last_upload" not in st.session_state:
            st.session_state.last_upload = None

        upload_key = (
            uploaded_file.name,
            uploaded_file.size
        )

        if upload_key != st.session_state.last_upload:

            st.session_state.history.append({
                "Image": uploaded_file.name,
                "Prediction": predicted_digit,
                "Confidence": f"{confidence:.2f}%"
            })

            st.session_state.last_upload = upload_key

        # Confidence graph
        st.divider()

        st.subheader("Prediction Probability Graph")

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.bar(
            range(10),
            probabilities
        )

        ax.set_xlabel("Digit")
        ax.set_ylabel("Probability")
        ax.set_xticks(range(10))

        ax.set_title("CNN Confidence Scores")

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.error("No digit detected. Upload a clearer image.")

# ==========================================
# PREDICTION HISTORY
# ==========================================

st.divider()

st.subheader("Prediction History")

if st.session_state.history:

    st.dataframe(
        st.session_state.history,
        use_container_width=True
    )

else:

    st.info("No prediction history available yet.")

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "MNIST Digit Recognition | CNN | TensorFlow | Streamlit"
)
