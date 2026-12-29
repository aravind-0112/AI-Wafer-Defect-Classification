
import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from skimage.transform import resize

# Page configuration
st.set_page_config(
    page_title="AI Wafer Defect Classification",
    page_icon="🔬",
    layout="wide"
)

# Load saved model and encoder
@st.cache_resource
def load_saved_model():
    model = load_model("models/wafer_cnn_model.keras")
    encoder = joblib.load("models/label_encoder.pkl")
    return model, encoder

model, label_encoder = load_saved_model()

# Application heading
st.title("🔬 AI-Based Wafer Defect Classification")
st.write(
    "Upload a wafer map to identify its defect category "
    "using a trained Convolutional Neural Network (CNN)."
)

st.divider()

# File upload
uploaded_file = st.file_uploader(
    "Upload a wafer map (.npy)",
    type=["npy"]
)

if uploaded_file is not None:

    try:
        wafer_map = np.load(uploaded_file, allow_pickle=False)

        if wafer_map.ndim != 2:
            st.error("Please upload a valid 2D wafer map.")
        elif wafer_map.size == 0 or not np.isfinite(wafer_map).all():
            st.error("The wafer map is empty or contains invalid values.")
        elif not np.isin(wafer_map, [0, 1, 2]).all():
            st.error("Wafer map must contain only 0, 1 and 2.")
        else:
            st.subheader("Original Wafer Map")

            col1, col2 = st.columns(2)

            with col1:
                fig, ax = plt.subplots()
                ax.imshow(wafer_map, cmap="viridis", vmin=0, vmax=2)
                ax.set_title("Original Wafer Map")
                ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)

            # Preprocessing
            resized_map = resize(
                wafer_map,
                (32, 32),
                order=0,
                preserve_range=True,
                anti_aliasing=False
            )

            image = resized_map.astype(np.float32) / 2.0
            image = image.reshape(1, 32, 32, 1)

            with col2:
                fig, ax = plt.subplots()
                ax.imshow(resized_map, cmap="viridis", vmin=0, vmax=2)
                ax.set_title("Resized 32 × 32 Map")
                ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)

            if st.button("Predict Wafer Defect", type="primary"):

                probabilities = model.predict(image, verbose=0)[0]

                predicted_index = int(np.argmax(probabilities))
                predicted_class = label_encoder.classes_[predicted_index]
                confidence = float(probabilities[predicted_index]) * 100

                st.divider()
                st.subheader("Prediction Results")

                st.success(f"Predicted Category: {predicted_class}")

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.caption(
                    "Confidence is the model's softmax score, "
                    "not a guarantee of prediction correctness."
                )

                st.subheader("Class-wise Prediction Scores")

                scores = {
                    label_encoder.classes_[i]: float(probabilities[i])
                    for i in range(len(probabilities))
                }

                st.bar_chart(scores)

    except Exception as error:
        st.error(f"Unable to process the uploaded file: {error}")

else:
    st.info("Upload a 2D wafer map in .npy format to begin.")
