
import numpy as np
import joblib

from tensorflow.keras.models import load_model
from skimage.transform import resize

# Load saved model
model = load_model("models/wafer_cnn_model.keras")

# Load class names
class_names = joblib.load("models/label_encoder.pkl").classes_

def predict_wafer(wafer_map):

    # Resize wafer map
    resized_map = resize(
        wafer_map,
        (32, 32),
        order=0,
        preserve_range=True,
        anti_aliasing=False
    )

    # Normalize
    image = resized_map.astype(np.float32) / 2.0

    # Reshape for CNN
    image = image.reshape(1, 32, 32, 1)

    # Prediction
    predictions = model.predict(image, verbose=0)

    predicted_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_index]
    confidence = predictions[0][predicted_index] * 100

    print("\n========== WAFER DEFECT PREDICTION ==========")
    print("Predicted Category:", predicted_class)
    print(f"Prediction Confidence: {confidence:.2f}%")

# Example wafer map
sample_wafer = np.array([
    [0, 0, 1, 1, 1, 0],
    [0, 1, 1, 2, 1, 0],
    [1, 1, 2, 2, 1, 1],
    [1, 1, 1, 2, 1, 1],
    [0, 1, 1, 1, 1, 0],
    [0, 0, 1, 1, 0, 0]
])

predict_wafer(sample_wafer)
