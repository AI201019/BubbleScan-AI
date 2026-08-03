from tensorflow import keras
import numpy as np

# Load the trained model once when the app starts
model = keras.models.load_model("model.keras")


def predict_image(image):
    """
    Predict whether an image is Sample or Control.

    Returns:
        prediction (str): "POSITIVE" or "NEGATIVE"
        confidence (float): confidence percentage
    """

    img = image.resize((224, 224))

    img = np.array(img, dtype=np.float32)

    # Convert grayscale to RGB
    if len(img.shape) == 2:
        img = np.stack([img] * 3, axis=-1)

    # Remove alpha channel if present
    if img.shape[2] == 4:
        img = img[:, :, :3]

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    probability = model.predict(img, verbose=0)[0][0]

    if probability >= 0.5:
        prediction = "POSITIVE"
        confidence = probability * 100
    else:
        prediction = "NEGATIVE"
        confidence = (1 - probability) * 100

    return prediction, confidence