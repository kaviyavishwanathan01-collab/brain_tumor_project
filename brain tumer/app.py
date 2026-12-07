
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

# Maximum upload size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load Model
model = tf.keras.models.load_model("brain_tumor_model.keras")

# Tumor Classes
class_names = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


# Home Page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction
@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return render_template(
            "index.html",
            error="Please upload an image."
        )

    file = request.files["file"]

    if file.filename == "":
        return render_template(
            "index.html",
            error="No image selected."
        )

    try:
        # Read Image
        image = Image.open(file).convert("RGB")

        # Resize Image
        image = image.resize((224, 224))

        # Convert into Array
        image = np.array(image)

        # Add Batch Dimension
        image = np.expand_dims(image, axis=0)

        # Predict
        prediction = model.predict(image, verbose=0)

        # Get Result
        index = np.argmax(prediction[0])

        result = class_names[index]

        confidence = round(
            float(prediction[0][index]) * 100, 2
        )

        return render_template(
            "index.html",
            prediction=result,
            confidence=confidence
        )

    except Exception:
        return render_template(
            "index.html",
            error="Unable to process this image. Please upload a valid image."
        )


# Run Application
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
