
# ==========================================
# ENVIRONMENT SETTINGS
# ==========================================

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"


# ==========================================
# IMPORT LIBRARIES
# ==========================================

from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
from threading import Lock


# ==========================================
# FLASK APPLICATION
# ==========================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# ==========================================
# TENSORFLOW SETTINGS
# ==========================================

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# ==========================================
# MODEL SETTINGS
# ==========================================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "brain_tumor_model.keras"
)

class_names = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

# Model will load only when prediction is requested
model = None

model_lock = Lock()


# ==========================================
# LOAD MODEL
# ==========================================

def load_model():

    global model

    if model is None:

        with model_lock:

            if model is None:

                print("Loading Brain Tumor Model...")

                model = tf.keras.models.load_model(
                    MODEL_PATH,
                    compile=False
                )

                print("Model Loaded Successfully!")

    return model


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Check File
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

        # Read Image
        image = Image.open(file).convert("RGB")

        # Resize Image
        image = image.resize((224, 224))

        # Convert into Array
        image = np.asarray(
            image,
            dtype=np.float32
        )

        # Add Batch Dimension
        image = np.expand_dims(image, axis=0)

        # Convert to Tensor
        image = tf.convert_to_tensor(image)

        # Load Model
        loaded_model = load_model()

        # Prediction
        prediction = loaded_model(
            image,
            training=False
        )

        # Convert to NumPy
        prediction = prediction.numpy()[0]

        # Get Highest Prediction
        index = int(np.argmax(prediction))

        result = class_names[index]

        confidence = round(
            float(prediction[index]) * 100,
            2
        )

        print("Prediction:", result)
        print("Confidence:", confidence)

        return render_template(
            "index.html",
            prediction=result,
            confidence=confidence
        )

    except Exception as e:

        print("Prediction Error:", str(e))

        return render_template(
            "index.html",
            error="Prediction failed. Please try another image."
        )


# ==========================================
# FILE SIZE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        error="Image size must be below 10 MB."
    ), 413


# ==========================================
# APPLICATION ERROR
# ==========================================

@app.errorhandler(500)
def internal_error(error):

    return render_template(
        "index.html",
        error="Something went wrong. Please try again."
    ), 500


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )


