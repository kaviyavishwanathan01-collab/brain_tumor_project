import os
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image

# ==========================================
# ENVIRONMENT OPTIMIZATION
# ==========================================

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"



# ==========================================
# FLASK APP
# ==========================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# ==========================================
# TENSORFLOW CPU OPTIMIZATION
# ==========================================

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

# ==========================================
# LOAD MODEL ONLY ONCE
# ==========================================

model = tf.keras.models.load_model(
    "brain_tumor_model.keras",
    compile=False
)

class_names = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

# ==========================================
# FAST INFERENCE FUNCTION
# ==========================================

@tf.function(reduce_retracing=True)
def fast_predict(image):
    return model(image, training=False)


# ==========================================
# MODEL WARM-UP
# ==========================================

dummy_image = tf.zeros((1, 224, 224, 3))

fast_predict(dummy_image)

print("Brain Tumor Model Loaded Successfully!")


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

        # Convert into NumPy Array
        image = np.asarray(image, dtype=np.float32)

        # Add Batch Dimension
        image = np.expand_dims(image, axis=0)

        # Convert to Tensor
        image = tf.convert_to_tensor(image)

        # Fast Prediction
        prediction = fast_predict(image)

        # Convert Prediction to NumPy
        prediction = prediction.numpy()[0]

        # Get Highest Probability
        index = np.argmax(prediction)

        result = class_names[index]

        confidence = round(
            float(prediction[index]) * 100, 2
        )

        return render_template(
            "index.html",
            prediction=result,
            confidence=confidence
        )

    except Exception as e:

        print("Prediction Error:", str(e))

        return render_template(
            "index.html",
            error="Unable to process this image. Please upload a valid image."
        )


# ==========================================
# ERROR HANDLING
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        error="Image size must be below 10 MB."
    ), 413


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )

