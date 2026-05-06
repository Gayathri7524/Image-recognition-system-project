import os
import cv2
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load MobileNetV2 pretrained on ImageNet
model = MobileNetV2(weights="imagenet")

IMG_SIZE = 224

# 🔍 Blur Detection
def detect_blur(image_path, threshold=100):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    status = "Blurred" if variance < threshold else "Clear"
    return status, variance

# 🤖 Image Prediction using ImageNet
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array)
    decoded = decode_predictions(preds, top=3)[0]

    results = []
    for item in decoded:
        label = item[1]
        confidence = round(item[2] * 100, 2)
        results.append((label, confidence))

    return results

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        blur_status, blur_value = detect_blur(filepath)
        
       
        results = predict_image(filepath)

        return render_template("index.html",
    image_path=filepath,
    blur_status=blur_status,
    blur_value=round(blur_value, 2),
    results=results
)
    

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
    