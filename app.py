from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
from PIL import Image

# ---- OLD MODEL IMPORTS ----
from implementation import randorm_forest_test, random_forest_train, random_forest_predict

app = Flask(__name__)

# ---- LOAD MODELS ----
clf = random_forest_train()   # old model
cnn_model = tf.keras.models.load_model("model.h5")  # image model

# ---- IMAGE PREPROCESS ----
def preprocess_image(image):
    image = image.resize((128, 128))
    image = np.array(image) / 255.0
    image = np.reshape(image, (1, 128, 128, 3))
    return image

# ---- HOME ----
@app.route('/')
def home():
    return render_template('home.html')   # OLD form page

# ---- NUMERIC PREDICTION (OLD) ----
@app.route('/predict', methods=['POST'])
def predict_numeric():

    data = []
    for i in range(1, 31):
        data.append(float(request.form['value' + str(i)]))

    data_np = np.asarray(data).reshape(1, -1)

    out, acc, t = random_forest_predict(clf, data_np)

    if out == 1:
        result = "Malignant"
    else:
        result = "Benign"

    return render_template('result.html', result=result)

# ---- IMAGE PAGE ----
@app.route('/image')
def image_page():
    return render_template('upload.html')

# ---- IMAGE PREDICTION ----
@app.route('/predict_image', methods=['POST'])
def predict_image():
    file = request.files['file']

    if file == '':
        return "No file uploaded"

    image = Image.open(file).convert('RGB')
    img = preprocess_image(image)

    pred = cnn_model.predict(img)

    if pred[0][0] > 0.5:
        result = "Malignant (Cancer)"
    else:
        result = "Benign (No Cancer)"

    return render_template('result.html', result=result)

# ---- RUN ----
if __name__ == '__main__':
    app.run(debug=True)