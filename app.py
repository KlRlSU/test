from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# =========================
# LOAD MODEL
# =========================
model = load_model('model/tomato_leaf_disease_model.h5')

# =========================
# CLASS LABELS (MATCH COLAB ORDER)
# =========================
classes = [
    'Bacterial Spot',
    'Early Blight',
    'Late Blight',
    'Leaf Mold',
    'Septoria Leaf Spot',
    'Spider Mites',
    'Target Spot',
    'Yellow Leaf Curl Virus',
    'Mosaic Virus',
    'Healthy'
]

# =========================
# DISEASE INFO
# =========================
disease_info = {

    'Bacterial Spot': {
        'description': 'A bacterial disease causing dark water-soaked spots on leaves.',
        'treatment': 'Remove infected leaves and apply copper-based bactericides.'
    },

    'Early Blight': {
        'description': 'A fungal disease causing brown concentric spots on leaves.',
        'treatment': 'Apply fungicide and remove infected leaves.'
    },

    'Late Blight': {
        'description': 'A severe fungal disease causing dark lesions and rapid decay.',
        'treatment': 'Use copper fungicides and avoid excessive moisture.'
    },

    'Leaf Mold': {
        'description': 'A fungal disease producing yellow spots and mold growth.',
        'treatment': 'Improve ventilation and apply fungicide.'
    },

    'Septoria Leaf Spot': {
        'description': 'A fungal infection causing small circular spots on leaves.',
        'treatment': 'Remove infected leaves and avoid overhead watering.'
    },

    'Spider Mites': {
        'description': 'Tiny pests that damage leaves by sucking plant fluids.',
        'treatment': 'Apply insecticidal soap or miticides.'
    },

    'Target Spot': {
        'description': 'A fungal disease causing circular target-like spots.',
        'treatment': 'Use fungicides and maintain proper spacing.'
    },

    'Yellow Leaf Curl Virus': {
        'description': 'A viral disease causing yellowing and curling leaves.',
        'treatment': 'Control whiteflies and remove infected plants.'
    },

    'Mosaic Virus': {
        'description': 'A viral disease causing mottled leaf discoloration.',
        'treatment': 'Remove infected plants and sanitize tools.'
    },

    'Healthy': {
        'description': 'The tomato leaf appears healthy.',
        'treatment': 'No treatment needed.'
    }
}

# =========================
# HOME PAGE
# =========================
@app.route('/')
def home():
    return render_template('index.html')

# =========================
# PREDICTION
# =========================
@app.route('/predict', methods=['POST'])
def predict():

    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']

    if file.filename == '':
        return "No selected file"

    # SAVE IMAGE
    filepath = os.path.join('uploads', file.filename)
    file.save(filepath)

    # =========================
    # IMAGE PREPROCESSING
    # MUST MATCH TRAINING SIZE (128x128)
    # =========================
    img = image.load_img(filepath, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    # =========================
    # PREDICTION
    # =========================
    prediction = model.predict(img_array)

    confidence = round(np.max(prediction) * 100, 2)

    predicted_class = classes[np.argmax(prediction)]

    description = disease_info[predicted_class]['description']
    treatment = disease_info[predicted_class]['treatment']

    return render_template(
        'index.html',
        prediction=predicted_class,
        confidence=confidence,
        description=description,
        treatment=treatment
    )

# =========================
# RUN APP
# =========================
if __name__ == '__main__':
    app.run(debug=True)