from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import json, os

app = Flask(__name__)

model = tf.keras.models.load_model(r'C:\krishimitra\model.h5')

with open(r'C:\krishimitra\class_indices.json', encoding='utf-8') as f:
    idx_to_class = {v:k for k,v in json.load(f).items()}

REMEDIES = {
    'Apple___Apple_scab': 'Apply fungicide spray. Remove infected leaves. Avoid overhead watering.',
    'Apple___Black_rot': 'Prune infected branches. Apply copper based fungicide.',
    'Apple___Cedar_apple_rust': 'Apply myclobutanil fungicide. Remove nearby cedar trees.',
    'Apple___healthy': 'Plant is healthy! Continue regular care and monitoring.'
}

def preprocess(path):
    img = Image.open(path).resize((224, 224))
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    f = request.files['file']
    path = f'static/uploads/{f.filename}'
    f.save(path)
    preds = model.predict(preprocess(path))[0]
    idx = np.argmax(preds)
    disease = idx_to_class[idx]
    confidence = f'{preds[idx]*100:.1f}'
    remedy = REMEDIES.get(disease, 'Consult agricultural officer.')
    disease_name = disease.replace('___', ' - ').replace('_', ' ')
    return render_template('result.html',
        disease=disease_name,
        confidence=confidence,
        remedy=remedy,
        image_path=path)
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import json, os

app = Flask(__name__)

model = tf.keras.models.load_model(r'C:\krishimitra\model.h5')

with open(r'C:\krishimitra\class_indices.json', encoding='utf-8') as f:
    idx_to_class = {v:k for k,v in json.load(f).items()}

REMEDIES = {
    'Apple___Apple_scab': {
        'en': 'Apply fungicide spray. Remove infected leaves. Avoid overhead watering.',
        'hi': 'फफूंदनाशक दवा का छिड़काव करें। संक्रमित पत्तियों को हटाएं।'
    },
    'Apple___Black_rot': {
        'en': 'Prune infected branches. Apply copper fungicide.',
        'hi': 'संक्रमित शाखाएं काटें। तांबे की दवा लगाएं।'
    },
    'Apple___Cedar_apple_rust': {
        'en': 'Apply myclobutanil fungicide. Remove nearby cedar trees.',
        'hi': 'माइक्लोबुटेनिल दवा का छिड़काव करें। पास के देवदार के पेड़ हटाएं।'
    },
    'Apple___healthy': {
        'en': 'Plant is healthy! Keep regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल करें।'
    },
    'Tomato___Early_blight': {
        'en': 'Apply copper fungicide. Remove lower infected leaves.',
        'hi': 'तांबे की दवा लगाएं। नीचे की संक्रमित पत्तियां हटाएं।'
    },
    'Tomato___Late_blight': {
        'en': 'Apply Mancozeb fungicide immediately. Destroy infected plants.',
        'hi': 'तुरंत मैन्कोजेब दवा लगाएं। संक्रमित पौधे नष्ट करें।'
    },
    'Tomato___Leaf_Miner': {
        'en': 'Use neem oil spray. Remove affected leaves.',
        'hi': 'नीम के तेल का छिड़काव करें। प्रभावित पत्तियां हटाएं।'
    },
    'Tomato___Septoria_leaf_spot': {
        'en': 'Apply fungicide. Avoid wetting leaves while watering.',
        'hi': 'फफूंदनाशक दवा लगाएं। सिंचाई करते समय पत्तियां न भिगोएं।'
    },
    'Tomato___Spider_mites Two-spotted_spider_mite': {
        'en': 'Apply miticide spray. Keep plants well watered.',
        'hi': 'माइटनाशक दवा का छिड़काव करें। पौधों को अच्छे से पानी दें।'
    },
    'Tomato___Target_Spot': {
        'en': 'Apply copper based fungicide. Improve air circulation.',
        'hi': 'तांबे की दवा लगाएं। हवा के प्रवाह को बेहतर करें।'
    },
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
        'en': 'Remove infected plants. Control whitefly with insecticide.',
        'hi': 'संक्रमित पौधे हटाएं। कीटनाशक से सफेद मक्खी नियंत्रित करें।'
    },
    'Tomato___Tomato_mosaic_virus': {
        'en': 'Remove infected plants. Wash hands after handling plants.',
        'hi': 'संक्रमित पौधे हटाएं। पौधों को छूने के बाद हाथ धोएं।'
    },
    'Tomato___healthy': {
        'en': 'Plant is healthy! Continue regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल जारी रखें।'
    },
    'Potato___Early_blight': {
        'en': 'Apply chlorothalonil fungicide. Remove infected leaves.',
        'hi': 'क्लोरोथालोनिल दवा लगाएं। संक्रमित पत्तियां हटाएं।'
    },
    'Potato___Late_blight': {
        'en': 'Apply Metalaxyl fungicide immediately. Avoid overhead irrigation.',
        'hi': 'तुरंत मेटलएक्सिल दवा लगाएं। ऊपर से सिंचाई न करें।'
    },
    'Potato___healthy': {
        'en': 'Plant is healthy! Continue regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल जारी रखें।'
    },
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': {
        'en': 'Apply strobilurin fungicide. Rotate crops next season.',
        'hi': 'स्ट्रोबिलुरिन दवा लगाएं। अगले मौसम में फसल बदलें।'
    },
    'Corn_(maize)___Common_rust_': {
        'en': 'Apply fungicide at early stage. Use resistant varieties.',
        'hi': 'शुरुआती चरण में फफूंदनाशक लगाएं। प्रतिरोधी किस्में उपयोग करें।'
    },
    'Corn_(maize)___Northern_Leaf_Blight': {
        'en': 'Apply foliar fungicide. Use resistant corn varieties.',
        'hi': 'पत्ती पर फफूंदनाशक दवा लगाएं। प्रतिरोधी मक्का किस्में उपयोग करें।'
    },
    'Corn_(maize)___healthy': {
        'en': 'Plant is healthy! Continue regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल जारी रखें।'
    },
    'Grape___Black_rot': {
        'en': 'Apply mancozeb fungicide. Remove infected berries and leaves.',
        'hi': 'मैन्कोजेब दवा लगाएं। संक्रमित जामुन और पत्तियां हटाएं।'
    },
    'Grape___Esca_(Black_Measles)': {
        'en': 'Prune infected wood. Apply fungicide to pruning wounds.',
        'hi': 'संक्रमित लकड़ी काटें। छंटाई के घावों पर दवा लगाएं।'
    },
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
        'en': 'Apply copper fungicide. Ensure good air circulation.',
        'hi': 'तांबे की दवा लगाएं। अच्छे वायु प्रवाह की सुनिश्चित करें।'
    },
    'Grape___healthy': {
        'en': 'Plant is healthy! Continue regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल जारी रखें।'
    },
    'Pepper,_bell___Bacterial_spot': {
        'en': 'Apply copper bactericide. Avoid overhead watering.',
        'hi': 'तांबे की जीवाणुनाशक दवा लगाएं। ऊपर से पानी देने से बचें।'
    },
    'Pepper,_bell___healthy': {
        'en': 'Plant is healthy! Continue regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल जारी रखें।'
    },
    'Strawberry___Leaf_scorch': {
        'en': 'Apply fungicide. Remove infected leaves. Avoid overhead watering.',
        'hi': 'फफूंदनाशक लगाएं। संक्रमित पत्तियां हटाएं। ऊपर से पानी न दें।'
    },
    'Strawberry___healthy': {
        'en': 'Plant is healthy! Continue regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल जारी रखें।'
    },
    'Peach___Bacterial_spot': {
        'en': 'Apply copper fungicide. Prune infected branches.',
        'hi': 'तांबे की दवा लगाएं। संक्रमित शाखाएं काटें।'
    },
    'Peach___healthy': {
        'en': 'Plant is healthy! Continue regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल जारी रखें।'
    },
    'Cherry_(including_sour)___Powdery_mildew': {
        'en': 'Apply sulfur fungicide. Ensure good air circulation.',
        'hi': 'सल्फर दवा लगाएं। अच्छे वायु प्रवाह की सुनिश्चित करें।'
    },
    'Cherry_(including_sour)___healthy': {
        'en': 'Plant is healthy! Continue regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल जारी रखें।'
    },
    'Squash___Powdery_mildew': {
        'en': 'Apply potassium bicarbonate spray. Remove infected leaves.',
        'hi': 'पोटेशियम बाइकार्बोनेट स्प्रे करें। संक्रमित पत्तियां हटाएं।'
    },
    'Soybean___healthy': {
        'en': 'Plant is healthy! Continue regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल जारी रखें।'
    },
    'Raspberry___healthy': {
        'en': 'Plant is healthy! Continue regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल जारी रखें।'
    },
    'Orange___Haunglongbing_(Citrus_greening)': {
        'en': 'Remove infected trees. Control psyllid insects with insecticide.',
        'hi': 'संक्रमित पेड़ हटाएं। कीटनाशक से साइलिड कीड़े नियंत्रित करें।'
    },
    'Blueberry___healthy': {
        'en': 'Plant is healthy! Continue regular care.',
        'hi': 'पौधा स्वस्थ है! नियमित देखभाल जारी रखें।'
    }
}

def preprocess(path):
    img = Image.open(path).resize((224, 224))
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    f = request.files['file']
    path = f'static/uploads/{f.filename}'
    f.save(path)
    preds = model.predict(preprocess(path))[0]
    idx = np.argmax(preds)
    disease = idx_to_class[idx]
    confidence = f'{preds[idx]*100:.1f}'
    remedy = REMEDIES.get(disease, {
        'en': 'Consult your local agricultural officer.',
        'hi': 'अपने स्थानीय कृषि अधिकारी से संपर्क करें।'
    })
    disease_name = disease.replace('___', ' - ').replace('_', ' ')
    return render_template('result.html',
        disease=disease_name,
        confidence=confidence,
        remedy_en=remedy['en'],
        remedy_hi=remedy['hi'],
        image_path=path)
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import json, os

app = Flask(__name__)

model = tf.keras.models.load_model(r'C:\krishimitra\model.h5')

with open(r'C:\krishimitra\class_indices.json', encoding='utf-8') as f:
    idx_to_class = {v:k for k,v in json.load(f).items()}

REMEDIES = {
    'Apple___Apple_scab': 'Apply fungicide spray. Remove infected leaves. Avoid overhead watering.',
    'Apple___Black_rot': 'Prune infected branches. Apply copper based fungicide.',
    'Apple___Cedar_apple_rust': 'Apply myclobutanil fungicide. Remove nearby cedar trees.',
    'Apple___healthy': 'Plant is healthy! Continue regular care and monitoring.',
    'Tomato___Early_blight': 'Apply copper fungicide. Remove lower infected leaves.',
    'Tomato___Late_blight': 'Apply Mancozeb fungicide immediately. Destroy infected plants.',
    'Tomato___Leaf_Miner': 'Use neem oil spray. Remove affected leaves.',
    'Tomato___Septoria_leaf_spot': 'Apply fungicide. Avoid wetting leaves while watering.',
    'Tomato___Spider_mites Two-spotted_spider_mite': 'Apply miticide spray. Keep plants well watered.',
    'Tomato___Target_Spot': 'Apply copper based fungicide. Improve air circulation.',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Remove infected plants. Control whitefly with insecticide.',
    'Tomato___Tomato_mosaic_virus': 'Remove infected plants. Wash hands after handling plants.',
    'Tomato___healthy': 'Plant is healthy! Continue regular care.',
    'Potato___Early_blight': 'Apply chlorothalonil fungicide. Remove infected leaves.',
    'Potato___Late_blight': 'Apply Metalaxyl fungicide immediately. Avoid overhead irrigation.',
    'Potato___healthy': 'Plant is healthy! Continue regular care.',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': 'Apply strobilurin fungicide. Rotate crops next season.',
    'Corn_(maize)___Common_rust_': 'Apply fungicide at early stage. Use resistant varieties.',
    'Corn_(maize)___Northern_Leaf_Blight': 'Apply foliar fungicide. Use resistant corn varieties.',
    'Corn_(maize)___healthy': 'Plant is healthy! Continue regular care.',
    'Grape___Black_rot': 'Apply mancozeb fungicide. Remove infected berries and leaves.',
    'Grape___Esca_(Black_Measles)': 'Prune infected wood. Apply fungicide to pruning wounds.',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': 'Apply copper fungicide. Ensure good air circulation.',
    'Grape___healthy': 'Plant is healthy! Continue regular care.',
    'Pepper,_bell___Bacterial_spot': 'Apply copper bactericide. Avoid overhead watering.',
    'Pepper,_bell___healthy': 'Plant is healthy! Continue regular care.',
    'Strawberry___Leaf_scorch': 'Apply fungicide. Remove infected leaves. Avoid overhead watering.',
    'Strawberry___healthy': 'Plant is healthy! Continue regular care.',
    'Peach___Bacterial_spot': 'Apply copper fungicide. Prune infected branches.',
    'Peach___healthy': 'Plant is healthy! Continue regular care.',
    'Cherry_(including_sour)___Powdery_mildew': 'Apply sulfur fungicide. Ensure good air circulation.',
    'Cherry_(including_sour)___healthy': 'Plant is healthy! Continue regular care.',
    'Squash___Powdery_mildew': 'Apply potassium bicarbonate spray. Remove infected leaves.',
    'Soybean___healthy': 'Plant is healthy! Continue regular care.',
    'Raspberry___healthy': 'Plant is healthy! Continue regular care.',
    'Orange___Haunglongbing_(Citrus_greening)': 'Remove infected trees. Control psyllid insects with insecticide.',
    'Blueberry___healthy': 'Plant is healthy! Continue regular care.'
}

def preprocess(path):
    img = Image.open(path).resize((224, 224))
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    f = request.files['file']
    path = f'static/uploads/{f.filename}'
    f.save(path)
    preds = model.predict(preprocess(path))[0]
    idx = np.argmax(preds)
    disease = idx_to_class[idx]
    confidence = f'{preds[idx]*100:.1f}'
    remedy_en = REMEDIES.get(disease, 'Consult your local agricultural officer.')
    disease_name = disease.replace('___', ' - ').replace('_', ' ')
    return render_template('result.html',
        disease=disease_name,
        confidence=confidence,
        remedy_en=remedy_en,
        image_path=path)

if __name__ == '__main__':
    app.run(debug=True)
if __name__ == '__main__':
    app.run(debug=True)
if __name__ == '__main__':
    app.run(debug=True)