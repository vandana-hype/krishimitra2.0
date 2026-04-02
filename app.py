from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import json, os

app = Flask(__name__)

disease_model = tf.keras.models.load_model(r'C:\krishimitra\model.h5')

with open(r'C:\krishimitra\class_indices.json', encoding='utf-8') as f:
    idx_to_class = {v:k for k,v in json.load(f).items()}

REMEDIES = {
    'Apple___Apple_scab': {
        'remedy': 'Apply fungicide spray. Remove infected leaves. Avoid overhead watering.',
        'simple': 'Your apple tree has Apple Scab disease. This is a fungal disease that causes dark spots on leaves.',
        'steps': [
            'Step 1: Remove all dark spotted leaves from the tree immediately',
            'Step 2: Buy Mancozeb or Captan fungicide from your local agri shop',
            'Step 3: Mix 2 grams of fungicide in 1 litre of water',
            'Step 4: Spray on all leaves every 7-10 days',
            'Step 5: Water the plant at base level never from top',
            'Step 6: Clean fallen leaves from ground to stop spreading'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through water and wind'
    },
    'Apple___Black_rot': {
        'remedy': 'Prune infected branches. Apply copper based fungicide.',
        'simple': 'Your apple tree has Black Rot disease. This causes black spots and fruit rot.',
        'steps': [
            'Step 1: Cut all black infected branches with clean scissors',
            'Step 2: Burn or throw away cut branches far from farm',
            'Step 3: Buy Copper Oxychloride fungicide from agri shop',
            'Step 4: Mix 3 grams in 1 litre of water and spray',
            'Step 5: Repeat spraying every 10 days',
            'Step 6: Remove infected fruits from tree immediately'
        ],
        'severity': 'High',
        'spread': 'Spreads through infected fruit and branches'
    },
    'Apple___Cedar_apple_rust': {
        'remedy': 'Apply myclobutanil fungicide. Remove nearby cedar trees.',
        'simple': 'Your apple tree has Cedar Apple Rust. Orange spots appear on leaves due to nearby cedar trees.',
        'steps': [
            'Step 1: Look for orange or yellow spots on leaves',
            'Step 2: Buy Myclobutanil fungicide from agri shop',
            'Step 3: Mix as per bottle instructions and spray',
            'Step 4: Spray before rainy season for best results',
            'Step 5: If cedar trees are nearby cut them or move away',
            'Step 6: Repeat spray every 7 days during wet weather'
        ],
        'severity': 'Medium',
        'spread': 'Spreads from cedar trees through wind'
    },
    'Apple___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your apple plant is completely healthy. No disease found.',
        'steps': [
            'Step 1: Continue watering regularly at base of plant',
            'Step 2: Apply fertilizer once a month',
            'Step 3: Check leaves weekly for any new spots',
            'Step 4: Remove dry or dead leaves regularly',
            'Step 5: Spray neem oil once a month as prevention'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    },
    'Tomato___Early_blight': {
        'remedy': 'Apply copper fungicide. Remove lower infected leaves.',
        'simple': 'Your tomato plant has Early Blight disease. Brown spots with yellow rings appear on lower leaves first.',
        'steps': [
            'Step 1: Remove all brown spotted leaves from bottom of plant',
            'Step 2: Do not let leaves touch the soil',
            'Step 3: Buy Copper Oxychloride or Mancozeb from agri shop',
            'Step 4: Mix 2-3 grams in 1 litre water and spray on all leaves',
            'Step 5: Spray every 7 days especially after rain',
            'Step 6: Water only at base level never from top'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through water splash and wind'
    },
    'Tomato___Late_blight': {
        'remedy': 'Apply Mancozeb fungicide immediately. Destroy infected plants.',
        'simple': 'URGENT! Your tomato plant has Late Blight. This is very dangerous and spreads very fast. Act immediately.',
        'steps': [
            'Step 1: URGENT - Act within 24 hours or entire crop may be lost',
            'Step 2: Remove and burn all heavily infected plants immediately',
            'Step 3: Buy Mancozeb or Metalaxyl from agri shop urgently',
            'Step 4: Mix 3 grams in 1 litre water and spray all plants',
            'Step 5: Spray every 5-7 days',
            'Step 6: Avoid field work when plants are wet',
            'Step 7: Tell neighboring farmers to check their crops too'
        ],
        'severity': 'Very High',
        'spread': 'Spreads very fast through wind and rain'
    },
    'Tomato___Septoria_leaf_spot': {
        'remedy': 'Apply fungicide. Avoid wetting leaves while watering.',
        'simple': 'Your tomato plant has Septoria Leaf Spot. Small circular spots with dark borders appear on leaves.',
        'steps': [
            'Step 1: Remove all spotted leaves immediately',
            'Step 2: Buy Chlorothalonil or Mancozeb from agri shop',
            'Step 3: Mix 2 grams in 1 litre water and spray',
            'Step 4: Spray every 7-10 days',
            'Step 5: Water only at base of plant',
            'Step 6: Keep good space between plants for air flow'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through water and infected tools'
    },
    'Tomato___Spider_mites Two-spotted_spider_mite': {
        'remedy': 'Apply miticide spray. Keep plants well watered.',
        'simple': 'Your tomato plant has Spider Mites. Tiny insects are eating your plant leaves causing yellow spots.',
        'steps': [
            'Step 1: Check under leaves for tiny moving dots',
            'Step 2: Spray strong water jet under leaves to remove mites',
            'Step 3: Buy Abamectin or neem oil from agri shop',
            'Step 4: Mix and spray under all leaves',
            'Step 5: Repeat every 5-7 days',
            'Step 6: Keep plants well watered as dry conditions help mites'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through wind and contact'
    },
    'Tomato___Target_Spot': {
        'remedy': 'Apply copper based fungicide. Improve air circulation.',
        'simple': 'Your tomato plant has Target Spot disease. Circular spots with rings like a target appear on leaves.',
        'steps': [
            'Step 1: Remove heavily infected leaves',
            'Step 2: Buy Copper Oxychloride from agri shop',
            'Step 3: Mix 3 grams in 1 litre water and spray',
            'Step 4: Spray every 7 days',
            'Step 5: Prune lower leaves for better air flow',
            'Step 6: Avoid watering from top'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through wind and rain'
    },
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
        'remedy': 'Remove infected plants. Control whitefly with insecticide.',
        'simple': 'Your tomato plant has Yellow Leaf Curl Virus. Leaves curl up and turn yellow due to whitefly insects.',
        'steps': [
            'Step 1: Remove and destroy all infected plants immediately',
            'Step 2: Buy Imidacloprid insecticide from agri shop',
            'Step 3: Mix and spray to kill whitefly insects',
            'Step 4: Use yellow sticky traps to catch whiteflies',
            'Step 5: Spray every 7 days',
            'Step 6: Plant resistant tomato varieties next season'
        ],
        'severity': 'High',
        'spread': 'Spreads through whitefly insects'
    },
    'Tomato___Tomato_mosaic_virus': {
        'remedy': 'Remove infected plants. Wash hands after handling plants.',
        'simple': 'Your tomato plant has Mosaic Virus. Leaves show mixed green yellow pattern like a mosaic.',
        'steps': [
            'Step 1: Remove and destroy infected plants completely',
            'Step 2: Wash hands thoroughly after touching infected plants',
            'Step 3: Clean all farming tools with soap water',
            'Step 4: Do not smoke near tomato plants',
            'Step 5: Control aphid insects that spread this virus',
            'Step 6: Use virus free seeds next season'
        ],
        'severity': 'High',
        'spread': 'Spreads through touch and insects'
    },
    'Tomato___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your tomato plant is completely healthy. No disease found.',
        'steps': [
            'Step 1: Water regularly at base of plant',
            'Step 2: Support the plant with a stick as it grows',
            'Step 3: Apply fertilizer every 2 weeks',
            'Step 4: Check leaves weekly for any spots',
            'Step 5: Spray neem oil once every 2 weeks as prevention'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    },
    'Potato___Early_blight': {
        'remedy': 'Apply chlorothalonil fungicide. Remove infected leaves.',
        'simple': 'Your potato plant has Early Blight. Brown spots appear on older leaves first.',
        'steps': [
            'Step 1: Remove all brown spotted leaves immediately',
            'Step 2: Buy Chlorothalonil or Mancozeb from agri shop',
            'Step 3: Mix 2 grams in 1 litre water and spray',
            'Step 4: Spray every 7-10 days',
            'Step 5: Avoid watering from top',
            'Step 6: Keep field clean of dead leaves'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through wind and water'
    },
    'Potato___Late_blight': {
        'remedy': 'Apply Metalaxyl fungicide immediately. Avoid overhead irrigation.',
        'simple': 'URGENT! Your potato plant has Late Blight. Very dangerous disease. Act immediately.',
        'steps': [
            'Step 1: URGENT - This disease can destroy entire crop in days',
            'Step 2: Stop overhead irrigation immediately',
            'Step 3: Buy Metalaxyl or Cymoxanil from agri shop urgently',
            'Step 4: Mix as per bottle instructions and spray',
            'Step 5: Spray every 5 days',
            'Step 6: Remove and burn heavily infected plants',
            'Step 7: Contact local agriculture officer for help'
        ],
        'severity': 'Very High',
        'spread': 'Spreads extremely fast in cool wet weather'
    },
    'Potato___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your potato plant is completely healthy.',
        'steps': [
            'Step 1: Continue regular watering',
            'Step 2: Apply fertilizer as per schedule',
            'Step 3: Check leaves weekly',
            'Step 4: Keep field weed free',
            'Step 5: Spray preventive fungicide once a month'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    },
    'Corn_(maize)___Common_rust_': {
        'remedy': 'Apply fungicide at early stage. Use resistant varieties.',
        'simple': 'Your corn plant has Common Rust. Small orange brown pustules appear on leaves.',
        'steps': [
            'Step 1: Check if orange brown bumps are on leaves',
            'Step 2: Buy Propiconazole fungicide from agri shop',
            'Step 3: Mix as per instructions and spray on leaves',
            'Step 4: Spray early morning for best results',
            'Step 5: Repeat every 10 days',
            'Step 6: Next season use rust resistant corn varieties'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through wind'
    },
    'Corn_(maize)___Northern_Leaf_Blight': {
        'remedy': 'Apply foliar fungicide. Use resistant corn varieties.',
        'simple': 'Your corn plant has Northern Leaf Blight. Long gray green spots appear on leaves.',
        'steps': [
            'Step 1: Look for long cigar shaped gray spots on leaves',
            'Step 2: Buy Mancozeb or Tebuconazole from agri shop',
            'Step 3: Mix 2-3 grams in 1 litre water and spray',
            'Step 4: Spray every 7-10 days',
            'Step 5: Remove severely infected leaves',
            'Step 6: Use resistant varieties next season'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through wind and rain'
    },
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': {
        'remedy': 'Apply strobilurin fungicide. Rotate crops next season.',
        'simple': 'Your corn plant has Gray Leaf Spot. Rectangular gray spots appear on leaves.',
        'steps': [
            'Step 1: Look for rectangular gray spots on leaves',
            'Step 2: Buy Azoxystrobin fungicide from agri shop',
            'Step 3: Mix and spray as per instructions',
            'Step 4: Spray every 10 days',
            'Step 5: Rotate crops next season',
            'Step 6: Till infected crop residue after harvest'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through wind and infected crop debris'
    },
    'Corn_(maize)___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your corn plant is completely healthy.',
        'steps': [
            'Step 1: Continue regular watering and fertilizing',
            'Step 2: Check leaves every week',
            'Step 3: Keep field weed free',
            'Step 4: Apply preventive spray once a month'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    },
    'Grape___Black_rot': {
        'remedy': 'Apply mancozeb fungicide. Remove infected berries and leaves.',
        'simple': 'Your grape plant has Black Rot disease. Grapes shrivel and turn black.',
        'steps': [
            'Step 1: Remove all black shriveled grapes immediately',
            'Step 2: Remove infected leaves from vine',
            'Step 3: Buy Mancozeb from agri shop',
            'Step 4: Mix 2 grams in 1 litre water and spray',
            'Step 5: Spray every 7 days especially before rain',
            'Step 6: Improve air circulation around vines'
        ],
        'severity': 'High',
        'spread': 'Spreads through rain and infected fruit'
    },
    'Grape___Esca_(Black_Measles)': {
        'remedy': 'Prune infected wood. Apply fungicide to pruning wounds.',
        'simple': 'Your grape plant has Esca disease. Dark streaks appear inside wood and leaves show tiger stripe pattern.',
        'steps': [
            'Step 1: Cut infected wood branches completely',
            'Step 2: Apply wound paste or copper fungicide on cut areas',
            'Step 3: Burn all cut infected wood',
            'Step 4: Keep vines well watered and fertilized',
            'Step 5: Avoid pruning in wet weather',
            'Step 6: Consult agriculture officer for severe cases'
        ],
        'severity': 'High',
        'spread': 'Spreads through pruning wounds'
    },
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
        'remedy': 'Apply copper fungicide. Ensure good air circulation.',
        'simple': 'Your grape plant has Leaf Blight. Dark brown spots with yellow edges appear on leaves.',
        'steps': [
            'Step 1: Remove all spotted leaves',
            'Step 2: Buy Copper Oxychloride from agri shop',
            'Step 3: Mix 3 grams in 1 litre water and spray',
            'Step 4: Spray every 7 days',
            'Step 5: Prune vines for better air flow',
            'Step 6: Avoid overhead irrigation'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through wind and rain'
    },
    'Grape___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your grape plant is completely healthy.',
        'steps': [
            'Step 1: Continue regular watering',
            'Step 2: Prune vines regularly for air circulation',
            'Step 3: Apply fertilizer as per schedule',
            'Step 4: Check for any new spots weekly'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    },
    'Pepper,_bell___Bacterial_spot': {
        'remedy': 'Apply copper bactericide. Avoid overhead watering.',
        'simple': 'Your pepper plant has Bacterial Spot. Small dark water soaked spots appear on leaves and fruits.',
        'steps': [
            'Step 1: Remove all heavily infected leaves and fruits',
            'Step 2: Buy Copper Hydroxide bactericide from agri shop',
            'Step 3: Mix 3 grams in 1 litre water and spray',
            'Step 4: Spray every 7 days',
            'Step 5: Water only at base level',
            'Step 6: Avoid working in field when plants are wet'
        ],
        'severity': 'High',
        'spread': 'Spreads through water and infected seeds'
    },
    'Pepper,_bell___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your pepper plant is completely healthy.',
        'steps': [
            'Step 1: Continue regular watering at base',
            'Step 2: Apply fertilizer every 2 weeks',
            'Step 3: Check leaves weekly',
            'Step 4: Spray neem oil as prevention monthly'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    },
    'Strawberry___Leaf_scorch': {
        'remedy': 'Apply fungicide. Remove infected leaves. Avoid overhead watering.',
        'simple': 'Your strawberry plant has Leaf Scorch. Small purple spots appear on leaves that later turn brown.',
        'steps': [
            'Step 1: Remove all purple or brown spotted leaves',
            'Step 2: Buy Myclobutanil or Captan from agri shop',
            'Step 3: Mix and spray as per instructions',
            'Step 4: Spray every 7-10 days',
            'Step 5: Water only at base of plant',
            'Step 6: Remove old plant debris from field'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through wind and rain'
    },
    'Strawberry___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your strawberry plant is completely healthy.',
        'steps': [
            'Step 1: Water regularly but avoid waterlogging',
            'Step 2: Apply fertilizer as per schedule',
            'Step 3: Remove old leaves regularly',
            'Step 4: Check for insects weekly'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    },
    'Peach___Bacterial_spot': {
        'remedy': 'Apply copper fungicide. Prune infected branches.',
        'simple': 'Your peach tree has Bacterial Spot. Water soaked spots appear on leaves and fruits.',
        'steps': [
            'Step 1: Prune all infected branches',
            'Step 2: Buy Copper Hydroxide from agri shop',
            'Step 3: Mix 3 grams in 1 litre water and spray',
            'Step 4: Spray every 7 days',
            'Step 5: Avoid overhead irrigation',
            'Step 6: Apply dormant copper spray in winter'
        ],
        'severity': 'High',
        'spread': 'Spreads through rain and wind'
    },
    'Peach___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your peach tree is completely healthy.',
        'steps': [
            'Step 1: Continue regular watering',
            'Step 2: Apply fertilizer seasonally',
            'Step 3: Prune tree annually',
            'Step 4: Check for spots weekly'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    },
    'Cherry_(including_sour)___Powdery_mildew': {
        'remedy': 'Apply sulfur fungicide. Ensure good air circulation.',
        'simple': 'Your cherry tree has Powdery Mildew. White powdery coating appears on leaves.',
        'steps': [
            'Step 1: Look for white powder coating on leaves',
            'Step 2: Buy Sulfur fungicide or Potassium bicarbonate',
            'Step 3: Mix and spray on all affected leaves',
            'Step 4: Spray every 7 days',
            'Step 5: Prune tree for better air circulation',
            'Step 6: Avoid overhead watering'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through wind'
    },
    'Cherry_(including_sour)___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your cherry tree is completely healthy.',
        'steps': [
            'Step 1: Continue regular watering',
            'Step 2: Prune annually for good shape',
            'Step 3: Apply fertilizer seasonally',
            'Step 4: Check leaves weekly'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    },
    'Squash___Powdery_mildew': {
        'remedy': 'Apply potassium bicarbonate spray. Remove infected leaves.',
        'simple': 'Your squash plant has Powdery Mildew. White powdery spots appear on leaves.',
        'steps': [
            'Step 1: Remove heavily infected leaves',
            'Step 2: Buy Potassium Bicarbonate or Sulfur fungicide',
            'Step 3: Mix and spray on all leaves',
            'Step 4: Spray every 7 days',
            'Step 5: Water at base only',
            'Step 6: Ensure good spacing between plants'
        ],
        'severity': 'Medium',
        'spread': 'Spreads through wind'
    },
    'Soybean___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your soybean plant is completely healthy.',
        'steps': [
            'Step 1: Continue regular watering',
            'Step 2: Apply fertilizer as scheduled',
            'Step 3: Check for insects weekly',
            'Step 4: Keep field weed free'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    },
    'Raspberry___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your raspberry plant is completely healthy.',
        'steps': [
            'Step 1: Continue regular watering',
            'Step 2: Prune canes after harvest',
            'Step 3: Apply fertilizer seasonally',
            'Step 4: Check for disease weekly'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    },
    'Orange___Haunglongbing_(Citrus_greening)': {
        'remedy': 'Remove infected trees. Control psyllid insects with insecticide.',
        'simple': 'URGENT! Your orange tree has Citrus Greening disease. This is very serious and has no cure.',
        'steps': [
            'Step 1: URGENT - This disease has no cure',
            'Step 2: Remove and destroy infected trees immediately',
            'Step 3: Buy Imidacloprid insecticide to kill psyllid insects',
            'Step 4: Spray all remaining trees every 2 weeks',
            'Step 5: Report to local agriculture department immediately',
            'Step 6: Do not move infected plant material to other areas',
            'Step 7: Plant new disease free certified trees'
        ],
        'severity': 'Very High',
        'spread': 'Spreads through psyllid insects and infected grafts'
    },
    'Blueberry___healthy': {
        'remedy': 'Plant is healthy! Continue regular care.',
        'simple': 'Great news! Your blueberry plant is completely healthy.',
        'steps': [
            'Step 1: Continue regular watering',
            'Step 2: Maintain soil acidity',
            'Step 3: Apply fertilizer seasonally',
            'Step 4: Prune annually for good growth'
        ],
        'severity': 'None',
        'spread': 'No disease detected'
    }
}

def is_leaf_image(path):
    img = Image.open(path).convert('RGB')
    img_array = np.array(img)

    red_avg = float(img_array[:,:,0].mean())
    green_avg = float(img_array[:,:,1].mean())
    blue_avg = float(img_array[:,:,2].mean())

    # Check 1 — Fresh green leaf
    is_green_leaf = (green_avg > red_avg and
                     green_avg > blue_avg and
                     green_avg > 60)

    # Check 2 — Dry brown or yellow leaf
    is_dry_leaf = (red_avg > 80 and
                   green_avg > 60 and
                   blue_avg < 120 and
                   abs(red_avg - green_avg) < 80)

    # Check 3 — Diseased leaf with mixed colors
    is_diseased_leaf = (green_avg > 40 and
                        red_avg < 200 and
                        blue_avg < 180)

    # Reject only clearly non-leaf images
    # Non-leaf images tend to have very high blue
    # or very uniform colors like skin or sky
    is_sky_or_skin = (blue_avg > red_avg + 40 and
                      blue_avg > green_avg + 40)

    is_very_dark = (red_avg < 30 and
                    green_avg < 30 and
                    blue_avg < 30)

    is_pure_white = (red_avg > 220 and
                     green_avg > 220 and
                     blue_avg > 220)

    if is_sky_or_skin or is_very_dark or is_pure_white:
        return False

    return is_green_leaf or is_dry_leaf or is_diseased_leaf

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

    if not is_leaf_image(path):
        return render_template('result.html',
            error=True,
            error_msg='This does not look like a plant leaf image. Please upload a clear green leaf photo.',
            image_path=path,
            result=False)

    img = Image.open(path).resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    preds = disease_model.predict(img)[0]
    idx = np.argmax(preds)
    confidence_val = float(preds[idx] * 100)
    confidence = f'{confidence_val:.1f}'

    if confidence_val < 60:
        return render_template('result.html',
            error=True,
            error_msg='Could not detect disease clearly. Please upload a clearer leaf photo.',
            image_path=path,
            result=False)

    disease = idx_to_class[idx]
    info = REMEDIES.get(disease, {
        'remedy': 'Consult your local agricultural officer.',
        'simple': 'Disease information not available.',
        'steps': ['Please contact your local agriculture department.'],
        'severity': 'Unknown',
        'spread': 'Unknown'
    })

    disease_name = disease.replace('___', ' - ').replace('_', ' ')

    return render_template('result.html',
        disease=disease_name,
        confidence=confidence,
        remedy=info['remedy'],
        simple=info['simple'],
        steps=info['steps'],
        severity=info['severity'],
        spread=info['spread'],
        image_path=path,
        result=True,
        error=False)

if __name__ == '__main__':
    app.run(debug=True)