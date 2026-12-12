import tensorflow as tf
import xgboost as xgb
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing import image
import os
import sys

MODELS_DIR = 'saved_models'
CNN_MODEL_PATH = os.path.join(MODELS_DIR, 'crack_detection_cnn.h5')
XGB_MODEL_PATH = os.path.join(MODELS_DIR, 'rockfall_xgboost_model.json')
IMAGE_SIZE = (227, 227)

print("Loading our trained AI models...")

try:
    cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH, compile=False)
    cnn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    print("✅ CNN model loaded and re-compiled successfully!")
except Exception as e:
    print(f"❌ Error loading CNN model: {e}")
    exit()

try:
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(XGB_MODEL_PATH)
    print("✅ XGBoost model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading XGBoost model: {e}")
    exit()

def predict_rockfall_risk(image_path, geospatial_data):
    try:
        img = image.load_img(image_path, target_size=IMAGE_SIZE)
        img_array = image.img_to_array(img)
        img_batch = np.expand_dims(img_array, axis=0)
    except Exception as e:
        print(f"   -> ❌ Could not process image. Error: {e}")
        print("!!! Returning from exception block with 3 values.")
        return 0.0, "Image Error", 0.0

    crack_score = cnn_model.predict(img_batch, verbose=0)[0][0]
    
    geospatial_data['CrackScore'] = crack_score
    feature_columns = [
        'SlopeAngle', 'Aspect', 'Curvature', 'Displacement', 'Strain',
        'Rainfall', 'Temperature', 'Vibrations', 'PorePressure', 'CrackScore'
    ]
    input_df = pd.DataFrame([geospatial_data], columns=feature_columns)
    
    final_prediction_proba = xgb_model.predict_proba(input_df)[0][1]
    final_prediction_label = xgb_model.predict(input_df)[0]
    risk_level = "High Risk" if final_prediction_label == 1 else "Low Risk"

    return_values = (final_prediction_proba, risk_level, crack_score)
    print(f"--> Returning from function with {len(return_values)} values.")
    return return_values

if __name__ == "__main__":
    CRACK_IMAGE_EXAMPLE = r'test_images/Crack3.jpg'
    NO_CRACK_IMAGE_EXAMPLE = r'test_images/NoCrack3.jpg'

    if not os.path.exists(CRACK_IMAGE_EXAMPLE) or not os.path.exists(NO_CRACK_IMAGE_EXAMPLE):
        print("\n❌ FATAL ERROR: Please update the placeholder image paths at the top of the 'if __name__ == '__main__':' block.")
        sys.exit()

    test_scenarios = [
        {
            "name": "Scenario 1: Intense Rainfall ('Monsoon Downpour')",
            "image_path": CRACK_IMAGE_EXAMPLE,
            "geospatial_data": {'SlopeAngle': 70, 'Rainfall': 180, 'PorePressure': 90, 'Displacement': 2, 'Strain': 1500, 'Temperature': 25, 'Vibrations': 1, 'Aspect': 180, 'Curvature': 0.7},
            "expected_outcome": "High Risk"
        },
        {
            "name": "Scenario 2: Vibration-Induced ('Blast Shock')",
            "image_path": CRACK_IMAGE_EXAMPLE,
            "geospatial_data": {'SlopeAngle': 80, 'Rainfall': 5, 'PorePressure': 2, 'Displacement': 0.5, 'Strain': 300, 'Temperature': 30, 'Vibrations': 45, 'Aspect': 100, 'Curvature': 0.9},
            "expected_outcome": "High Risk"
        },
        {
            "name": "Scenario 3: Freeze-Thaw Conditions ('Ice Wedge')",
            "image_path": CRACK_IMAGE_EXAMPLE,
            "geospatial_data": {'SlopeAngle': 65, 'Rainfall': 2, 'PorePressure': 15, 'Displacement': 4, 'Strain': 2000, 'Temperature': -2, 'Vibrations': 0, 'Aspect': 350, 'Curvature': 0.6},
            "expected_outcome": "High Risk"
        },
        {
            "name": "Scenario 4: Progressive Failure ('Slow Creep')",
            "image_path": CRACK_IMAGE_EXAMPLE,
            "geospatial_data": {'SlopeAngle': 78, 'Rainfall': 15, 'PorePressure': 8, 'Displacement': 15, 'Strain': 4500, 'Temperature': 28, 'Vibrations': 1, 'Aspect': 200, 'Curvature': 0.8},
            "expected_outcome": "High Risk"
        },
        {
            "name": "Scenario 5: Baseline Stable ('All Clear')",
            "image_path": NO_CRACK_IMAGE_EXAMPLE,
            "geospatial_data": {'SlopeAngle': 40, 'Rainfall': 0, 'PorePressure': 0, 'Displacement': 0, 'Strain': 100, 'Temperature': 25, 'Vibrations': 0, 'Aspect': 50, 'Curvature': -0.1},
            "expected_outcome": "Low Risk"
        },
        {
            "name": "Scenario 6: Tricky Case ('Cracked but Stable')",
            "image_path": CRACK_IMAGE_EXAMPLE, # Image has a crack...
            "geospatial_data": {'SlopeAngle': 60, 'Rainfall': 0, 'PorePressure': 0, 'Displacement': 0.1, 'Strain': 150, 'Temperature': 20, 'Vibrations': 0, 'Aspect': 220, 'Curvature': 0.4},
            "expected_outcome": "Low Risk" # ...but no triggers, so should be low risk.
        },
    ]

    print("\n" + "="*50)
    print("      RUNNING FULL SCENARIO TEST SUITE")
    print("="*50 + "\n")

    for test in test_scenarios:
        print(f"▶️  Testing: {test['name']}")
        
        prob, result, score = predict_rockfall_risk(test['image_path'], test['geospatial_data'])
        
        # Check if the result matches what we expected
        status = "✅ PASS" if result == test['expected_outcome'] else "❌ FAIL"
        
        print(f"   -> CNN Crack Score: {score:.2f}")
        print(f"   -> Final Prediction: {result} (Probability: {prob:.2%})")
        print(f"   -> Expected: {test['expected_outcome']}")
        print(f"   -> Status: {status}")
        print("-"*50)