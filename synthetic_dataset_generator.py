import pandas as pd
import numpy as np

# --- 1. Configuration ---
# We have 5 high-risk scenarios and 1 low-risk scenario.
# To get a 50/50 balance, we need to generate 5x more low-risk samples.
SAMPLES_PER_HIGH_RISK_SCENARIO = 2000
SAMPLES_FOR_LOW_RISK_SCENARIO = SAMPLES_PER_HIGH_RISK_SCENARIO * 5 # To balance the dataset

# --- 2. Scenario Generation Functions ---
# Each function creates a DataFrame for a specific rockfall scenario.

def generate_intense_rainfall_data(n_samples):
    """Scenario 1: The Monsoon Downpour"""
    # High correlation between Rainfall and Pore Pressure
    rainfall = np.random.uniform(100, 200, n_samples)
    pore_pressure = rainfall * 0.45 + np.random.uniform(5, 15, n_samples) # Directly linked to rain

    data = {
        'SlopeAngle': np.random.uniform(60, 80, n_samples),
        'Aspect': np.random.uniform(90, 270, n_samples),
        'Curvature': np.random.uniform(0.5, 1.0, n_samples),
        'Displacement': np.random.uniform(1, 5, n_samples),
        'Strain': np.random.uniform(500, 2000, n_samples),
        'Rainfall': rainfall,
        'Temperature': np.random.uniform(15, 30, n_samples), # Warm, rainy conditions
        'Vibrations': np.random.uniform(0, 2, n_samples),
        'PorePressure': np.clip(pore_pressure, 70, 100), # Ensure it stays in the high range
        'CrackScore': np.random.uniform(0.6, 0.9, n_samples),
        'Target': 1 # High Risk
    }
    return pd.DataFrame(data)

def generate_vibration_data(n_samples):
    """Scenario 2: The Blast Shock"""
    data = {
        'SlopeAngle': np.random.uniform(70, 85, n_samples),
        'Aspect': np.random.uniform(0, 360, n_samples),
        'Curvature': np.random.uniform(0.6, 1.0, n_samples),
        'Displacement': np.random.uniform(0, 1, n_samples),
        'Strain': np.random.uniform(100, 500, n_samples),
        'Rainfall': np.random.uniform(0, 10, n_samples),
        'Temperature': np.random.uniform(5, 35, n_samples),
        'Vibrations': np.random.uniform(20, 50, n_samples), # The main trigger
        'PorePressure': np.random.uniform(0, 5, n_samples),
        'CrackScore': np.random.uniform(0.7, 1.0, n_samples),
        'Target': 1 # High Risk
    }
    return pd.DataFrame(data)

def generate_freeze_thaw_data(n_samples):
    """Scenario 3: The Ice Wedge"""
    data = {
        'SlopeAngle': np.random.uniform(60, 80, n_samples),
        'Aspect': np.random.uniform(0, 360, n_samples),
        'Curvature': np.random.uniform(0.4, 0.8, n_samples),
        'Displacement': np.random.uniform(2, 6, n_samples),
        'Strain': np.random.uniform(1000, 2500, n_samples),
        'Rainfall': np.random.uniform(0, 5, n_samples), # Low rainfall, just enough for ice
        'Temperature': np.random.uniform(-5, 5, n_samples), # The main trigger
        'Vibrations': np.random.uniform(0, 1, n_samples),
        'PorePressure': np.random.uniform(10, 30, n_samples),
        'CrackScore': np.random.uniform(0.8, 1.0, n_samples),
        'Target': 1 # High Risk
    }
    return pd.DataFrame(data)

def generate_progressive_failure_data(n_samples):
    """Scenario 4: The Slow Creep"""
    data = {
        'SlopeAngle': np.random.uniform(70, 90, n_samples),
        'Aspect': np.random.uniform(0, 360, n_samples),
        'Curvature': np.random.uniform(0.5, 1.0, n_samples),
        'Displacement': np.random.uniform(8, 20, n_samples), # The main trigger
        'Strain': np.random.uniform(3000, 5000, n_samples), # The other main trigger
        'Rainfall': np.random.uniform(0, 20, n_samples),
        'Temperature': np.random.uniform(5, 40, n_samples),
        'Vibrations': np.random.uniform(0, 2, n_samples),
        'PorePressure': np.random.uniform(0, 10, n_samples),
        'CrackScore': np.random.uniform(0.9, 1.0, n_samples),
        'Target': 1 # High Risk
    }
    return pd.DataFrame(data)

def generate_combination_failure_data(n_samples):
    """Scenario 5: The Perfect Storm"""
    data = {
        'SlopeAngle': np.random.uniform(65, 85, n_samples),
        'Aspect': np.random.uniform(0, 360, n_samples),
        'Curvature': np.random.uniform(0.5, 1.0, n_samples),
        'Displacement': np.random.uniform(1, 4, n_samples),
        'Strain': np.random.uniform(500, 1500, n_samples),
        'Rainfall': np.random.uniform(40, 80, n_samples), # Moderate rain
        'Temperature': np.random.uniform(10, 30, n_samples),
        'Vibrations': np.random.uniform(5, 15, n_samples), # Minor blast
        'PorePressure': np.random.uniform(30, 60, n_samples),
        'CrackScore': np.random.uniform(0.7, 1.0, n_samples),
        'Target': 1 # High Risk
    }
    return pd.DataFrame(data)

def generate_stable_data(n_samples):
    """Scenario 6: The All Clear (Stable Baseline)"""
    data = {
        'SlopeAngle': np.random.uniform(35, 50, n_samples),
        'Aspect': np.random.uniform(0, 360, n_samples),
        'Curvature': np.random.uniform(-0.5, 0.5, n_samples),
        'Displacement': np.random.uniform(0, 0.5, n_samples),
        'Strain': np.random.uniform(0, 200, n_samples),
        'Rainfall': np.random.uniform(0, 5, n_samples),
        'Temperature': np.random.uniform(5, 40, n_samples),
        'Vibrations': np.random.uniform(0, 1, n_samples),
        'PorePressure': np.random.uniform(0, 2, n_samples),
        'CrackScore': np.random.uniform(0.0, 0.2, n_samples),
        'Target': 0 # Low Risk
    }
    return pd.DataFrame(data)

# --- 3. Generate and Combine DataFrames ---
print("Generating data for all scenarios...")
df_rain = generate_intense_rainfall_data(SAMPLES_PER_HIGH_RISK_SCENARIO)
df_vibration = generate_vibration_data(SAMPLES_PER_HIGH_RISK_SCENARIO)
df_freeze = generate_freeze_thaw_data(SAMPLES_PER_HIGH_RISK_SCENARIO)
df_progressive = generate_progressive_failure_data(SAMPLES_PER_HIGH_RISK_SCENARIO)
df_combo = generate_combination_failure_data(SAMPLES_PER_HIGH_RISK_SCENARIO)
df_stable = generate_stable_data(SAMPLES_FOR_LOW_RISK_SCENARIO)

# Combine all scenarios into a single dataset
final_df = pd.concat([
    df_rain,
    df_vibration,
    df_freeze,
    df_progressive,
    df_combo,
    df_stable
])

# --- 4. Finalize the Dataset ---
# Shuffle the dataset to mix all the scenarios together randomly.
# This is crucial for training a good model!
final_df = final_df.sample(frac=1).reset_index(drop=True)

# --- 5. Save to CSV and Verify ---
output_filename = 'synthetic_rockfall_dataset.csv'
final_df.to_csv(output_filename, index=False)

print(f"\nDataset generation complete! Saved as '{output_filename}'")
print("\n--- Dataset Info ---")
final_df.info()

print("\n--- Target Label Balance ---")
print(final_df['Target'].value_counts())

print("\n--- First 5 Rows of the Dataset ---")
print(final_df.head())