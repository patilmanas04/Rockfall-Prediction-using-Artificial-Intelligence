import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set academic style
plt.style.use('seaborn-v0_8-whitegrid')

# Load your ACTUAL dataset
try:
    df = pd.read_csv('synthetic_rockfall_dataset.csv')
except FileNotFoundError:
    print("Error: Put your synthetic_rockfall_dataset.csv in the same folder!")
    exit()

# Case Study 1: Intense Rainfall (Filter for Rainfall > 100)
cs1_data = df[df['Rainfall'] > 100]
plt.figure(figsize=(8, 5))
sns.regplot(data=cs1_data, x='Rainfall', y='PorePressure', scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
plt.title('Case Study 1: Actual Rainfall vs. Pore Pressure Correlation')
plt.xlabel('Cumulative Rainfall (mm)')
plt.ylabel('Pore Pressure (kPa)')
plt.savefig('cs1_rainfall_real.png', dpi=300, bbox_inches='tight')

# Case Study 2: Vibration (Filter for PPV > 15)
cs2_data = df[df['Vibrations'] > 15]
plt.figure(figsize=(8, 5))
sns.scatterplot(data=cs2_data, x='Vibrations', y='CrackScore', hue='Target', palette='coolwarm', alpha=0.7)
plt.title('Case Study 2: PPV Vibrations Impacting Crack Score')
plt.xlabel('Peak Particle Velocity (PPV in mm/s)')
plt.ylabel('CNN Crack Score')
plt.savefig('cs2_vibration_real.png', dpi=300, bbox_inches='tight')

# Case Study 3: Freeze-Thaw (Filter Temp between -5 and 5)
cs3_data = df[(df['Temperature'] >= -5) & (df['Temperature'] <= 5)]
plt.figure(figsize=(8, 5))
sns.histplot(data=cs3_data, x='CrackScore', hue='Target', kde=True, bins=20)
plt.title('Case Study 3: Crack Score Distribution in Freeze-Thaw Conditions')
plt.xlabel('CNN Crack Score')
plt.ylabel('Frequency of Scenarios')
plt.savefig('cs3_freezethaw_real.png', dpi=300, bbox_inches='tight')

# Case Study 4: Progressive Failure (Strain vs Displacement)
# Filter for high strain without extreme weather
cs4_data = df[(df['Strain'] > 2000) & (df['Rainfall'] < 50) & (df['Vibrations'] < 5)]
plt.figure(figsize=(8, 5))
sns.scatterplot(data=cs4_data, x='Strain', y='Displacement', hue='Target', palette='viridis')
plt.title('Case Study 4: Progressive Internal Strain vs. Surface Displacement')
plt.xlabel('Internal Strain (microstrain)')
plt.ylabel('Displacement (mm/week)')
plt.savefig('cs4_progressive_real.png', dpi=300, bbox_inches='tight')

# Case Study 5: Multi-Trigger (Heatmap of overlapping triggers)
cs5_features = ['Rainfall', 'Vibrations', 'PorePressure', 'SlopeAngle', 'CrackScore', 'Target']
corr_matrix = df[cs5_features].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='Reds', fmt='.2f')
plt.title('Case Study 5: Multi-Trigger Feature Correlation Matrix')
plt.savefig('cs5_multitrigger_real.png', dpi=300, bbox_inches='tight')

# Case Study 6: All-Clear Baseline (Target = 0)
cs6_data = df[df['Target'] == 0]
plt.figure(figsize=(8, 5))
sns.kdeplot(data=cs6_data, x='Displacement', fill=True, color='green', label='Stable Displacement')
sns.kdeplot(data=cs6_data, x='CrackScore', fill=True, color='blue', label='Stable Crack Score')
plt.title('Case Study 6: Density of Stability Indicators in Low Risk Scenarios')
plt.xlabel('Metric Value')
plt.ylabel('Density')
plt.legend()
plt.savefig('cs6_allclear_real.png', dpi=300, bbox_inches='tight')

print("All 6 real graphs generated. Put them in your LaTeX document.")