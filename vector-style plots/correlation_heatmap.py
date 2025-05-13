# === Imports ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set plot styles for LaTeX compatibility
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42  # Type 42 (TrueType) for editable text
matplotlib.rcParams['ps.fonttype'] = 42

sns.set(style="whitegrid")
plt.rcParams.update({'font.size': 12})

import warnings
warnings.filterwarnings('ignore')

# === Load Dataset ===
df = pd.read_csv('uav_navigation_dataset.csv')

# Convert timestamp column if present
if 'timestamp' in df.columns:
    df['timestamp'] = pd.to_datetime(df['timestamp'])

# === Compute Correlation Matrix ===
# Drop non-numeric or irrelevant columns
columns_to_drop = ['timestamp', 'latitude', 'longitude']
df_numeric = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

corr_matrix = df_numeric.corr()

# === Plot Correlation Heatmap ===
plt.figure(figsize=(12, 10))

sns.heatmap(
    corr_matrix,
    annot=True,         # Show correlation coefficients
    fmt=".2f",          # Format to 2 decimal places
    cmap='coolwarm',    # Color map
    linewidths=0.5,     # Grid lines
    annot_kws={"size": 10}  # Font size for numbers
)

plt.title('Feature Correlation Heatmap', fontsize=16)
plt.tight_layout()
plt.savefig('correlation_heatmap_annotated.pdf', format='pdf')  # Save as vector PDF
plt.show()
