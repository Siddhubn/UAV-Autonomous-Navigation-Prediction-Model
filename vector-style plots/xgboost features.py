import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
sns.set(style="whitegrid")
plt.rcParams.update({'font.size': 12})

import warnings
warnings.filterwarnings('ignore')

# === Load Dataset ===
df = pd.read_csv('uav_navigation_dataset.csv')

# === Drop unnecessary columns if needed ===
# You can adjust based on your actual column names
X = df.drop(columns=['obstacle', 'timestamp', 'latitude', 'longitude'], errors='ignore')
y = df['obstacle_detected']

# === Train-test split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# === Feature Scaling ===
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === Train XGBoost ===
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_model.fit(X_train_scaled, y_train)

# === Feature Importance ===
xgb_importance = pd.Series(xgb_model.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=xgb_importance, y=xgb_importance.index, palette='coolwarm')
plt.title('Feature Importance - XGBoost')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.grid(True)
plt.savefig('xgb_feature_importance.pdf', format='pdf')
