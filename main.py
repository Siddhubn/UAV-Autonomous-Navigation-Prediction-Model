# === Section 1: Setup and Imports ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from xgboost import XGBClassifier

import warnings
warnings.filterwarnings('ignore')
sns.set(style="whitegrid")
plt.rcParams.update({'font.size': 12})

# === Section 2: Load and Inspect Dataset ===
df = pd.read_csv('uav_navigation_dataset.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Check class balance
print("\n=== Class Distribution ===\n", df['obstacle_detected'].value_counts(normalize=True))

# === Section 3: Feature Engineering ===
df['acc_magnitude'] = np.sqrt(df['imu_acc_x']**2 + df['imu_acc_y']**2 + df['imu_acc_z']**2)
df['gyro_magnitude'] = np.sqrt(df['imu_gyro_x']**2 + df['imu_gyro_y']**2 + df['imu_gyro_z']**2)

X = df.drop(columns=['timestamp', 'latitude', 'longitude', 'obstacle_detected'])
y = df['obstacle_detected']

# === Section 4: Preprocessing ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42)

# === Section 5: Define Models ===
models = {
    'Logistic Regression': LogisticRegression(),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(eval_metric='logloss', random_state=42)
}

results = []
probas = {}
folds = StratifiedKFold(n_splits=5)

# === Section 6: Train, Evaluate, Cross-Validate ===
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cv_auc = cross_val_score(model, X_scaled, y, cv=folds, scoring='roc_auc').mean()
    results.append({
        'Model': name,
        'Accuracy': report['accuracy'],
        'Precision': report['1']['precision'],
        'Recall': report['1']['recall'],
        'F1-score': f1,
        'AUC': auc,
        'CV AUC': cv_auc
    })
    probas[name] = y_proba

# === Section 7: Metrics Table ===
results_df = pd.DataFrame(results)
print("\n=== Model Performance Summary ===\n")
print(results_df)

# === Section 8: PCA Visualization ===
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette=['green', 'red'], alpha=0.6)
plt.title('PCA - UAV Obstacle Detection')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title="Obstacle", labels=['No', 'Yes'])
plt.tight_layout()
plt.grid(True)
plt.show()

# === Section 9: ROC Curve Comparison ===
plt.figure(figsize=(8, 6))
for name in models:
    fpr, tpr, _ = roc_curve(y_test, probas[name])
    auc_score = roc_auc_score(y_test, probas[name])
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.2f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.title('ROC Curve Comparison')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.show()

# === Section 10: Confusion Matrices ===
plt.figure(figsize=(12, 4))
for i, (name, model) in enumerate(models.items()):
    plt.subplot(1, 3, i + 1)
    cm = confusion_matrix(y_test, model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(name)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
plt.tight_layout()
plt.show()

# === Section 11: Feature Importances (XGBoost) ===
xgb_model = models['XGBoost']
xgb_importance = pd.Series(xgb_model.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(x=xgb_importance, y=xgb_importance.index, palette='coolwarm')
plt.title('Feature Importance - XGBoost')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.grid(True)
plt.show()

# === Section 12: Logistic Regression Equation ===
print("\n=== Logistic Regression Mathematical Equation ===")
print("P(y=1|X) = 1 / (1 + exp(-(β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ)))")
print("Where:")
print("- y = predicted probability of obstacle detection")
print("- β = model coefficients")
print("- x = input features (standardized)")

# === Section 13: Export Performance Table for Paper ===
results_df.to_csv("uav_model_performance.csv", index=False)
