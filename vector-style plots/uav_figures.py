import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, roc_curve,
                             precision_recall_curve, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from xgboost import XGBClassifier
from graphviz import Digraph
import warnings

# === Configuration ===
warnings.filterwarnings("ignore")
sns.set(style="whitegrid")
plt.rcParams.update({'font.size': 12, 'pdf.fonttype': 42, 'ps.fonttype': 42})

# === Load Dataset ===
df = pd.read_csv('uav_navigation_dataset.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])

# === Feature Engineering ===
df['acc_magnitude'] = np.sqrt(df['imu_acc_x']**2 + df['imu_acc_y']**2 + df['imu_acc_z']**2)
df['gyro_magnitude'] = np.sqrt(df['imu_gyro_x']**2 + df['imu_gyro_y']**2 + df['imu_gyro_z']**2)

X = df.drop(columns=['timestamp', 'latitude', 'longitude', 'obstacle_detected'])
y = df['obstacle_detected']

# === Standardization ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=42)

# === Models ===
models = {
    'Logistic Regression': LogisticRegression(),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(eval_metric='logloss', use_label_encoder=False, random_state=42)
}

probas = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    probas[name] = model.predict_proba(X_test)[:, 1]

# === PCA Plot ===
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette=['green', 'red'], alpha=0.6, s=50)
plt.title('PCA - UAV Obstacle Detection')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title="Obstacle", labels=['No', 'Yes'])
plt.grid(True)
plt.tight_layout()
plt.savefig('pca_plot.pdf', format='pdf')

# === ROC Curve ===
plt.figure(figsize=(8, 6))
for name in models:
    fpr, tpr, _ = roc_curve(y_test, probas[name])
    auc_score = roc_auc_score(y_test, probas[name])
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.2f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.title('ROC Curve Comparison')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.savefig('roc_curve_comparison.pdf', format='pdf')

# === Precision-Recall Curve ===
plt.figure(figsize=(8, 6))
for name in models:
    precision, recall, _ = precision_recall_curve(y_test, probas[name])
    plt.plot(recall, precision, label=f'{name}', linewidth=2)
plt.title('Precision-Recall Curve Comparison')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.legend(loc='best')
plt.grid(True)
plt.tight_layout()
plt.savefig('pr_curve_comparison.pdf', format='pdf')

# === Confusion Matrices ===
plt.figure(figsize=(15, 5))
for i, (name, model) in enumerate(models.items()):
    plt.subplot(1, 3, i + 1)
    cm = confusion_matrix(y_test, model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(name)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrices.pdf', format='pdf')

# === System Architecture Flowchart (Graphviz) ===
dot = Digraph(comment='UAV Obstacle Detection Pipeline', format='pdf')
dot.attr(rankdir='LR', size='8')
dot.node('A', 'UAV Sensor Data\n(GPS, IMU, etc.)', shape='box', style='filled', fillcolor='#AED6F1')
dot.node('B', 'Feature Engineering\n(acc_mag, gyro_mag)', shape='box', style='filled', fillcolor='#A9DFBF')
dot.node('C', 'Standardization\n(Scaling)', shape='box', style='filled', fillcolor='#F9E79F')
dot.node('D', 'ML Models\n(LogReg, RF, XGBoost)', shape='box', style='filled', fillcolor='#F5B7B1')
dot.node('E', 'Evaluation\n(ROC, F1, CM)', shape='box', style='filled', fillcolor='#D2B4DE')
dot.node('F', 'Obstacle Detected?\n(Yes / No)', shape='diamond', style='filled', fillcolor='#FADBD8')
dot.edges(['AB', 'BC', 'CD', 'DE', 'EF'])
dot.render('uav_pipeline_flowchart', cleanup=True)

from sklearn.datasets import make_classification
from sklearn.svm import SVC

X_vis, y_vis = make_classification(n_features=2, n_redundant=0, n_informative=2, n_clusters_per_class=1, n_samples=100)
svm = SVC(kernel='linear')
svm.fit(X_vis, y_vis)

w = svm.coef_[0]
a = -w[0] / w[1]
xx = np.linspace(-3, 3)
yy = a * xx - (svm.intercept_[0]) / w[1]

plt.figure(figsize=(8, 6))
plt.plot(xx, yy, 'k-')
plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y_vis, cmap=plt.cm.coolwarm)
plt.title('SVM Hyperplane Margin Visualization')
plt.savefig("svm_margin.pdf", format='pdf')