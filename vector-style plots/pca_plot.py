# === PCA Plot ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, f1_score,
                             precision_recall_curve)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from xgboost import XGBClassifier

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42  # For LaTeX compatibility
matplotlib.rcParams['ps.fonttype'] = 42
sns.set(style="whitegrid")
plt.rcParams.update({'font.size': 12})

import warnings
warnings.filterwarnings('ignore')
from matplotlib import rcParams

rcParams['pdf.fonttype'] = 42  # Ensures LaTeX compatibility
rcParams['ps.fonttype'] = 42

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette=['green', 'red'], alpha=0.6, s=50)
plt.title('PCA - UAV Obstacle Detection')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title="Obstacle", labels=['No', 'Yes'])
plt.grid(True)
plt.tight_layout()
plt.savefig('pca_plot.pdf', format='pdf')
