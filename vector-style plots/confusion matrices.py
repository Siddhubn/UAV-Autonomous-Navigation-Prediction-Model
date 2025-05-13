# === Confusion Matrices ===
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


plt.figure(figsize=(15, 5))
for i, (name, model) in enumerate(models.items()):
    plt.subplot(1, 3, i + 1)
    cm = confusion_matrix(y_test, model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(name)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    print("\n")
plt.tight_layout()
plt.savefig('confusion_matrices.pdf', format='pdf')
