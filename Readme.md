# UAV Autonomous Navigation Prediction Model

**More Clarity at :** https://siddhubn.github.io/UAV-Autonomous-Navigation-Prediction-Model/

This project presents a **machine learning-based prediction model** for detecting obstacles in UAV (Unmanned Aerial Vehicle) navigation using IMU and geospatial sensor data. It performs classification to determine whether an obstacle is detected based on telemetry data and evaluates multiple models for optimal performance.

## Table of Contents

* [Overview](#overview)
* [Dataset](#dataset)
* [Feature Engineering](#feature-engineering)
* [Modeling](#modeling)
* [Evaluation Metrics](#evaluation-metrics)
* [Visualizations](#visualizations)
* [Exported Results](#exported-results)
* [Dependencies](#dependencies)
* [How to Run](#how-to-run)

---

## Overview

The core objective is to build a classification model that predicts whether a UAV detects an obstacle based on its IMU sensor readings and derived features. The process involves:

* Data preprocessing and feature engineering
* Training multiple classification models
* Cross-validation and metric evaluation
* Dimensionality reduction for visualization
* Feature importance analysis

---

## Dataset

* File: `uav_navigation_dataset.csv`
* Format: CSV
* Contains UAV telemetry data including:

  * Timestamps
  * IMU acceleration and gyroscope data (x, y, z axes)
  * GPS coordinates (latitude, longitude)
  * Obstacle detection label (`obstacle_detected`: binary)

---

## Feature Engineering

New features derived:

* **Acceleration Magnitude**:
  `acc_magnitude = sqrt(acc_x² + acc_y² + acc_z²)`

* **Gyroscope Magnitude**:
  `gyro_magnitude = sqrt(gyro_x² + gyro_y² + gyro_z²)`

These features enhance model interpretability and provide spatial motion insights.

---

## Modeling

Three supervised learning models were evaluated:

* **Logistic Regression**
* **Random Forest Classifier**
* **XGBoost Classifier**

Each model was trained using 80% of the data, with 5-fold stratified cross-validation for robust performance estimation.

---

## Evaluation Metrics

For each model, the following metrics were computed:

* **Accuracy**
* **Precision**
* **Recall**
* **F1-Score**
* **ROC AUC Score**
* **Cross-validated AUC**

Results were stored in a summary table and exported as a CSV (`uav_model_performance.csv`).

---

## Visualizations

Several plots were generated to support analysis:

* **PCA Scatterplot** – 2D projection of data using Principal Component Analysis.
* **ROC Curves** – Comparison of model performances.
* **Confusion Matrices** – Per-model error analysis.
* **Feature Importances** – Top predictors from XGBoost ranked by significance.

---

## Exported Results

* **Model Performance Table**: Saved as `uav_model_performance.csv` for academic reporting or further analysis.

---

## Dependencies

* Python 3.x
* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn
* xgboost

Install required packages using:

```bash
pip install -r requirements.txt
```

*Note: A sample `requirements.txt` should include the following:*

```txt
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
```

---

## How to Run

1. Ensure the `uav_navigation_dataset.csv` is in the same directory.
2. Run the script:

```bash
python app.py
```

3. The script will:

   * Train and evaluate models
   * Display performance summaries
   * Show multiple visualizations
   * Export a CSV summary file

---

## Additional Notes

* The Logistic Regression section prints the mathematical formulation for interpretability.
* This project is designed for both academic analysis and practical deployment insight into UAV navigation systems.

### Conclusion

This project demonstrates the effective use of machine learning models to predict obstacle detection in UAV navigation using IMU and telemetry data. By engineering meaningful features and comparing multiple classification algorithms, we identified high-performing models capable of making reliable predictions. The evaluation metrics and visualizations provide valuable insights into model behavior, while the exported results offer a foundation for further research or real-world integration into autonomous UAV systems.
