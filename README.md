# Hybrid ARIMA-Transformer Intrusion Detection System (IDS)

This repository contains the official codebase for the IEEE research paper proposing a novel **Hybrid ARIMA-Transformer Architecture** with **Particle Swarm Optimization (PSO)** and **Explainable AI (SHAP)** for network anomaly detection.

## 📌 Architecture Overview
Modern cyber attacks present highly complex, non-linear patterns that evade traditional linear models, while pure deep learning models often lack interpretability. Our hybrid approach solves this:
1. **Linear Modeling (ARIMA):** Captures and filters out predictable, linear time-series trends from network traffic.
2. **Non-Linear Modeling (PyTorch Transformer):** A Multi-Head Self-Attention Transformer encoder learns the complex, non-linear attack signatures from the ARIMA residuals.
3. **Adaptive Thresholding (PSO):** Particle Swarm Optimization dynamically adjusts the anomaly detection sensitivity threshold (optimizing for F2-Score).
4. **Explainable AI (SHAP):** Provides a transparent, feature-level explanation of why the Transformer flagged specific traffic as an attack.

## 🚀 Results

Measured on 1,989 test records from a 10,000-row sample of KDD Cup 99. These counts are from the saved confusion matrix:

| | Flagged as attack | Not flagged |
| :--- | ---: | ---: |
| **Attack** (1,568) | 373 | 1,195 |
| **Normal** (421) | 3 | 418 |

- **Recall is 23.8%.** The detector misses about three of every four attacks, so it is not usable as an intrusion detector as it stands.
- **Precision is 99.2%** and the false positive rate is 0.71%. When it does raise an alert, the alert is almost always right.
- **ROC AUC is 0.96.** The error score separates attacks from normal traffic well. On the ROC curve, a single fixed threshold could catch about 98% of attacks at roughly 8% false positives.

The gap between the AUC and the recall points at the threshold, not the forecast. The threshold is set from the last 50 errors, and 79% of the test records are attacks, so attacks raise the threshold that is meant to catch them. A threshold set on normal traffic only is the next thing to try.

### Limits

- The threshold tuning (PSO) uses the true labels of the previous 50 test records. A live system would not have those labels right away.
- The KDD Cup 99 rows are a random sample reduced to one value with PCA, so their order is not real time order. That weakens the case for a time-series model on this data.
- There is no comparison with a simpler baseline, and KDD Cup 99 is an old dataset.
- The scripts set no random seed, so results change slightly between runs.

The ROC, precision-recall, confusion matrix and SHAP charts are in `results/`.

## 📂 Project Structure
*   `src/data_prep.py`: Data loading, scaling, and sequence generation.
*   `src/model_arima.py`: Baseline linear forecasting.
*   `src/model_transformer.py`: PyTorch Transformer encoder training.
*   `src/hybrid_detector.py`: PSO optimization and anomaly thresholding.
*   `src/xai_explainer.py`: SHAP integration for Explainable AI.
*   `src/evaluate.py`: End-to-end pipeline execution and IEEE metric/graph generation.
*   `results/`: Automatically generated IEEE-formatted PNG charts.

## ⚙️ Setup & Execution
1. Install requirements:
   ```bash
   pip install pandas numpy scikit-learn statsmodels torch pyswarm shap matplotlib
   ```
2. Run the end-to-end evaluation pipeline:
   ```bash
   python src/evaluate.py
   ```
This script will preprocess the data, train both the ARIMA and Transformer models, optimize the threshold using PSO, calculate SHAP values, and output the final IEEE metrics and graphs into the `results/` folder.
