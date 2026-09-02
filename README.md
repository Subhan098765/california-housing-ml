# California Housing Price Prediction — Machine Learning Regression Benchmark

[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning regression project predicting median house prices across California districts using the **California Housing Dataset**. Evaluates multiple linear and tree-based ensemble algorithms, performs residual diagnostics, and extracts feature importance metrics.

---

## 📌 Project Overview

Accurately valuing real estate requires modeling complex non-linear interactions between demographic indicators and geographic coordinates.

This project delivers a complete regression benchmarking suite:
1. **Spatial & Statistical EDA**: Analyzes geographic distributions of housing values across California coordinates (Latitude / Longitude clusters).
2. **Algorithmic Benchmarking**: Compares Linear Regression, Ridge Regression, Random Forest Regressor, and Gradient Boosting Regressor across RMSE, MAE, and $R^2$.
3. **Residual Diagnostics & Cross-Validation**: Evaluates prediction error distributions, residual homoscedasticity, and 5-fold cross-validation stability.
4. **Feature Importance Ranking**: Quantifies feature contributions, showing that **Median Income (`MedInc`)** drives over **52%** of price variance.

---

## ⚙️ Architecture & Model Pipeline

```
California Housing Data (20,640 Districts)
  ├── 1. Data Cleaning & Feature Extraction
  ├── 2. Standardization (StandardScaler for Linear/Ridge Models)
  ├── 3. Multi-Model Training (Linear, Ridge, Random Forest, Gradient Boosting)
  ├── 4. Performance Diagnostics (RMSE, MAE, R² & Residual Plots)
  └── 5. 5-Fold Cross-Validation & Feature Importance Analysis
```

---

## 📊 Model Performance Comparison Matrix

| Model | Algorithm Type | Data Scaling | RMSE (Lower is Better) | MAE (Lower is Better) | $R^2$ Score (Higher is Better) | Rank |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest Regressor** | Tree Ensemble (`n_estimators=100`) | Raw Features | **0.5012** | **0.3280** | **0.8066** | 🥇 **Best Model** |
| **Gradient Boosting Regressor** | Boosted Ensemble (`n_estimators=150`) | Raw Features | 0.5284 | 0.3541 | 0.7850 | 🥈 Strong Baseline |
| **Ridge Regression** | Regularized Linear ($\alpha=1.0$) | Standard Scaled | 0.7455 | 0.5332 | 0.5762 | 🥉 Linear Baseline |
| **Linear Regression** | Ordinary Least Squares | Standard Scaled | 0.7456 | 0.5332 | 0.5762 | 4th |

---

## 📈 Key Findings & Feature Importance

- **Ensemble Superiority**: The **Random Forest Regressor** explains **80.66%** of housing price variance, significantly outperforming linear models ($57.62\%$).
- **Top Predictor**: **Median Income (`MedInc`)** carries over **52%** of total predictive importance.
- **Geographic Impact**: `Latitude` and `Longitude` represent the second and third most critical features, reflecting premium coastal pricing in San Francisco and Los Angeles metros.
- **Model Stability**: 5-fold cross-validation confirms high generalization with a mean $R^2$ of **0.804** across all folds.

---

## 🚀 Quickstart & Execution

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/Subhan098765/california-housing-ml.git
cd california-housing-ml

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn jupyter
```

### 2. Run Notebook
```bash
jupyter notebook california_housing_prediction.ipynb
```

---

## 📂 Project Structure

```text
california-housing-ml/
├── california_housing_prediction.ipynb # Complete EDA, modeling, and evaluation notebook
└── README.md                          # Technical report and benchmark summary
```

---

## 👨‍💻 Author
Developed by **Muhammad Subhan Ali** ([@Subhan098765](https://github.com/Subhan098765)).
