# 🛒 Big Mart Sales — Retail Analytics & Prediction

End-to-end applied data science project on a real-world retail dataset: 8,523 products across 10 Big Mart outlets. Covers messy data cleaning, exploratory analysis of what drives sales, and regression modeling to predict `Item_Outlet_Sales`.

## 📊 Live Report
Open [`report/index.html`](report/index.html) in any browser for the full analysis + prediction report.

## 🔍 What This Project Covers
- **Real-world data cleaning** — inconsistent category labels (`'low fat'`, `'LF'`, `'reg'`), 17% missing product weights, 28% missing outlet sizes, physically implausible 0% visibility readings
- **Domain-aware imputation** — weight imputed per product ID, outlet size imputed per outlet type (not blind global fills)
- **EDA** — sales distribution, outlet performance, category/location breakdowns, ANOVA testing
- **Regression modeling** — Linear Regression, Decision Tree, Random Forest to predict per-item sales
- **Evaluation** — R², RMSE, MAE, actual-vs-predicted plots, residual analysis, feature importance

## 📁 Repo Structure
```
├── data/
│   ├── bigmart_raw.csv                 # Original raw dataset
│   ├── bigmart_cleaned.csv             # Cleaned & feature-engineered
│   ├── retail_model_results.csv        # R2/RMSE/MAE per model
│   └── retail_feature_importance.csv   # Random Forest feature importances
├── scripts/
│   ├── 07_clean_retail_data.py         # Cleaning & preprocessing
│   ├── 08_eda_retail.py                # Exploratory analysis + ANOVA
│   ├── 09_train_retail_models.py       # Trains 3 regression models
│   └── 10_evaluate_retail_models.py    # Generates evaluation charts
├── models/
│   ├── retail_random_forest_model.pkl  # Trained Random Forest (best model)
│   ├── retail_scaler.pkl               # StandardScaler for Linear Regression
│   └── retail_encoders.pkl             # LabelEncoders for categorical features
├── report/
│   ├── index.html                      # Full structured report
│   └── assets/                         # Chart PNGs
└── README.md
```

## 🚀 How to Run
```bash
pip install pandas scipy scikit-learn matplotlib seaborn joblib
cd scripts
python 07_clean_retail_data.py       # produces data/bigmart_cleaned.csv
python 08_eda_retail.py              # EDA charts + ANOVA
python 09_train_retail_models.py     # trains models, saves results
python 10_evaluate_retail_models.py  # evaluation charts
```

## 📈 Results

| Model | R² | RMSE | MAE |
|---|---|---|---|
| **Random Forest** ⭐ | **0.614** | 1024.7 | 716.4 |
| Decision Tree | 0.593 | 1052.4 | 729.6 |
| Linear Regression | 0.520 | 1142.3 | 856.1 |

**Top predictors:** Item MRP (53%) and Outlet Type (35%) — together explain ~88% of the model's predictive power. Product-level attributes (weight, fat content) matter comparatively little.

**Business takeaway:** Supermarket Type3 outlets outsell Grocery Stores 11x on average (₹3,694 vs ₹340 per item, ANOVA p<0.000001) — store format and pricing strategy are the biggest levers for revenue, not individual product tweaks.

## 🛠️ Tech Stack
Python · Pandas · SciPy · scikit-learn · Matplotlib · Seaborn

## 📄 License
MIT — free to use and adapt.
