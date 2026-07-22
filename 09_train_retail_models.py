"""
Big Mart Sales - Sales Prediction (Regression)
=================================================
Predicts Item_Outlet_Sales using Linear Regression, Decision Tree,
and Random Forest regressors. Evaluates with R2, RMSE, MAE.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib

RANDOM_STATE = 42

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------
df = pd.read_csv('bigmart_cleaned.csv')
print(f"Loaded: {df.shape}")

# ---------------------------------------------------------
# 2. FEATURE SELECTION & ENCODING
# ---------------------------------------------------------
features = ['Item_Weight', 'Item_Fat_Content', 'Item_Visibility', 'Item_Type',
            'Item_MRP', 'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type',
            'Outlet_Age', 'Item_Category']
target = 'Item_Outlet_Sales'

model_df = df[features + [target]].copy()

encoders = {}
for col in ['Item_Fat_Content', 'Item_Type', 'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type', 'Item_Category']:
    le = LabelEncoder()
    model_df[col] = le.fit_transform(model_df[col])
    encoders[col] = le

X = model_df[features]
y = model_df[target]

# ---------------------------------------------------------
# 3. TRAIN/TEST SPLIT
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Train: {X_train.shape[0]}  Test: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. TRAIN MODELS
# ---------------------------------------------------------
models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
    'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_STATE)
}

results = {}
predictions = {}

for name, model in models.items():
    if name == 'Linear Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    results[name] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
    predictions[name] = y_pred

    print(f"\n{'='*50}\n{name}\n{'='*50}")
    print(f"R2 Score: {r2:.4f}")
    print(f"RMSE:     {rmse:.2f}")
    print(f"MAE:      {mae:.2f}")

# ---------------------------------------------------------
# 5. FEATURE IMPORTANCE (Random Forest)
# ---------------------------------------------------------
rf_model = models['Random Forest']
importance_df = pd.DataFrame({
    'feature': features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)
print(f"\n{'='*50}\nRandom Forest Feature Importance\n{'='*50}")
print(importance_df.to_string(index=False))

# ---------------------------------------------------------
# 6. SAVE ARTIFACTS
# ---------------------------------------------------------
np.save('retail_y_test.npy', y_test.values)
for name in models:
    np.save(f'retail_y_pred_{name.replace(" ", "_")}.npy', predictions[name])

results_df = pd.DataFrame(results).T
results_df.to_csv('retail_model_results.csv')
importance_df.to_csv('retail_feature_importance.csv', index=False)

joblib.dump(models['Random Forest'], 'retail_random_forest_model.pkl')
joblib.dump(scaler, 'retail_scaler.pkl')
joblib.dump(encoders, 'retail_encoders.pkl')

print("\nSaved -> retail_model_results.csv, retail_feature_importance.csv, model .pkl files")
print("Best model by R2:", results_df['R2'].idxmax(), f"({results_df['R2'].max():.4f})")
