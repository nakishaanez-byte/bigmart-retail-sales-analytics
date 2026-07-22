"""
Big Mart Sales - Regression Model Evaluation Visuals
========================================================
Actual vs Predicted plots, residual plots, model comparison,
and feature importance for the sales prediction models.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams['figure.dpi'] = 130
plt.rcParams['font.size'] = 10

model_names = ['Linear_Regression', 'Decision_Tree', 'Random_Forest']
display_names = ['Linear Regression', 'Decision Tree', 'Random Forest']

y_test = np.load('retail_y_test.npy')
preds = {n: np.load(f'retail_y_pred_{n}.npy') for n in model_names}

# ---------------------------------------------------------
# FIGURE 1: Actual vs Predicted (all 3 models)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
colors = ['#e76f51', '#f4a261', '#2a9d8f']
for ax, mname, dname, color in zip(axes, model_names, display_names, colors):
    ax.scatter(y_test, preds[mname], alpha=0.3, s=12, color=color)
    lims = [0, max(y_test.max(), preds[mname].max())]
    ax.plot(lims, lims, 'k--', linewidth=1, label='Perfect Prediction')
    ax.set_xlabel('Actual Sales')
    ax.set_ylabel('Predicted Sales' if mname == 'Linear_Regression' else '')
    ax.set_title(dname, fontweight='bold', fontsize=11)
    ax.legend(fontsize=8)
plt.suptitle('Actual vs Predicted Sales', fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig('retail_fig7_actual_vs_predicted.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# FIGURE 2: Residual Plots
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, mname, dname, color in zip(axes, model_names, display_names, colors):
    residuals = y_test - preds[mname]
    ax.scatter(preds[mname], residuals, alpha=0.3, s=12, color=color)
    ax.axhline(0, color='black', linestyle='--', linewidth=1)
    ax.set_xlabel('Predicted Sales')
    ax.set_ylabel('Residual (Actual - Predicted)' if mname == 'Linear_Regression' else '')
    ax.set_title(dname, fontweight='bold', fontsize=11)
plt.suptitle('Residual Plots — Model Comparison', fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig('retail_fig8_residuals.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# FIGURE 3: Model Comparison (R2, RMSE, MAE)
# ---------------------------------------------------------
results_df = pd.read_csv('retail_model_results.csv', index_col=0)
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
metrics = ['R2', 'RMSE', 'MAE']
colors_bar = ['#264653', '#2a9d8f', '#e9c46a']
for ax, metric, c in zip(axes, metrics, colors_bar):
    ax.bar(results_df.index, results_df[metric], color=c)
    ax.set_title(metric, fontweight='bold')
    plt.setp(ax.get_xticklabels(), rotation=20, ha='right')
plt.suptitle('Model Performance Comparison', fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig('retail_fig9_model_comparison.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# FIGURE 4: Feature Importance
# ---------------------------------------------------------
importance_df = pd.read_csv('retail_feature_importance.csv')
fig, ax = plt.subplots(figsize=(7, 5))
sns.barplot(data=importance_df, y='feature', x='importance', ax=ax, color='#2a9d8f')
ax.set_title('Feature Importance (Random Forest)', fontweight='bold')
ax.set_xlabel('Importance Score')
ax.set_ylabel('')
plt.tight_layout()
plt.savefig('retail_fig10_feature_importance.png', bbox_inches='tight')
plt.close()

print("All 4 evaluation figures generated.")
print("\nFinal comparison:")
print(results_df.round(4))
