"""
Big Mart Sales - Exploratory Data Analysis
=============================================
Visual + statistical analysis of what drives retail sales.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams['figure.dpi'] = 130
plt.rcParams['font.size'] = 10

df = pd.read_csv('bigmart_cleaned.csv')

# ---------------------------------------------------------
# FIGURE 1: Sales Distribution
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.histplot(df['Item_Outlet_Sales'], kde=True, color='#2a9d8f', bins=40, ax=ax)
ax.axvline(df['Item_Outlet_Sales'].mean(), color='#e76f51', linestyle='--',
           label=f"Mean: {df['Item_Outlet_Sales'].mean():.0f}")
ax.set_title(f"Item Outlet Sales Distribution (skew={df['Item_Outlet_Sales'].skew():.2f})", fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('retail_fig1_sales_dist.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# FIGURE 2: Sales by Outlet Type & Size
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.boxplot(data=df, x='Outlet_Type', y='Item_Outlet_Sales', ax=axes[0], color='#2a9d8f')
axes[0].set_title('Sales by Outlet Type', fontweight='bold')
axes[0].tick_params(axis='x', rotation=20)

sns.boxplot(data=df, x='Outlet_Size', y='Item_Outlet_Sales', ax=axes[1],
            order=['Small', 'Medium', 'High'], color='#f4a261')
axes[1].set_title('Sales by Outlet Size', fontweight='bold')
plt.tight_layout()
plt.savefig('retail_fig2_outlet_sales.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# FIGURE 3: Sales by Item Category & Location Tier
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
cat_order = df.groupby('Item_Category')['Item_Outlet_Sales'].mean().sort_values(ascending=False).index
sns.barplot(data=df, x='Item_Category', y='Item_Outlet_Sales', ax=axes[0], order=cat_order, color='#264653')
axes[0].set_title('Avg Sales by Item Category', fontweight='bold')

sns.barplot(data=df, x='Outlet_Location_Type', y='Item_Outlet_Sales', ax=axes[1], color='#e9c46a')
axes[1].set_title('Avg Sales by Location Tier', fontweight='bold')
plt.tight_layout()
plt.savefig('retail_fig3_category_location.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# FIGURE 4: Item_MRP vs Sales (the strongest relationship)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
sns.scatterplot(data=df, x='Item_MRP', y='Item_Outlet_Sales', hue='Outlet_Type',
                 alpha=0.4, s=15, ax=ax, palette='Set2')
ax.set_title('Item MRP vs Outlet Sales', fontweight='bold')
plt.tight_layout()
plt.savefig('retail_fig4_mrp_vs_sales.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# FIGURE 5: Correlation Heatmap
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
num_cols = ['Item_Weight', 'Item_Visibility', 'Item_MRP', 'Outlet_Age', 'Price_per_Weight', 'Item_Outlet_Sales']
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn', center=0, ax=ax, linewidths=0.5)
ax.set_title('Correlation Heatmap', fontweight='bold')
plt.tight_layout()
plt.savefig('retail_fig5_correlation.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------
# FIGURE 6: Sales by Outlet (individual store performance)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4.5))
outlet_sales = df.groupby('Outlet_Identifier')['Item_Outlet_Sales'].mean().sort_values(ascending=False)
colors = sns.color_palette('Set2', len(outlet_sales))
ax.bar(outlet_sales.index, outlet_sales.values, color=colors)
ax.set_title('Average Sales by Outlet', fontweight='bold')
ax.set_ylabel('Avg Item Outlet Sales')
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig('retail_fig6_by_outlet.png', bbox_inches='tight')
plt.close()

print("All 6 retail EDA figures generated.")

# ---------------------------------------------------------
# STATISTICAL SUMMARY
# ---------------------------------------------------------
print("\n--- Correlation with Sales ---")
print(corr['Item_Outlet_Sales'].sort_values(ascending=False).round(3))

print("\n--- ANOVA: Outlet_Type effect on Sales ---")
groups = [g['Item_Outlet_Sales'].values for _, g in df.groupby('Outlet_Type')]
f_stat, p_val = stats.f_oneway(*groups)
print(f"F={f_stat:.2f}, p={p_val:.6f}")

print("\n--- Avg Sales by Outlet Type ---")
print(df.groupby('Outlet_Type')['Item_Outlet_Sales'].agg(['mean', 'count']).round(1))
