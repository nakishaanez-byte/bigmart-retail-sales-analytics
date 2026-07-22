"""
Big Mart Sales - Retail Data Cleaning & Preprocessing
========================================================
Real-world retail dataset: 8,523 products across 10 outlets.
Goal: clean the data ready for EDA and sales prediction.
"""

import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)

# ---------------------------------------------------------
# 1. LOAD RAW DATA
# ---------------------------------------------------------
df = pd.read_csv('bigmart_sales.csv')
print("=" * 60)
print("RAW DATA OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\nDuplicate rows: {df.duplicated().sum()}")

df_clean = df.copy()

# ---------------------------------------------------------
# 2. FIX INCONSISTENT CATEGORICAL LABELS
# ---------------------------------------------------------
# Item_Fat_Content has messy variants: 'Low Fat', 'low fat', 'LF', 'reg', 'Regular'
print("\nBEFORE fixing Item_Fat_Content:", df_clean['Item_Fat_Content'].unique())
fat_map = {'low fat': 'Low Fat', 'LF': 'Low Fat', 'reg': 'Regular'}
df_clean['Item_Fat_Content'] = df_clean['Item_Fat_Content'].replace(fat_map)
print("AFTER fixing Item_Fat_Content:", df_clean['Item_Fat_Content'].unique())

# ---------------------------------------------------------
# 3. HANDLE MISSING VALUES
# ---------------------------------------------------------
# Item_Weight (1463 missing, ~17%) -> impute using mean weight per Item_Identifier
# (same product usually has same weight across outlets)
df_clean['Item_Weight'] = df_clean.groupby('Item_Identifier')['Item_Weight'].transform(
    lambda x: x.fillna(x.mean())
)
# Any remaining (products only in one outlet with the missing value) -> overall mean
df_clean['Item_Weight'] = df_clean['Item_Weight'].fillna(df_clean['Item_Weight'].mean())

# Outlet_Size (2410 missing, ~28%) -> impute using mode per Outlet_Type
# (grocery stores tend to be Small, supermarkets vary — use most common size per type)
mode_by_type = df_clean.groupby('Outlet_Type')['Outlet_Size'].agg(
    lambda x: x.mode()[0] if not x.mode().empty else 'Small'
)
print(f"\nOutlet_Size mode by Outlet_Type:\n{mode_by_type}")
df_clean['Outlet_Size'] = df_clean.apply(
    lambda row: mode_by_type[row['Outlet_Type']] if pd.isna(row['Outlet_Size']) else row['Outlet_Size'],
    axis=1
)

# ---------------------------------------------------------
# 4. FIX ZERO-VALUE ANOMALIES (Item_Visibility)
# ---------------------------------------------------------
# 0% visibility is physically implausible for a product that's stocked and sold.
# Treat as a data collection gap -> impute with mean visibility for that Item_Type
zero_vis_count = (df_clean['Item_Visibility'] == 0).sum()
print(f"\nItem_Visibility == 0 (implausible): {zero_vis_count} rows")
df_clean['Item_Visibility'] = df_clean['Item_Visibility'].replace(0, np.nan)
df_clean['Item_Visibility'] = df_clean.groupby('Item_Type')['Item_Visibility'].transform(
    lambda x: x.fillna(x.mean())
)

# ---------------------------------------------------------
# 5. REMOVE DUPLICATES
# ---------------------------------------------------------
before = len(df_clean)
df_clean = df_clean.drop_duplicates()
print(f"\nDuplicates removed: {before - len(df_clean)}")

# ---------------------------------------------------------
# 6. OUTLIER CHECK (Item_Outlet_Sales) - IQR method
# ---------------------------------------------------------
Q1 = df_clean['Item_Outlet_Sales'].quantile(0.25)
Q3 = df_clean['Item_Outlet_Sales'].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR
outliers = df_clean[df_clean['Item_Outlet_Sales'] > upper_bound]
print(f"\nSales outliers (upper, IQR method): {len(outliers)} rows (kept — high sales are real business signal, not errors)")

# ---------------------------------------------------------
# 7. FEATURE ENGINEERING
# ---------------------------------------------------------
# Outlet age (as of last known data year, 2013 for this dataset)
df_clean['Outlet_Age'] = 2013 - df_clean['Outlet_Establishment_Year']

# Simplify Item_Type into broader categories for easier analysis
food_items = ['Dairy', 'Meat', 'Fruits and Vegetables', 'Breakfast', 'Breads',
              'Starchy Foods', 'Seafood', 'Snack Foods', 'Frozen Foods', 'Baking Goods', 'Canned']
drink_items = ['Soft Drinks', 'Hard Drinks']
df_clean['Item_Category'] = df_clean['Item_Type'].apply(
    lambda x: 'Food' if x in food_items else ('Drinks' if x in drink_items else 'Non-Consumable')
)

# Non-consumables logically shouldn't have a fat content label -> mark as "Non-Edible"
df_clean.loc[df_clean['Item_Category'] == 'Non-Consumable', 'Item_Fat_Content'] = 'Non-Edible'

# Price per unit weight (value density)
df_clean['Price_per_Weight'] = (df_clean['Item_MRP'] / df_clean['Item_Weight']).round(2)

# ---------------------------------------------------------
# 8. FINAL CHECKS & SAVE
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("MISSING VALUES (after cleaning)")
print("=" * 60)
print(df_clean.isnull().sum()[df_clean.isnull().sum() > 0] if df_clean.isnull().sum().sum() > 0 else "None")

print(f"\nFinal shape: {df_clean.shape}")
df_clean.to_csv('bigmart_cleaned.csv', index=False)
print("Saved -> bigmart_cleaned.csv")
