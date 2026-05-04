"""
=============================================================================
CSC 62201: FUNDAMENTALS OF MACHINE LEARNING  |  SEMESTER 2, 2025/26
QUESTION 2 – HOUSE PRICE REGRESSION
Dataset: kc_house_data.csv
=============================================================================
"""

import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')
np.random.seed(42)


# =============================================================================
# PART A – DATA PREPARATION
# =============================================================================

# ── A1. Load dataset and summary statistics ───────────────────────────────
print("=" * 70)
print("A1. LOAD DATASET – SUMMARY STATISTICS")
print("=" * 70)

df = pd.read_csv('kc_house_data.csv')

print(f"\nDataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nSummary statistics:")
print(df.describe().to_string())

print("\nFeature descriptions:")
feature_desc = {
    'id'            : 'Unique house identifier',
    'date'          : 'Date house was sold',
    'price'         : 'TARGET – sale price in USD',
    'bedrooms'      : 'Number of bedrooms',
    'bathrooms'     : 'Number of bathrooms',
    'sqft_living'   : 'Living area in square feet',
    'sqft_lot'      : 'Lot area in square feet',
    'floors'        : 'Number of floors',
    'waterfront'    : 'Waterfront view (0/1)',
    'view'          : 'Quality of view (0–4)',
    'condition'     : 'Overall condition (1–5)',
    'grade'         : 'Overall grade (1–13)',
    'sqft_above'    : 'Square footage above basement',
    'sqft_basement' : 'Square footage of basement',
    'yr_built'      : 'Year house was built',
    'yr_renovated'  : 'Year of renovation (0 if never)',
    'zipcode'       : 'ZIP code of house location',
    'lat'           : 'Latitude coordinate',
    'long'          : 'Longitude coordinate',
    'sqft_living15' : 'Living area of nearest 15 neighbours (sqft)',
    'sqft_lot15'    : 'Lot area of nearest 15 neighbours (sqft)',
}
for col, desc in feature_desc.items():
    print(f"  {col:<20s} : {desc}")

"""
EXPLANATION (A1):
  The dataset has 21,613 house sales in King County, USA.
  There are 21 columns: an ID, a date, 18 numeric features, and the target
  'price'.  The average house price is around $540,000 with a large spread.

HOW TO EXPLAIN IN PRESENTATION:
  "We loaded the King County house sales dataset. It has over 21,000 rows
   and 21 columns. The target we want to predict is price. Features include
   property size, number of rooms, location, and quality ratings."
"""

# ── A2. Missing values and duplicates ─────────────────────────────────────
print("\n" + "=" * 70)
print("A2. MISSING VALUES AND DUPLICATES")
print("=" * 70)

print(f"Missing values BEFORE cleaning: {df.isnull().sum().sum()}")
print(f"Duplicate rows BEFORE cleaning: {df.duplicated().sum()}")

# Drop columns that are not useful predictors
df.drop(['id', 'date'], axis=1, inplace=True)

# Drop any duplicates (none expected but good practice)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"\nMissing values AFTER cleaning: {df.isnull().sum().sum()}")
print(f"Duplicate rows AFTER cleaning: {df.duplicated().sum()}")
print(f"Shape after cleaning: {df.shape}")

"""
EXPLANATION (A2):
  The dataset has no missing values and no duplicate rows.
  We dropped 'id' (just a label) and 'date' (would need time-series handling).

HOW TO EXPLAIN IN PRESENTATION:
  "This dataset is already very clean – no missing values and no duplicates.
   We removed the 'id' column because it's just a label, and the 'date'
   column because handling dates properly is outside the scope here."
"""

# ── A3. Feature scaling ───────────────────────────────────────────────────
print("\n" + "=" * 70)
print("A3. FEATURE SCALING")
print("=" * 70)

X = df.drop('price', axis=1)
y = df['price']

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

print("Before scaling – sqft_living stats:")
print(f"  Mean={X['sqft_living'].mean():.1f}, Std={X['sqft_living'].std():.1f}")
print("After scaling – sqft_living stats:")
print(f"  Mean={X_scaled['sqft_living'].mean():.4f}, Std={X_scaled['sqft_living'].std():.4f}")

"""
EXPLANATION (A3):
  Features like sqft_lot can be in the hundreds of thousands while floors
  is between 1 and 4.  Linear Regression uses gradient descent and the
  large features would dominate the learning.  StandardScaler normalises all
  features to mean=0, std=1, making the model learn from all features equally.

HOW TO EXPLAIN IN PRESENTATION:
  "Scaling matters because Linear Regression is sensitive to feature size.
   If sqft_lot is 500,000 and floors is 2, the model will focus on sqft_lot
   and almost ignore floors.  After scaling, all features have equal influence."
"""

# ── A4. Train-test split ──────────────────────────────────────────────────
print("\n" + "=" * 70)
print("A4. TRAIN-TEST SPLIT")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42)

print(f"Training set : {X_train.shape[0]} samples")
print(f"Testing set  : {X_test.shape[0]} samples")

"""
EXPLANATION (A4):
  We use an 80/20 split.  20 % gives us over 4,300 test samples, which is
  enough to reliably estimate generalisation performance.

HOW TO EXPLAIN IN PRESENTATION:
  "We used 80 % of the data for training and 20 % for testing.
   With 21,000 rows, even 20 % gives us 4,000+ test samples to evaluate
   how well the model generalises to new houses it hasn't seen."
"""

# ── A5. Target distribution ───────────────────────────────────────────────
print("\n" + "=" * 70)
print("A5. TARGET VARIABLE DISTRIBUTION")
print("=" * 70)

plt.figure(figsize=(9, 5))
plt.hist(y / 1e6, bins=60, color='steelblue', edgecolor='white')
plt.axvline(y.mean() / 1e6, color='red', linestyle='--',
            label=f'Mean = ${y.mean()/1e6:.2f}M')
plt.axvline(y.median() / 1e6, color='orange', linestyle='--',
            label=f'Median = ${y.median()/1e6:.2f}M')
plt.title('Distribution of House Prices')
plt.xlabel('Price (Millions USD)')
plt.ylabel('Number of Houses')
plt.legend()
plt.tight_layout()
plt.savefig('Q2_A5_price_distribution.png', dpi=120, bbox_inches='tight')
plt.show()
print("Saved: Q2_A5_price_distribution.png")
print(f"\nMean price : ${y.mean():,.0f}")
print(f"Median price: ${y.median():,.0f}")
print(f"Skewness    : {y.skew():.3f}  (positive = right-skewed)")

"""
INTERPRETATION:
  The price distribution is right-skewed (long tail to the right).
  The mean ($540k) is pulled up by expensive houses, while the median ($450k)
  is a better measure of the typical house.

HOW TO EXPLAIN IN PRESENTATION:
  "House prices are right-skewed – most houses are affordable but a small
   number of very expensive houses pull the average upward.  The mean is
   higher than the median because of these outliers.  This skewness can
   make Linear Regression perform worse on expensive houses."
"""


# =============================================================================
# PART B – EXPLORATORY ANALYSIS
# =============================================================================

# ── B6. Scatter plots ─────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("B6. SCATTER PLOTS – FEATURES vs PRICE")
print("=" * 70)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Use original (unscaled) X for interpretability
axes[0].scatter(df['sqft_living'], df['price'] / 1e6,
                alpha=0.2, s=10, color='steelblue')
axes[0].set_title('Living Area vs Price')
axes[0].set_xlabel('Living Area (sqft)')
axes[0].set_ylabel('Price (Millions USD)')

axes[1].scatter(df['grade'], df['price'] / 1e6,
                alpha=0.2, s=10, color='darkorange')
axes[1].set_title('Grade vs Price')
axes[1].set_xlabel('Grade (1–13)')
axes[1].set_ylabel('Price (Millions USD)')

plt.tight_layout()
plt.savefig('Q2_B6_scatter_plots.png', dpi=120, bbox_inches='tight')
plt.show()
print("Saved: Q2_B6_scatter_plots.png")

"""
INTERPRETATION:
  sqft_living vs price: Strong positive linear trend – larger homes cost more.
    A clear linear relationship suggests Linear Regression should work well here.
  grade vs price: Also a strong positive trend – higher-quality builds cost more.
    The relationship is slightly non-linear at the extremes.

HOW TO EXPLAIN IN PRESENTATION:
  "These scatter plots show that living area and grade are both strongly
   related to price.  Bigger homes and better-quality builds cost more.
   The living area relationship looks nearly linear, which is good news
   for our Linear Regression model."
"""

# ── B7. Correlation matrix ─────────────────────────────────────────────────
print("\n" + "=" * 70)
print("B7. CORRELATION MATRIX")
print("=" * 70)

# Select a manageable subset of features for the heatmap
corr_cols = ['price', 'sqft_living', 'grade', 'sqft_above',
             'sqft_living15', 'bathrooms', 'bedrooms', 'yr_built', 'lat']
corr_matrix = df[corr_cols].corr()

plt.figure(figsize=(9, 7))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, square=True)
plt.title('Correlation Matrix – Key Features vs Price')
plt.tight_layout()
plt.savefig('Q2_B7_correlation_matrix.png', dpi=120, bbox_inches='tight')
plt.show()
print("Saved: Q2_B7_correlation_matrix.png")

print("\nCorrelation with price (sorted):")
print(df.drop('price', axis=1).corrwith(df['price']).sort_values(ascending=False).to_string())

"""
INTERPRETATION:
  Strongest predictors of price:
  1. sqft_living  (~0.70) – size is the most powerful predictor.
  2. grade         (~0.67) – construction quality.
  3. sqft_above    (~0.61) – closely related to living area.
  4. sqft_living15 (~0.59) – neighbourhood size matters.
  5. bathrooms     (~0.52) – more bathrooms = larger/luxury house.

HOW TO EXPLAIN IN PRESENTATION:
  "The correlation matrix shows that living area has the strongest correlation
   with price at about 0.70.  Grade and the number of bathrooms also have
   strong positive correlations.  Latitude also correlates – houses in the
   north of King County tend to be more expensive."
"""

# ── B8. Top features ──────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("B8. TOP FEATURES JUSTIFICATION")
print("=" * 70)

top_features = ['sqft_living', 'grade', 'bathrooms', 'lat', 'sqft_living15']
print("Selected top features:", top_features)
print("Evidence: correlation with price:")
print(df[top_features].corrwith(df['price']).sort_values(ascending=False).to_string())
print("""
Justification:
  sqft_living  – highest correlation (0.70) and clear linear scatter plot.
  grade        – second highest; reflects build quality and luxury finishes.
  bathrooms    – proxy for house size and quality.
  lat          – location matters; north King County commands premium prices.
  sqft_living15 – neighbourhood size shows the area's overall housing standard.
""")

# ── B9. Outlier detection ─────────────────────────────────────────────────
print("\n" + "=" * 70)
print("B9. OUTLIER DETECTION")
print("=" * 70)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].boxplot(df['price'] / 1e6, vert=True)
axes[0].set_title('Boxplot – House Price')
axes[0].set_xlabel('Price')
axes[0].set_ylabel('Price (Millions USD)')

axes[1].boxplot(df['sqft_living'], vert=True)
axes[1].set_title('Boxplot – Living Area (sqft)')
axes[1].set_xlabel('sqft_living')
axes[1].set_ylabel('Square Feet')

plt.tight_layout()
plt.savefig('Q2_B9_outliers.png', dpi=120, bbox_inches='tight')
plt.show()
print("Saved: Q2_B9_outliers.png")

q99 = df['price'].quantile(0.99)
print(f"Houses above 99th percentile price (>${q99:,.0f}): {(df['price'] > q99).sum()}")
print("""
Outlier Impact on Regression:
  Linear Regression minimises squared error, so large outliers (very expensive
  houses) have a disproportionate influence on the model coefficients.
  This causes the model to shift the regression line toward those extreme
  points, harming predictions for typical houses.
""")

# ── B10. Summary ──────────────────────────────────────────────────────────
print("=" * 70)
print("B10. EXPLORATORY ANALYSIS SUMMARY")
print("=" * 70)
print("""
Modeling Implications:
  • sqft_living, grade, bathrooms, lat, sqft_living15 are the strongest predictors.
  • Price is right-skewed; a log-transform could help Linear Regression.
  • Outlier houses above $3M may distort Linear Regression coefficients.
  • Decision Tree can naturally handle outliers and non-linear relationships.
  • Feature scaling is applied so Linear Regression converges properly.
""")


# =============================================================================
# PART C – MODEL TRAINING
# =============================================================================

print("=" * 70)
print("PART C – MODEL TRAINING")
print("=" * 70)

reg_models = {}

# ── C11. Linear Regression ────────────────────────────────────────────────
t0 = time.time()
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_time = time.time() - t0
lr_pred = lr.predict(X_test)

reg_models['Linear Regression'] = {'model': lr, 'time': lr_time, 'pred': lr_pred}
print(f"C11. Linear Regression trained in {lr_time:.4f} s")

# ── C12. Decision Tree Regressor ──────────────────────────────────────────
t0 = time.time()
dt = DecisionTreeRegressor(max_depth=8, random_state=42)
dt.fit(X_train, y_train)
dt_time = time.time() - t0
dt_pred = dt.predict(X_test)

reg_models['Decision Tree'] = {'model': dt, 'time': dt_time, 'pred': dt_pred}
print(f"C12. Decision Tree Regressor (depth=8) trained in {dt_time:.4f} s")

# ── C13. Predicted vs Actual plots ────────────────────────────────────────
print("\nC13. Predicted vs Actual Plots")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, info), color in zip(
        axes, reg_models.items(), ['steelblue', 'darkorange']):
    ax.scatter(y_test / 1e6, info['pred'] / 1e6,
               alpha=0.2, s=10, color=color)
    lims = [0, max(y_test.max(), info['pred'].max()) / 1e6 * 1.05]
    ax.plot(lims, lims, 'r--', linewidth=1, label='Perfect Prediction')
    ax.set_title(f'{name} – Predicted vs Actual')
    ax.set_xlabel('Actual Price (Millions USD)')
    ax.set_ylabel('Predicted Price (Millions USD)')
    ax.legend()

plt.tight_layout()
plt.savefig('Q2_C13_predicted_vs_actual.png', dpi=120, bbox_inches='tight')
plt.show()
print("Saved: Q2_C13_predicted_vs_actual.png")

"""
INTERPRETATION:
  A perfect model would have all points on the red dashed line.
  Linear Regression shows a reasonable but loose fit; it underestimates
  very expensive houses (points above the line at high actual values).
  Decision Tree is tighter around the diagonal for mid-range prices but
  still struggles with extreme values.

HOW TO EXPLAIN IN PRESENTATION:
  "Points on the red dashed line are perfect predictions.
   Both models do reasonably well for average-priced houses.
   For very expensive houses, both models underestimate the price –
   that is the most common pattern of error in house price prediction."
"""

# ── C14. Prediction comparison table ─────────────────────────────────────
print("\nC14. Prediction Comparison Table (first 15 test samples):")
comp = pd.DataFrame({
    'Actual ($)': y_test.values[:15].astype(int),
    'LR_Pred ($)': lr_pred[:15].astype(int),
    'DT_Pred ($)': dt_pred[:15].astype(int),
    'LR_Error': (lr_pred[:15] - y_test.values[:15]).astype(int),
    'DT_Error': (dt_pred[:15] - y_test.values[:15]).astype(int),
})
print(comp.to_string(index=False))

# ── C15. Training time and model complexity ────────────────────────────────
print(f"""
C15. Training Time and Model Complexity:
  Linear Regression : {reg_models['Linear Regression']['time']:.4f} s
    – Solves a closed-form equation (matrix multiplication). Very fast.
    – 19 coefficients (one per feature) + 1 intercept. Simple.

  Decision Tree     : {reg_models['Decision Tree']['time']:.4f} s
    – Builds a tree by finding the best split at each node.
    – max_depth=8 allows up to 2^8=256 leaf nodes. More complex.
""")

# ── C16. Prediction pattern differences ───────────────────────────────────
print("C16. Prediction Pattern Differences:")
lr_errors = np.abs(lr_pred - y_test.values)
dt_errors = np.abs(dt_pred - y_test.values)
print(f"""
  Mean Absolute Error – LR: ${lr_errors.mean():,.0f}  DT: ${dt_errors.mean():,.0f}
  LR tends to underestimate luxury houses (> $1M) because the linear model
  cannot capture the exponential premium of top-tier properties.
  Decision Tree does better for typical houses but can over- or under-fit
  depending on depth. At depth=8, it captures more local patterns.
""")


# =============================================================================
# PART D – EVALUATION AND ERROR ANALYSIS
# =============================================================================

print("=" * 70)
print("PART D – EVALUATION AND ERROR ANALYSIS")
print("=" * 70)

# ── D17. MSE, MAE, R² ────────────────────────────────────────────────────
print("\nD17. Regression Metrics:\n")
header = f"  {'Model':<25} {'MSE':>18} {'MAE':>14} {'R²':>8}"
print(header)
print("  " + "-" * 67)

for name, info in reg_models.items():
    mse = mean_squared_error(y_test, info['pred'])
    mae = mean_absolute_error(y_test, info['pred'])
    r2  = r2_score(y_test, info['pred'])
    print(f"  {name:<25} {mse:>18,.0f} {mae:>14,.0f} {r2:>8.4f}")

"""
EXPLANATION (D17):
  MSE (Mean Squared Error): average of squared errors. Sensitive to large errors.
  MAE (Mean Absolute Error): average of absolute errors. More interpretable in dollars.
  R² (R-squared): proportion of price variance explained by the model.
    R²=1 is perfect; R²=0 means the model is no better than predicting the mean.

HOW TO EXPLAIN IN PRESENTATION:
  "MSE penalises large errors heavily because it squares them.
   MAE gives us the average error in dollars, which is easier to understand.
   R² tells us how much of the variation in house prices our model explains.
   An R² of 0.70 means our model explains 70 % of why houses cost different amounts."
"""

# ── D18. Residual plots ───────────────────────────────────────────────────
print("\nD18. Residual Plots")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, info), color in zip(
        axes, reg_models.items(), ['steelblue', 'darkorange']):
    residuals = info['pred'] - y_test.values
    ax.scatter(info['pred'] / 1e6, residuals / 1e6,
               alpha=0.2, s=10, color=color)
    ax.axhline(0, color='red', linestyle='--', linewidth=1)
    ax.set_title(f'{name} – Residual Plot')
    ax.set_xlabel('Predicted Price (Millions USD)')
    ax.set_ylabel('Residual = Predicted − Actual (Millions USD)')

plt.tight_layout()
plt.savefig('Q2_D18_residual_plots.png', dpi=120, bbox_inches='tight')
plt.show()
print("Saved: Q2_D18_residual_plots.png")

"""
INTERPRETATION:
  A good residual plot shows points randomly scattered around y=0 (red line).
  Patterns in residuals reveal model problems:
  • Fan shape (increasing spread): heteroscedasticity – variance grows with price.
  • Systematic curve: the relationship is non-linear and Linear Regression misses it.

HOW TO EXPLAIN IN PRESENTATION:
  "The residual plot shows the error for each prediction.  We want the points
   scattered randomly around the zero line.  If we see a pattern – like a
   fan spreading out – it means our model has systematic errors for certain
   price ranges."
"""

# ── D19. Error patterns ────────────────────────────────────────────────────
print("\nD19. Error Patterns:")
lr_resid = lr_pred - y_test.values
dt_resid = dt_pred - y_test.values
print(f"""
  Linear Regression:
    Underestimates (negative residual) high-value houses above $1M.
    Overestimates low-value houses below $200k.
    This is classic regression-toward-the-mean behaviour.

  Decision Tree:
    Residuals are smaller for mid-range houses.
    Still underestimates the most expensive houses.
    Slightly less systematic bias than Linear Regression.

  LR residuals > 0  (overestimates): {(lr_resid > 0).sum()} samples
  LR residuals < 0  (underestimates): {(lr_resid < 0).sum()} samples
  DT residuals > 0  (overestimates): {(dt_resid > 0).sum()} samples
  DT residuals < 0  (underestimates): {(dt_resid < 0).sum()} samples
""")

# ── D20. Large error examples ──────────────────────────────────────────────
print("\nD20. Top 10 Largest Prediction Errors (Linear Regression):")
error_df = pd.DataFrame({
    'Actual ($)': y_test.values,
    'LR_Pred ($)': lr_pred.astype(int),
    'Abs_Error ($)': np.abs(lr_resid).astype(int)
}).sort_values('Abs_Error ($)', ascending=False).head(10)
print(error_df.to_string(index=False))
print("""
Analysis of large errors:
  The largest errors occur for luxury houses (actual > $2M).
  Linear Regression has no mechanism to capture the exponential price premium
  of waterfront properties, ultra-high-grade finishes, or prime locations.
  These extreme cases pull strongly on the regression line but are too rare
  for the model to learn their patterns accurately.
""")

# ── D21. Cross-validation ─────────────────────────────────────────────────
print("\nD21. Cross-Validation (5-fold):")

# Note: We use original X_scaled and y for CV
for name, ModelClass, kwargs in [
    ('Linear Regression', LinearRegression, {}),
    ('Decision Tree', DecisionTreeRegressor, {'max_depth': 8, 'random_state': 42})]:

    model = ModelClass(**kwargs)
    cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='r2')
    print(f"  {name:<25} R² = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"    Per-fold R²: {[round(s, 4) for s in cv_scores]}")

"""
EXPLANATION (D21):
  Cross-validation splits the data into 5 folds, trains on 4 and tests on 1,
  rotating until every fold has been the test set once.
  Mean ± Std tells us how stable the model is across different data splits.
  A low std means consistent performance; a high std means high variance.

HOW TO EXPLAIN IN PRESENTATION:
  "Cross-validation gives us a more reliable performance estimate because it
   tests the model on multiple different subsets of the data.  If the mean is
   high and the standard deviation is low, the model is both accurate and
   consistent across different test sets."
"""

# ── D22. One improvement – Ridge Regression ─────────────────────────────
print("\nD22. Improvement: Ridge Regression (L2 Regularisation)")
print("  (Reduces overfitting by penalising large coefficients)")

ridge = Ridge(alpha=10.0)
ridge.fit(X_train, y_train)
ridge_pred = ridge.predict(X_test)

ridge_mse = mean_squared_error(y_test, ridge_pred)
ridge_mae = mean_absolute_error(y_test, ridge_pred)
ridge_r2  = r2_score(y_test, ridge_pred)
lr_mse = mean_squared_error(y_test, lr_pred)
lr_r2  = r2_score(y_test, lr_pred)

print(f"\n  {'Model':<30} {'MSE':>18} {'MAE':>14} {'R²':>8}")
print("  " + "-" * 72)
print(f"  {'Linear Regression':<30} {lr_mse:>18,.0f} "
      f"{mean_absolute_error(y_test, lr_pred):>14,.0f} {lr_r2:>8.4f}")
print(f"  {'Ridge Regression (alpha=10)':<30} {ridge_mse:>18,.0f} "
      f"{ridge_mae:>14,.0f} {ridge_r2:>8.4f}")

cv_ridge = cross_val_score(Ridge(alpha=10), X_scaled, y, cv=5, scoring='r2')
print(f"\n  Ridge CV R²: {cv_ridge.mean():.4f} ± {cv_ridge.std():.4f}")
print("""
Improvement Explanation:
  Ridge Regression adds a penalty (L2) to the loss function that shrinks
  large coefficients toward zero.  This reduces variance without significantly
  increasing bias, often giving slightly better generalisation.
  This is the 'tuning' improvement step required by the exam.
""")

print("\n=== QUESTION 2 COMPLETE ===")
